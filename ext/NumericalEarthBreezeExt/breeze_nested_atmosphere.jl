#####
##### Nested-atmosphere model: a Breeze child driven by a parent `PrescribedAtmosphere`.
#####

# The child's prognostic variables (dry density `ρᵈ`, momentum densities `ρu`/`ρv`, potential-temperature
# density `ρθ`, moisture density `ρqᵛᵉ`) are precomputed from the parent's raw state ON THE PARENT GRID and
# stored as `FieldTimeSeries` (see `breeze_state_exchanger.jl`). The child's lateral boundary conditions
# and lateral boundary relaxation then just interpolate those precomputed prognostics in space + time —
# there is no thermodynamic combine inside the tendency/halo kernels. Both layers reuse the generic
# FTS-driven `parent_boundary_conditions` / `parent_forcings` builders, so a child forcing/BC specializes
# on a plain `FieldTimeSeries` (the same type Breeze compiles for any FTS forcing).

using NumericalEarth:
    BoundingBox,
    Metadatum,
    regrid_topography,
    smooth_topography!,
    surface_elevation

using NumericalEarth.Atmospheres: PrescribedAtmosphere
using NumericalEarth.EarthSystemModels: BoundaryPrescribedComponent, EarthSystemModel, boundary_strips, component_model,
                                        relaxation_zone_width, default_relaxation_width
using NumericalEarth.DataWrangling: default_download_directory, default_horizontal_padding, matching_single_level_dataset
using NumericalEarth.NestedModels: NestedModel, parent_boundary_conditions, parent_forcings, blend_parent_terrain!,
                                   VectorComponent, ParentSnapshots, interpolate_from_parent!, initialize_on!

using Oceananigans:
    Oceananigans,
    prognostic_fields,
    WENO,
    KernelFunctionOperation,
    ValueBoundaryCondition,
    NormalFlowBoundaryCondition,
    Field,
    Center, Face,
    TendencyCallsite,
    set!

using Oceananigans.Architectures: architecture
using Oceananigans.DistributedComputations: all_reduce
using Oceananigans.Coriolis: SphericalCoriolis
using Oceananigans.Fields: AbstractField, interior, interpolate!
using Oceananigans.Forcings: Relaxation, FieldTimeSeriesTarget
using Oceananigans.Grids: znode, ξnode, ηnode, rnode, minimum_xspacing, x_domain, y_domain
using Oceananigans.Grids: OrthogonalSphericalShellGrid
using Oceananigans.Operators: intrinsic_vector
using Oceananigans.OrthogonalSphericalShellGrids: ConformalConicGrid, geographic_to_conformal_conic
using Oceananigans.TurbulenceClosures: closure_required_tracers
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.Units: Time
using Oceananigans.Utils: ExplicitTimeDiscretization, KernelParameters
using Oceananigans.Simulations: Callback, add_callback!

using GPUArraysCore: @allowscalar

using Breeze:
    BulkDrag,
    CompressibleDynamics,
    SplitExplicitTimeDiscretization,
    UpperSponge,
    MixedPhaseEquilibrium,
    SpecificForcing,
    TKEBasedTurbulenceClosure,
    materialize_terrain!,
    moisture_prognostic_name

using Breeze.AtmosphereModels: prognostic_field_names, continuity_density

# A terrain-following grid's `znodes` are its reference levels, so a terrain-following parent is
# sampled at the child's reference node.
@inline NumericalEarth.NestedModels.interpolation_node(i, j, k, grid, ℓx, ℓy, ℓz, ::TerrainFollowingGrid) =
    (ξnode(i, j, k, grid, ℓx, ℓy, ℓz), ηnode(i, j, k, grid, ℓx, ℓy, ℓz), rnode(i, j, k, grid, ℓx, ℓy, ℓz))

# The height of a terrain-following grid's lowest face.
NumericalEarth.DataWrangling.surface_elevation(grid::TerrainFollowingGrid) =
    KernelFunctionOperation{Center, Center, Nothing}(znode, grid, Center(), Center(), Face()) |> Field

#####
##### Live parents: a Breeze model, a nest whose child is one, or a coupled model whose atmosphere is
#####

const LiveParentAtmosphere = Union{BreezeAtmosphere, NestedModel, EarthSystemModel}

# The parent's own fields, under the keys of the state exchanger's derived prognostics.
function parent_prognostic(parent::LiveParentAtmosphere, moisture_name)
    f = Oceananigans.fields(parent)
    return (ρᵈ = f.ρᵈ, ρu = f.ρu, ρv = f.ρv, ρθ = f.ρθ, ρqᵛᵉ = f[moisture_name], θ = f.θ, u = f.u, v = f.v)
end

parent_prognostic(coupled_model::EarthSystemModel, moisture_name) =
    parent_prognostic(component_model(coupled_model.atmosphere), moisture_name)

parent_prognostic(snapshots::ParentSnapshots) = snapshots.windows

# Boundary snapshots and surface fluxes need winds and temperature diagnosed from the
# restored densities. Leave the saved radiative fluxes untouched during diagnosis.
function NumericalEarth.EarthSystemModels.refresh_atmosphere_fields!(atmosphere::BreezeAtmosphere)
    atmosphere = @set atmosphere.radiation = nothing
    update_state!(atmosphere; compute_tendencies=false)
    return nothing
end

state_exchanger(parent::LiveParentAtmosphere, pˢᵗ, constants; moisture_name, kw...) =
    ParentSnapshots(parent_prognostic(parent, moisture_name), parent.clock.time)

default_parent_condensates(::LiveParentAtmosphere) = nothing
resident_time_indices(::LiveParentAtmosphere) = nothing

NumericalEarth.DataWrangling.surface_elevation(parent::LiveParentAtmosphere) =
    surface_elevation(first(Oceananigans.fields(parent)).grid)

NumericalEarth.DataWrangling.surface_elevation(coupled_model::EarthSystemModel) =
    surface_elevation(component_model(coupled_model.atmosphere))

# Default child microphysics: 1-moment bulk mixed-phase (rain + snow) precipitation with
# saturation-adjustment cloud formation when Breeze's `CloudMicrophysics` extension is loaded,
# else the Breeze-native warm-phase saturation-adjustment scheme. Resolved at call time, so a
# caller that `using CloudMicrophysics` gets `OneMomentCloudMicrophysics` automatically.
function default_nested_microphysics(FT = Oceananigans.defaults.FloatType)
    ext = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
    isnothing(ext) && return SaturationAdjustment(FT; equilibrium = WarmPhaseEquilibrium())
    cloud_formation = SaturationAdjustment(FT; equilibrium = MixedPhaseEquilibrium(FT))
    return ext.OneMomentCloudMicrophysics(FT; cloud_formation)
end

# Ramp shapes (isbits callables) for a nudging zone: weight vs. normalized distance from the wall, s ∈ [0, 1].
# Contract: ramp(0)=1, ramp(1)=0, monotone between.
struct CosineRamp end
struct SmoothStepRamp end

@inline (::CosineRamp)(s)     = (1 + cos(π * s)) / 2
@inline (::SmoothStepRamp)(s) = 1 - s^2 * (3 - 2s)

# Lateral boundary relaxation mask: 1 at the lateral walls, ramping to 0 over the outermost `width` cells.
# The mask is evaluated per cell per stage inside the forcing kernel, so the default ramp
# is the smoothstep polynomial (2 multiplies) rather than the ~1%-different raised cosine.
function boundary_relaxation_mask(grid, width; ramp = SmoothStepRamp())
    # `w` may use local values (spacing is rank-uniform) but the extents must be the GLOBAL
    # domain's, or partitioned ranks would relax at their seams (`all_reduce` is the identity
    # on serial architectures). Each capture is assigned exactly once: reassignment boxes it,
    # and a boxed capture is not isbits — GPU kernels reject it.
    λ₁ˡ, λ₂ˡ = x_domain(grid)
    φ₁ˡ, φ₂ˡ = y_domain(grid)
    w = relaxation_zone_width(grid, width)
    arch = architecture(grid)
    λ₁ = all_reduce(min, λ₁ˡ, arch)
    λ₂ = all_reduce(max, λ₂ˡ, arch)
    φ₁ = all_reduce(min, φ₁ˡ, arch)
    φ₂ = all_reduce(max, φ₂ˡ, arch)
    return (λ, φ, z) -> begin
        d = min(λ - λ₁, λ₂ - λ, φ - φ₁, φ₂ - φ)
        s = clamp(d / w, zero(d), one(d))
        return oftype(d, ramp(s))
    end
end

# Index ranges of the boundary strips: every cell within the relaxation zone of a side. The
# corners belong to the west and east strips, so no cell is relaxed twice.
function boundary_strip_regions(grid, width, sides)
    λ₁, λ₂ = x_domain(grid)
    φ₁, φ₂ = y_domain(grid)
    Nx, Ny, Nz = size(grid)
    w = relaxation_zone_width(grid, width)
    Wx = ceil(Int, w / ((λ₂ - λ₁) / Nx))
    Wy = ceil(Int, w / ((φ₂ - φ₁) / Ny))
    boundaries = domain_boundaries(grid)
    i₁ = (:west in sides && boundaries.west) ? Wx + 1 : 1
    i₂ = (:east in sides && boundaries.east) ? Nx - Wx : Nx
    regions = (west  = KernelParameters(1:Wx, 1:Ny, 1:Nz),
               east  = KernelParameters(Nx-Wx+1:Nx, 1:Ny, 1:Nz),
               south = KernelParameters(i₁:i₂, 1:Wy, 1:Nz),
               north = KernelParameters(i₁:i₂, Ny-Wy+1:Ny, 1:Nz))
    return regions[sides]
end

# Whether each side of this rank's grid is a domain boundary, as opposed to a seam with another rank
function domain_boundaries(grid)
    NestedModels = NumericalEarth.NestedModels
    on_boundary(dim, side) = NestedModels.on_domain_boundary(Oceananigans.Grids.topology(grid, dim), side)
    return (west  = on_boundary(1, NestedModels.LeftBoundary),
            east  = on_boundary(1, NestedModels.RightBoundary),
            south = on_boundary(2, NestedModels.LeftBoundary),
            north = on_boundary(2, NestedModels.RightBoundary))
end

@kernel function _add_forcing!(G, grid, forcing, clock, model_fields)
    i, j, k = @index(Global, NTuple)
    @inbounds G[i, j, k] += forcing(i, j, k, grid, clock, model_fields)
end

function relax_boundary_strips!(model, strips)
    grid = model.grid
    arch = architecture(grid)
    model_fields = Oceananigans.fields(model)
    for strip in strips, name in keys(strip.forcings)
        strip.on_domain_boundary || continue
        launch!(arch, grid, strip.region, _add_forcing!,
                model.timestepper.Gⁿ[name], grid, strip.forcings[name], model.clock, model_fields)
    end
    return nothing
end

# `Relaxation` has a trailing time discretization field since CliMA/Oceananigans.jl#6548 (Oceananigans 0.119).
time_discretization_argument(time_discretization) = fieldcount(Relaxation) == 7 ? (time_discretization,) : ()

# The lateral boundary relaxation is explicit. An implicit one hands its decay to the vertical tridiagonal
# solve, which sees neither the tendency callback of `boundary_relaxation` nor through a `SpecificForcing`,
# so the decay would be dropped and only the pull toward the target would remain.
validate_relaxation_time_discretization(::ExplicitTimeDiscretization) = nothing
validate_relaxation_time_discretization(time_discretization) =
    throw(ArgumentError("relaxation_time_discretization must be ExplicitTimeDiscretization(), got " *
                        "$(time_discretization): the lateral boundary relaxation is not integrated implicitly yet."))

# Lateral boundary relaxation toward the strips' derived prognostics, applied over each strip's region by a
# tendency callback. Momentum and energy relax the specific state weighted by the child's own coupling
# density; moisture relaxes its density.
function boundary_relaxation(child, prognostic, rate, mask, width, time_discretization)
    child_fields = Oceananigans.prognostic_fields(child)
    moisture_name = moisture_prognostic_name(child.microphysics)
    ρᵈ = continuity_density(child.dynamics)
    θ = Oceananigans.fields(child.formulation).θ

    fts_target(target) = FieldTimeSeriesTarget(target, target.grid)
    fts_target(target::VectorComponent) = target

    relaxation(field, target) = Relaxation(rate, field, mask, fts_target(target),
                                           Oceananigans.instantiated_location(field), nothing,
                                           time_discretization_argument(time_discretization)...)
    specific(name, field, target) = SpecificForcing(relaxation(field, target), ρᵈ,
                                                    Oceananigans.instantiated_location(child_fields[name]))

    sides = keys(prognostic.θ)
    regions = boundary_strip_regions(child.grid, width, sides)
    boundaries = domain_boundaries(child.grid)
    names = (:ρθ, :ρu, :ρv, moisture_name)
    strips = NamedTuple{sides}(
        (forcings = NamedTuple{names}((specific(:ρθ, θ, prognostic.θ[side]),
                                       specific(:ρu, child.velocities.u, VectorComponent{:u}(prognostic.u[side], prognostic.v[side])),
                                       specific(:ρv, child.velocities.v, VectorComponent{:v}(prognostic.u[side], prognostic.v[side])),
                                       relaxation(child_fields[moisture_name], prognostic.ρqᵛᵉ[side]))),
         region = regions[side], on_domain_boundary = boundaries[side])
        for side in sides)

    return Callback(relax_boundary_strips!; callsite = TendencyCallsite(), parameters = strips)
end

# On a Lambert-conformal child the walls are lines of constant projected x or y, so the distance to the
# nearest wall is measured in the projection.
function boundary_relaxation_mask(grid::ConformalConicGrid, width; ramp = SmoothStepRamp())
    map = grid.conformal_mapping
    Nx, Ny, _ = size(grid)
    x₁, y₁ = map.x₁, map.y₁
    x₂ = x₁ + Nx * map.Δx
    y₂ = y₁ + Ny * map.Δy
    w = width * max(map.Δx, map.Δy)
    return (λ, φ, z) -> begin
        x, y = geographic_to_conformal_conic(map, λ, φ)
        d = min(x - x₁, x₂ - x, y - y₁, y₂ - y)
        s = clamp(d / w, zero(d), one(d))
        return oftype(d, ramp(s))
    end
end

# Only the Lambert-conformal mapping carries a projected plane to measure the wall distance in.
boundary_relaxation_mask(grid::OrthogonalSphericalShellGrid, width; ramp = SmoothStepRamp()) =
    throw(ArgumentError("boundary_relaxation_mask requires a ConformalConicGrid or a LatitudeLongitudeGrid, got a $(nameof(typeof(grid.conformal_mapping))) mapping"))

# Default lid-sponge depth: the top ~25% of the vertical extent (≈5 km for a ~19.5 km column, base ≈15 km).
# Thin enough to leave the deep-convective layer (~12–16 km) undamped, yet deep enough to absorb genuine
# vertically-propagating gravity/acoustic reflection off the rigid top — the wall-mode source is removed
# by the consistent (exchanger-derived) IC, so the sponge no longer needs to be strong/deep. Uses the grid's
# vertical extent `Lz` (not the top node height, which on a terrain-following grid includes the terrain
# offset) so it scales correctly regardless of where the bottom sits.
default_lid_depth(grid) = convert(eltype(grid), grid.Lz / 4)

# Default child dynamics: compressible with split-explicit acoustic substepping, an `UpperSponge`
# Rayleigh layer over the top `damping_depth` meters at `damping_rate`, and Breeze's default divergence
# damping. Entries of `time_discretization_kwargs` override both and set any other split-explicit option. When given,
# `base_pressure`/`reference_potential_temperature` anchor the hydrostatic reference and the
# perturbation-form pressure-gradient reference profile.
#
# The sponge damps ρw implicitly, inside the acoustic column solve, over the lid layer AND over the
# lateral relaxation zone (`sponge_mask`). The lateral relaxation drives a persistent vertical-velocity
# wave up the inflow walls that a lid-only sponge catches too late (at the wall/lid corner, where the run
# NaNs). An explicit `Relaxation` on ρw at `damping_rate` would cap the outer step at
# `damping_rate × Δt ≲ 2.5` (12.5 s at the default 1/5 s⁻¹), far below the advective limit; the implicit
# sponge is unconditionally stable.
function default_nested_dynamics(grid; base_pressure, reference_potential_temperature, damping_rate, damping_depth,
                                 time_discretization_kwargs, sponge_mask = nothing)
    mask = sponge_mask isa Number ? Returns(sponge_mask) : sponge_mask
    time_discretization = SplitExplicitTimeDiscretization(; sponge = UpperSponge(; damping_rate, depth = damping_depth, mask),
                                                          time_discretization_kwargs...)
    kw = (;)
    isnothing(base_pressure)                   || (kw = merge(kw, (; base_pressure)))
    isnothing(reference_potential_temperature) || (kw = merge(kw, (; reference_potential_temperature)))
    return CompressibleDynamics(time_discretization; kw...)
end

# Default child scalar advection: WENO(5) for the energy density `ρθ` and positivity-bounded WENO(5)
# for the moisture + precipitation densities. `atmosphere_model`'s scalar default is `Centered(order=2)`,
# which is oscillatory on the sharp moist fronts of a downscaled convective case — it overshoots the
# moisture density into the density/saturation coupling and blows the cold start up within the first
# minute. Bounding mirrors Breeze's own moist-convection examples (`ρqᵉ = WENO(order=5, bounds=(0, 1))`).
# The energy density is unbounded (`ρθ` is not confined to `[0, 1]`). Names are derived from the
# microphysics so the default tracks whichever moisture/precipitation prognostics it carries.
function default_nested_scalar_advection(microphysics, closure = nothing; closure_tracer_maximum = Inf)
    bounded = WENO(order = 5, bounds = (0, 1))
    moist_names = (moisture_prognostic_name(microphysics), prognostic_field_names(microphysics)...)
    moist = NamedTuple{moist_names}(map(_ -> bounded, moist_names))

    closure_names = closure_required_tracers(closure)
    closure_bounds = promote(0, closure_tracer_maximum)
    closure_scheme = WENO(order = 5, bounds = closure_bounds)
    closure_tracers = NamedTuple{closure_names}(map(_ -> closure_scheme, closure_names))

    return merge((ρθ = WENO(order = 5),), moist, closure_tracers)
end

# Blend-zone width in cells from a physical length: a fixed cell count steepens the parent→child
# terrain transition ~1/Δx as resolution increases, and the steeper σ-surface tilt destabilizes
# high-resolution runs at the boundary corner.
default_terrain_blend_width(grid, blend_length) =
    max(1, round(Int, blend_length / minimum_xspacing(grid, Center(), Center(), Center())))

# Child terrain: an elevation `Field` passes through; anything else is regridded from a
# topography dataset. Smoothing damps the grid-scale orographic roughness that excites standing
# near-surface noise on the terrain-following coordinate; blending toward the parent's surface
# elevation (after smoothing) keeps the open-boundary terrain consistent with the parent state.
function materialize_nested_terrain!(child_grid, terrain, parent_surface, blend_width, smoothing_passes)
    elevation = terrain isa AbstractField ? terrain : regrid_topography(child_grid; dataset = terrain)
    smoothing_passes > 0 && smooth_topography!(elevation; passes = smoothing_passes)
    if !isnothing(parent_surface) && blend_width > 0
        parent_elevation = Field{Center, Center, Nothing}(child_grid)
        interpolate!(parent_elevation, parent_surface)
        blend_parent_terrain!(elevation, parent_elevation; width = blend_width)
    end
    return materialize_terrain!(child_grid, elevation)
end

function default_parent_condensates(parent_atmosphere::PrescribedAtmosphere)
    return (qᶜˡ = parent_atmosphere.microphysical_variables.qᶜˡ,
            qʳ  = parent_atmosphere.microphysical_variables.qʳ,
            qᶜⁱ = parent_atmosphere.microphysical_variables.qᶜⁱ,
            qˢ  = parent_atmosphere.microphysical_variables.qˢ)
end

default_parent_condensates(parent_atmosphere::BoundaryPrescribedComponent) =
    map(default_parent_condensates, boundary_strips(parent_atmosphere))

"""
$(TYPEDSIGNATURES)

Build a Breeze child atmosphere over `child_grid` nested in `parent_atmosphere`, wrapped in a
`NestedModel`. The child's prognostics (`ρᵈ, ρu, ρv, ρθ, <moisture>`) are precomputed from the parent's
raw state on the parent grid as `FieldTimeSeries` (see `child_prognostic_field_time_series`); the child's
lateral boundary conditions — and, when `relaxation_rate` (s⁻¹) is given, its lateral boundary relaxation
over `relaxation_mask` (default: a cosine ramp over the outermost `relaxation_width` cells) — interpolate
those precomputed prognostics (via `parent_boundary_conditions` / `parent_forcings`). The precomputed
prognostics hold `time_indices_in_memory` time levels, by default as many as the parent holds, so a parent
with every snapshot in memory gives a window that never moves; fewer (at least 3) stream a moving window.

When `parent_atmosphere` is a `BoundaryPrescribedComponent` of `PrescribedAtmosphere`s, each side's boundary conditions
interpolate that side's strip, and the lateral boundary relaxation acts only on the cells of each strip's
relaxation zone, through a tendency callback on the child `Simulation`.
`parent_condensates` is then keyed by side.

`parent_atmosphere` may instead be a live Breeze `AtmosphereModel`, a `NestedModel` whose child is
one, or an `EarthSystemModel` (e.g. an `AtmosphereLandModel`) whose atmosphere is either, so nests
telescope, each level with its own surface. A live parent model takes one step per exchange. Pass its
`Simulation` to retain its own Δt, user callbacks and output writers. By default the child starts at the
live parent's current time with its own iteration counter. The child interpolates between the parent's
states at consecutive exchange times (see `ParentSnapshots`). The child's boundary conditions and relaxation sample those states, its
terrain blends toward the parent's, and it starts from the parent's state, with optional adiabatic balance (`balancer = true`).

`relaxation_time_discretization` is the time discretization of the lateral boundary relaxation. Only
`ExplicitTimeDiscretization()`, the default, is supported.

Liquid/ice inputs to the combine default to the parent's hydrometeors — total liquid `qᶜˡ + qʳ`
(cloud liquid + rain) and total ice `qᶜⁱ + qˢ` (cloud ice + snow) — but may be supplied from any
source via `parent_condensates`, a `NamedTuple` with `qᶜˡ`/`qʳ`/`qᶜⁱ`/`qˢ` entries. Any missing or
`nothing` entry — or the whole `parent_condensates` — is treated as absent (⇒ omitted; with all four
absent, `qᵗ = qᵛ`).

The child is initialized from the parent at construction, on `ReactantState` as one `@jit` program
(see `initialize_nested_child!`); `initialize = false` leaves it uninitialized, as it is by default
for a `BoundaryPrescribedComponent` parent, which holds only the strips. `balancer = true` then runs
Breeze's adiabatic balance, which is eager and so not for `ReactantState`.

Provides sensible, overridable physics defaults: `microphysics` (1-moment mixed-phase when
`CloudMicrophysics` is loaded), `momentum_advection = WENO(order=9)`, `coriolis = SphericalCoriolis()`,
prognostic-TKE vertical mixing `closure = TKEBasedTurbulenceClosure()`, and a compressible split-explicit
`dynamics` with an implicit `UpperSponge` that damps ρw at `damping_rate` over the top `damping_depth` m
and over the lateral relaxation zone (`relaxation_mask`). Pass
`base_pressure`/`reference_potential_temperature` to anchor the default dynamics, and
`time_discretization_kwargs` to set options of its `SplitExplicitTimeDiscretization`, e.g.
`(; damping = NoDivergenceDamping())` (default: Breeze's divergence damping). Any
`boundary_conditions`/`forcing` the caller passes are merged with the parent-derived ones (caller wins).

When `bottom_drag_coefficient` is given — a constant drag coefficient or a `Breeze.PolynomialCoefficient`
— Breeze `BulkDrag` flux boundary conditions are applied at the bottom of the momentum densities
`ρu`/`ρv`, computing the surface stress from the face-located near-surface velocity.
`drag_surface_temperature` (a `Field`, function, or number) enters the drag's surface density and, for
polynomial coefficients, its stability correction; compressible dynamics has no default surface
temperature, so it must be supplied (the parent-dataset method defaults it to the dataset's skin
temperature).

When `terrain` is given — an elevation `Field`, or a topography dataset (e.g. `ETOPO2022()`) that is
regridded onto the child grid — the child grid's terrain-following coordinate is materialized in place
before the model is built. The elevation is first smoothed with `terrain_smoothing_passes` applications
of a binomial filter ([`smooth_topography!`](@ref); `0` disables): point-sampled regridding otherwise
leaves grid-scale orographic roughness that excites standing grid-scale noise in the near-surface flow
on the terrain-following coordinate. If the parent knows its surface elevation
([`surface_elevation`](@ref)), the child elevation is then blended toward the parent's over an outer
frame of physical width `terrain_blend_length` (meters; converted to a resolution-invariant cell count,
or overridden directly with `terrain_blend_width`), so the terrain at the open boundaries matches the
orography the parent state was produced with — and the blend slope stays fixed across resolutions
rather than steepening. `parent_surface_elevation` replaces the parent's own surface elevation in that blend.
"""
function NumericalEarth.NestedModels.nested_atmosphere_model(parent_atmosphere::Union{PrescribedAtmosphere,
                                                                                      BoundaryPrescribedComponent,
                                                                                      LiveParentAtmosphere,
                                                                                      Simulation{<:LiveParentAtmosphere}},
                                                              child_grid;
    relaxation_rate = nothing,
    relaxation_width = default_relaxation_width,
    relaxation_mask = boundary_relaxation_mask(child_grid, relaxation_width),
    relaxation_time_discretization = ExplicitTimeDiscretization(),
    sides = (:west, :east, :south, :north),
    thermodynamic_constants = ThermodynamicConstants(eltype(child_grid)),
    base_pressure = nothing,
    reference_potential_temperature = nothing,
    terrain = nothing,
    terrain_blend_length = 60_000,   # meters; physical blend width → resolution-invariant slope
    terrain_blend_width = nothing,    # explicit cell-count override; derived from length if `nothing`
    terrain_smoothing_passes = 2,     # binomial-filter passes on the child elevation; 0 disables
    parent_surface_elevation = nothing, # elevation the terrain blends toward; `nothing` ⇒ the parent's
    bottom_drag_coefficient = nothing,  # constant Cᴰ or a Breeze `PolynomialCoefficient`; `nothing` disables
    drag_surface_temperature = nothing, # surface temperature entering the drag's surface density
    parent_condensates = default_parent_condensates(component_model(parent_atmosphere)),
    microphysics = default_nested_microphysics(eltype(child_grid)),
    closure = TKEBasedTurbulenceClosure(eltype(child_grid)),
    momentum_advection = WENO(order = 9),
    scalar_advection = default_nested_scalar_advection(microphysics, closure),
    coriolis = SphericalCoriolis(),
    damping_rate = 1/5,
    damping_depth = default_lid_depth(child_grid),
    time_discretization_kwargs = NamedTuple(),
    dynamics = default_nested_dynamics(child_grid; base_pressure, reference_potential_temperature, damping_rate, damping_depth,
                                       time_discretization_kwargs, sponge_mask = relaxation_mask),
    boundary_conditions = NamedTuple(),
    forcing = NamedTuple(),
    time_indices_in_memory = resident_time_indices(component_model(parent_atmosphere)),
    initialize = !(parent_atmosphere isa BoundaryPrescribedComponent),
    balancer = false,
    kw...)

    validate_relaxation_time_discretization(relaxation_time_discretization)

    # Fields and terrain belong to the model. NestedModel keeps the supplied simulation.
    parent = component_model(parent_atmosphere)
    if !isnothing(terrain)
        blend_width = something(terrain_blend_width, default_terrain_blend_width(child_grid, terrain_blend_length))
        parent_surface = isnothing(parent_surface_elevation) ? surface_elevation(parent) : parent_surface_elevation
        materialize_nested_terrain!(child_grid, terrain, parent_surface, blend_width, terrain_smoothing_passes)
    end

    moisture_name = moisture_prognostic_name(microphysics)
    pˢᵗ = dynamics.standard_pressure

    # Precompute the child prognostics on the parent grid (combine-then-interpolate); `exchange_state!`
    # slides the resident window from the parent each step when it holds fewer levels than the parent's times.
    exchanger  = state_exchanger(parent, pˢᵗ, thermodynamic_constants; condensates = parent_condensates,
                                 moisture_name, time_indices_in_memory)
    prognostic = parent_prognostic(exchanger)

    ρqᵛᵉ = prognostic.ρqᵛᵉ
    moist_variables = NamedTuple{tuple(moisture_name)}(tuple(ρqᵛᵉ))

    # Lateral BCs: interpolate the precomputed prognostics at the boundary face. Momentum is prescribed on
    # every side, but the BC *type* is per-side: `NormalFlowBoundaryCondition` on the wall-normal side
    # (where the velocity's face coincides with the boundary), `ValueBoundaryCondition` on the tangential
    # side (prescribing the parent's tangential velocity in the halo — `NormalFlowBC` there leaves it
    # under-constrained and injects spurious near-boundary convergence). `ρᵈ`/energy/moisture are Center
    # scalars (`ValueBoundaryCondition` on all sides, since `NormalFlowBC` overwrites the first interior cell
    # asymmetrically for Center fields).
    energy_key = energy_bc_key()
    dry_bc_variables = merge((ρᵈ = prognostic.ρᵈ,
                              ρu = vector_component(Val(:u), prognostic.ρu, prognostic.ρv),
                              ρv = vector_component(Val(:v), prognostic.ρu, prognostic.ρv)),
                             NamedTuple{(energy_key,)}((prognostic.ρθ,)))
    bc_variables = merge(dry_bc_variables, moist_variables)

    density_and_energy_types = merge((ρᵈ = ValueBoundaryCondition,),
                                     NamedTuple{(energy_key,)}((ValueBoundaryCondition,)))
    momentum_types = (ρu = (west = NormalFlowBoundaryCondition, east = NormalFlowBoundaryCondition, south = ValueBoundaryCondition, north = ValueBoundaryCondition),
                      ρv = (west = ValueBoundaryCondition, east = ValueBoundaryCondition, south = NormalFlowBoundaryCondition, north = NormalFlowBoundaryCondition))
    moist_types = NamedTuple{tuple(moisture_name)}(tuple(ValueBoundaryCondition))
    bc_types = merge(density_and_energy_types, momentum_types, moist_types)

    nested_bcs = parent_boundary_conditions(child_grid; variables = bc_variables, sides, bc_types)

    # Bulk-drag bottom stress on the momentum densities: `BulkDrag` reads the dragged velocity
    # at its own face (so a two-grid-length mode feels the drag) and infers direction from each
    # field's location; the same unmaterialized condition serves both components.
    drag_bcs = if isnothing(bottom_drag_coefficient)
        NamedTuple()
    else
        drag = BulkDrag(coefficient = bottom_drag_coefficient, surface_temperature = drag_surface_temperature)
        (ρu = FieldBoundaryConditions(bottom = drag), ρv = FieldBoundaryConditions(bottom = drag))
    end

    child_bcs = merge_boundary_conditions(nested_bcs, drag_bcs)

    # Lateral boundary relaxation toward the precomputed prognostics. Oceananigans' FTS `Relaxation`
    # calls `mask(x, y, z)`, so wrap a scalar mask in a callable. Momentum and energy relax toward the
    # parent's SPECIFIC state, which `SpecificForcing` weights by the child's own `ρᵈ` at kernel time;
    # relaxing toward the parent's `ρθ`/`ρu`/`ρv` instead equilibrates at `θ = θₚ ρᵈₚ / ρᵈ`, an absolute
    # error `θ Δρᵈ / ρᵈ` (≈3 K per 1% density mismatch: the lateral-boundary cold rim). `ρᵈ` itself is
    # absent because Breeze's compressible continuity kernels overwrite `Gⁿ.ρᵈ` with `-∇·m` and never
    # read `forcing.ρᵈ`, so a mass-nudging entry is silently discarded; were that to change, the
    # specific form would gain a `θ Δρᵈ / ρᵈ` cross-term and the density-weighted form would be unbiased.
    # The wrap is explicit and keyed by the density-weighted prognostic rather than left to Breeze's
    # specific-key dispatch, so a caller's own `θ`/`u`/`v` forcing combines with the relaxation instead
    # of replacing it in the `merge` below. `parent_forcings` builds its `Relaxation`s with the keyword
    # constructor, whose time discretization is explicit, the one `relaxation_time_discretization` allowed.
    relax_mask = relaxation_mask isa Number ? Returns(relaxation_mask) : relaxation_mask
    boundary_parent = parent_atmosphere isa BoundaryPrescribedComponent
    relax = if isnothing(relaxation_rate) || boundary_parent
        NamedTuple()
    else
        specific_targets = (ρθ = prognostic.θ,
                            ρu = vector_component(Val(:u), prognostic.u, prognostic.v),
                            ρv = vector_component(Val(:v), prognostic.u, prognostic.v))
        specific = parent_forcings(; variables = specific_targets, rate = relaxation_rate, mask = relax_mask)
        moist = parent_forcings(; variables = moist_variables, rate = relaxation_rate, mask = relax_mask)
        merge(map(SpecificForcing, specific), moist)
    end


    # initialize = false: the resting-state construction default would survive into
    # `initialize_nested_child!` and destabilize the adiabatic balance twin — the child's full
    # state (and reference) is derived from the parent instead.
    if parent isa LiveParentAtmosphere && !haskey(kw, :clock)
        clock = Oceananigans.TimeSteppers.Clock(; time = parent.clock.time, kernel_time_type = eltype(child_grid))
        kw = (; kw..., clock)
    end

    child = NumericalEarth.Atmospheres.atmosphere_model(child_grid;
        thermodynamic_constants, microphysics, momentum_advection, scalar_advection, coriolis, closure, dynamics,
        boundary_conditions = merge_boundary_conditions(child_bcs, NamedTuple(boundary_conditions)),
        forcing = merge(relax, NamedTuple(forcing)),
        initialize = false,
        kw...)

    nested_model = NestedModel(parent_atmosphere, child, exchanger)

    if !isnothing(relaxation_rate) && boundary_parent
        relaxation = boundary_relaxation(child, prognostic, relaxation_rate, relax_mask, relaxation_width,
                                          relaxation_time_discretization)
        add_callback!(nested_model.child, relaxation; name = :boundary_relaxation)
    end

    initialize && initialize_nested_child!(nested_model; balancer, prognostic)
    return nested_model
end

# Domain-mean dataset mean-sea-level pressure at `date`, regridded onto the child grid.
function mean_sea_level_pressure(dataset, child_grid, date, dir)
    single_level_dataset = matching_single_level_dataset(dataset)
    p₀ = Field{Center, Center, Nothing}(child_grid)
    set!(p₀, Metadatum(:mean_sea_level_pressure; dataset = single_level_dataset, date,
                       region = BoundingBox(child_grid), dir))
    # Reduce across ranks so every rank anchors the same hydrostatic reference
    # (`all_reduce` is the identity on serial architectures).
    # TODO: this belongs in Oceananigans — `sum`/`mean` on a distributed `Field` should
    # perform the global reduction themselves (Oceananigans.jl's reductions are rank-local).
    arch = architecture(child_grid)
    return all_reduce(+, sum(p₀), arch) / all_reduce(+, length(interior(p₀)), arch)
end

# Dataset skin temperature at `date`, regridded onto the child grid — the surface temperature
# entering the bulk drag's surface density (and its stability correction, for polynomial
# coefficients). Static in time: one snapshot, not the dataset's diurnal cycle.
function dataset_skin_temperature(dataset, child_grid, date, dir)
    single_level_dataset = matching_single_level_dataset(dataset)
    T₀ = Field{Center, Center, Nothing}(child_grid)
    set!(T₀, Metadatum(:skin_temperature; dataset = single_level_dataset, date,
                       region = BoundingBox(child_grid), dir))
    return T₀
end

"""
    nested_atmosphere_model(child_grid, parent_dataset; dates, kw...)

Build the parent `BoundaryPrescribedComponent` of `PrescribedAtmosphere`s, nest a Breeze child in it, and initialize the child from
`parent_dataset` at `first(dates)` — the returned model is ready to step. The parent's strips hold
`parent_dataset` at `dates` on its native grid, along each side of `child_grid` and `relaxation_width`
cells inward, padded by `parent_padding` (default `parent_dataset`'s `default_horizontal_padding`,
margin for the interpolation stencils). A full-domain snapshot of `parent_dataset` at
`first(dates)`, with the same padding, initializes the child and supplies the surface elevation the `terrain` blends
toward. Unless given, the default dynamics' `base_pressure` anchor is the domain-mean dataset
mean-sea-level pressure over the child at `first(dates)`. When `bottom_drag_coefficient` is given,
`drag_surface_temperature` defaults to the dataset's skin temperature at `first(dates)` regridded onto
the child grid (a static snapshot, not the dataset's diurnal cycle). `parent_atmosphere` overrides the
strips: pass a `PrescribedAtmosphere` over the whole padded box to hold the parent in full, at the
cost of its memory and of reading the interior the child never relaxes toward. `balancer` controls the
post-initialization adiabatic (DFI) balance: `true` (default) runs it, `false` skips it, and an
`AdiabaticBalancer(Δt=…)` runs a custom (e.g. gentler) excursion. On `ReactantState` the initialization
runs as one `@jit` program; the balance is eager there, so pass `balancer = false`. With `initialize = false`
the child is left uninitialized. Remaining keyword arguments flow to
`nested_atmosphere_model(parent, child_grid; kw...)`.
"""
function NumericalEarth.NestedModels.nested_atmosphere_model(child_grid, parent_dataset; dates,
    dir = default_download_directory(parent_dataset),
    parent_padding = default_horizontal_padding(parent_dataset),
    parent_time_indices_in_memory = nothing,   # nothing ⇒ every date resident; ≥3 streams a moving window
    relaxation_width = default_relaxation_width,
    parent_atmosphere = BoundaryPrescribedComponent(PrescribedAtmosphere, child_grid, dates, parent_dataset;
                                                    width = relaxation_width, padding = parent_padding, dir,
                                                    time_indices_in_memory = parent_time_indices_in_memory),
    base_pressure = nothing,
    bottom_drag_coefficient = nothing,
    drag_surface_temperature = nothing,
    balancer = true,
    initialize = true,
    kw...)

    snapshot = PrescribedAtmosphere(BoundingBox(child_grid; padding = parent_padding), [first(dates)], parent_dataset;
                                    architecture = architecture(child_grid), dir)

    if isnothing(base_pressure)
        base_pressure = mean_sea_level_pressure(parent_dataset, child_grid, first(dates), dir)
    end

    if !isnothing(bottom_drag_coefficient) && isnothing(drag_surface_temperature)
        drag_surface_temperature = dataset_skin_temperature(parent_dataset, child_grid, first(dates), dir)
    end

    nested_model = NumericalEarth.NestedModels.nested_atmosphere_model(parent_atmosphere, child_grid;
                                                                       relaxation_width, base_pressure,
                                                                       bottom_drag_coefficient, drag_surface_temperature,
                                                                       parent_surface_elevation = surface_elevation(snapshot),
                                                                       initialize = false, kw...)

    if initialize
        initial_state = child_prognostic_state(snapshot, nested_model.exchanger)
        initialize_nested_child!(nested_model; balancer, prognostic = initial_state)
    end
    return nested_model
end

NumericalEarth.Atmospheres.bulk_drag(model::NestedModel; kw...) =
    NumericalEarth.Atmospheres.bulk_drag(component_model(model.child); kw...)

# A parent prognostic is one source per variable, or a per-side `NamedTuple` of them for a
# `BoundaryPrescribedComponent`.
vector_component(::Val{C}, eastward, northward) where C = VectorComponent{C}(eastward, northward)

vector_component(::Val{C}, eastward::NamedTuple, northward::NamedTuple) where C =
    map((uᵉ, vᵉ) -> VectorComponent{C}(uᵉ, vᵉ), eastward, northward)

@inline rotated_x_component(i, j, k, grid, uᵉ, vᵉ) = @inbounds intrinsic_vector(i, j, k, grid, uᵉ, vᵉ)[1]
@inline rotated_y_component(i, j, k, grid, uᵉ, vᵉ) = @inbounds intrinsic_vector(i, j, k, grid, uᵉ, vᵉ)[2]

function interpolate_child_momentum!(ρu, ρv, prognostic, child_grid, t₀)
    interpolate_from_parent!(ρu, prognostic.ρu[Time(t₀)])
    interpolate_from_parent!(ρv, prognostic.ρv[Time(t₀)])
    return nothing
end

# Rotate at cell centers with `intrinsic_vector`, then interpolate to the staggered locations.
function interpolate_child_momentum!(ρu, ρv, prognostic, child_grid::OrthogonalSphericalShellGrid, t₀)
    ρuᵉ = interpolate_to_child(prognostic.ρu, child_grid, t₀)
    ρvᵉ = interpolate_to_child(prognostic.ρv, child_grid, t₀)
    ρuᶜᶜᶜ = KernelFunctionOperation{Center, Center, Center}(rotated_x_component, child_grid, ρuᵉ, ρvᵉ)
    ρvᶜᶜᶜ = KernelFunctionOperation{Center, Center, Center}(rotated_y_component, child_grid, ρuᵉ, ρvᵉ)
    set!(ρu, ρuᶜᶜᶜ)
    set!(ρv, ρvᶜᶜᶜ)
    return nothing
end

function interpolate_to_child(fts, child_grid, t₀, loc = (Center, Center, Center))
    field = Field{loc...}(child_grid)
    interpolate_from_parent!(field, fts[Time(t₀)])
    return field
end

# Initialize the nested model from its parent, in one call: set the child from the parent-derived
# `prognostic` (by default the exchanger's, filled when the exchanger is built: the SAME state that drives
# the lateral boundaries), interpolated straight into the child's prognostic fields — so
# the interior IC and the prescribed boundary agree at the walls (no standing pressure/density jump). `set!`
# of those same fields reconciles the densities and recomputes the Exner reference from the domain-mean
# state; then graft ρw ← ρw − ρw̃ so the flow follows the terrain. Kernels only up to the balancer (on a
# grid whose momentum needs no rotation), so on `ReactantState` it runs as one `@jit` program.
# `balancer = true` then spins ρw into nonhydrostatic balance with Breeze's adiabatic (FV3 `na_init`)
# balance on a stripped, memory-sharing twin (no microphysics/sponge/forcing) at an
# automatically-derived acoustic-CFL step — eager.
#
# This is not `Oceananigans.initialize!(nested_model)`: `run!` calls that at every start (every call of a
# compiled `run!`), and putting the initial condition there would reset the child to the parent each time,
# losing whatever was set on it before the run (a perturbation, a control variable) and a run continued in
# chunks. `initialize!` keeps to what is safe to repeat: the exchanger's window and the child's own setup.
function initialize_nested_child!(nested_model; balancer = true, prognostic = nested_model.exchanger.prognostic)
    initialize_on!(architecture(component_model(nested_model.child).grid), initialize_nested_child!, nested_model, balancer, prognostic)
    return nested_model
end

# Positional, so `prognostic` reaches a `@jit` program as an argument rather than a constant keyword.
function initialize_nested_child!(nested_model, balancer, prognostic)
    child = component_model(nested_model.child)
    fields = prognostic_fields(child)
    moisture_name = moisture_prognostic_name(child.microphysics)
    t₀ = @allowscalar first(prognostic.ρᵈ.times)

    ρᵈ, ρu, ρv, ρθ = fields.ρᵈ, fields.ρu, fields.ρv, fields.ρθ
    ρqᵛᵉ = fields[moisture_name]
    interpolate_from_parent!(ρᵈ,   prognostic.ρᵈ[Time(t₀)])
    interpolate_from_parent!(ρθ,   prognostic.ρθ[Time(t₀)])
    interpolate_from_parent!(ρqᵛᵉ, prognostic.ρqᵛᵉ[Time(t₀)])
    interpolate_child_momentum!(ρu, ρv, prognostic, child.grid, t₀)

    moisture = NamedTuple{(moisture_name,)}((ρqᵛᵉ,))
    set!(nested_model; ρᵈ, ρu, ρv, ρθ, moisture..., compute_reference_state = true)

    # Consistent-w: graft ρw ← ρw − ρw̃ so the contravariant w̃ ≈ 0 (the initial flow follows the ground).
    update_state!(nested_model)

    if !isnothing(child.dynamics.contravariant_vertical_momentum)
        interior(child.momentum.ρw) .-= interior(child.dynamics.contravariant_vertical_momentum)
        update_state!(nested_model)
    end

    # Adiabatic (DFI) balance at Breeze's auto acoustic-CFL step. `balancer=false` skips it (to isolate
    # whether the interpolated IC steps stably on its own); pass an `AdiabaticBalancer(Δt=…)` for a
    # gentler excursion when the default 0.85·Δz/c DFI drives a pathological IC cell's pressure negative.
    balancer === false || set!(nested_model; balancer)

    return nothing
end
