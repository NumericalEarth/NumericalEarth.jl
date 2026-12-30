using KernelAbstractions: @kernel, @index
using Oceananigans.Architectures: architecture
using Oceananigans.Fields: Field, ConstantField
using Oceananigans.Grids: znode, Center, Face
using Oceananigans.BoundaryConditions: FieldBoundaryConditions, DefaultBoundaryCondition
using Oceananigans.Utils: launch!

using Breeze: ThermodynamicConstants, CompressibleDynamics,
              SaturationAdjustment, WarmPhaseEquilibrium,
              AtmosphereModel, moisture_prognostic_name, HydrostaticallyBalancedDensity,
              total_energy_density_name

# Per-side merge for FieldBoundaryConditions: user's non-default sides override
# coupling's; coupling's non-default sides survive where the user leaves the
# default. Plain `merge(NamedTuple, NamedTuple)` replaces whole `FieldBoundaryConditions`
# objects, which clobbers the coupling's bottom-flux BCs whenever a user adds
# lateral BCs on the same prognostic.
pick(coupling_bc, user_bc) = user_bc isa DefaultBoundaryCondition ? coupling_bc : user_bc

function merge_fbcs(coupling::FieldBoundaryConditions, user::FieldBoundaryConditions)
    return FieldBoundaryConditions(west     = pick(coupling.west,     user.west),
                                   east     = pick(coupling.east,     user.east),
                                   south    = pick(coupling.south,    user.south),
                                   north    = pick(coupling.north,    user.north),
                                   bottom   = pick(coupling.bottom,   user.bottom),
                                   top      = pick(coupling.top,      user.top),
                                   immersed = pick(coupling.immersed, user.immersed))
end

energy_bc_key() = total_energy_density_name

function merge_boundary_conditions(coupling_bcs::NamedTuple, user_bcs::NamedTuple)
    all_keys = (keys(coupling_bcs)..., (k for k in keys(user_bcs) if !(k in keys(coupling_bcs)))...)
    pairs = (k => haskey(coupling_bcs, k) && haskey(user_bcs, k) ?
                  merge_fbcs(getproperty(coupling_bcs, k), getproperty(user_bcs, k)) :
                  (haskey(user_bcs, k) ? getproperty(user_bcs, k) : getproperty(coupling_bcs, k))
             for k in all_keys)
    return NamedTuple(pairs)
end

"""
$(SIGNATURES)

Construct a Breeze `AtmosphereModel` with sensible defaults for coupled simulations.
[`atmosphere_simulation`](@ref NumericalEarth.Atmospheres.atmosphere_simulation) wraps this in an Oceananigans `Simulation` (mirroring
the role of [`ocean_simulation`](@ref NumericalEarth.Oceans.ocean_simulation)).

When `initialize` (the default) and `dynamics isa CompressibleDynamics`, the returned model is
set to a resting, hydrostatically balanced state at the reference `potential_temperature` and
`base_pressure`, so its density is valid for anything that divides by it (e.g. the MOST
surface-flux coupling). `AnelasticDynamics` needs no such step: its `reference_state` already
prescribes a valid resting density, and zero prognostic perturbation is by construction the
resting hydrostatically balanced state. Pass `initialize = false` when a caller derives the full
state itself — the nested-child path does, via `initialize_nested_child!`, whose ERA5-derived
reference state must not carry the resting initialization's default anchors.

Surface fluxes are handled by the `EarthSystemModel` coupling framework (via
similarity theory), not by Breeze's own boundary conditions, so the bottom
BCs on the prognostic momentum, energy, and moisture fields are pre-wired to
2D coupling fields that the coupler fills each step.

`radiation` is a `Breeze.RadiativeTransferModel`, or `nothing` (the default) for an atmosphere without radiative
transfer. The model gets `Field`s for its surface temperature, emissivity and direct and diffuse albedos, which hold its
configured values (a surface temperature it does not configure starts at `potential_temperature`); a coupled model
writes them at each coupling point.

`formulation` selects the thermodynamic formulation (for example a
`Breeze.LiquidIcePotentialTemperatureFormulation` with non-default options); `nothing` (the default) keeps Breeze's
default. [`nested_atmosphere_model`](@ref NumericalEarth.NestedModels.nested_atmosphere_model) forwards it here; its parent-to-child exchange supplies `ρθ`, so a nested child
must use a potential-temperature formulation.

To nest this child in a coarser parent atmosphere, use [`nested_atmosphere_model`](@ref NumericalEarth.NestedModels.nested_atmosphere_model) (Breeze
extension), which derives the lateral BCs and lateral boundary relaxation from the parent and wraps the result
in a `NestedModel`.
"""
function NumericalEarth.Atmospheres.atmosphere_model(grid;
                                                     base_pressure = 101325,
                                                     potential_temperature = 285,
                                                     thermodynamic_constants = ThermodynamicConstants(eltype(grid)),
                                                     dynamics = CompressibleDynamics(; base_pressure,
                                                                                     reference_potential_temperature = potential_temperature),
                                                     microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium()),
                                                     momentum_advection = Oceananigans.WENO(order=9),
                                                     scalar_advection = Oceananigans.WENO(order=5),
                                                     boundary_conditions = NamedTuple(),
                                                     coriolis = nothing,
                                                     forcing = NamedTuple(),
                                                     closure = nothing,
                                                     formulation = nothing,
                                                     clock = Oceananigans.TimeSteppers.Clock(grid),
                                                     initialize = true,
                                                     radiation = nothing)

    radiation = materialize_surface_radiation(radiation, grid, potential_temperature)

    # Create 2D coupling-flux fields populated by the ESM coupler each step.
    ρτˣ = Field{Center, Center, Nothing}(grid)
    ρτʸ = Field{Center, Center, Nothing}(grid)
    Jᴱ  = Field{Center, Center, Nothing}(grid)
    Jᵛ  = Field{Center, Center, Nothing}(grid)

    moisture_key = moisture_prognostic_name(microphysics)
    moisture_bc = NamedTuple{tuple(moisture_key)}(tuple(FieldBoundaryConditions(bottom = FluxBoundaryCondition(Jᵛ))))
    energy_bc = NamedTuple{(energy_bc_key(),)}((FieldBoundaryConditions(bottom = FluxBoundaryCondition(Jᴱ)),))

    momentum_bcs = (
        ρu = FieldBoundaryConditions(bottom = FluxBoundaryCondition(ρτˣ)),
        ρv = FieldBoundaryConditions(bottom = FluxBoundaryCondition(ρτʸ)),
    )

    coupling_bcs = merge(momentum_bcs, energy_bc, moisture_bc)

    # User BCs override coupling defaults — per-side, so the user's lateral
    # BCs combine with the coupling's bottom-flux BCs rather than replacing
    # the whole `FieldBoundaryConditions`.
    boundary_conditions = merge_boundary_conditions(coupling_bcs, NamedTuple(boundary_conditions))

    # `nothing` keeps Breeze's default formulation.
    formulation_kw = isnothing(formulation) ? (;) : (; formulation)

    model = AtmosphereModel(grid;
                            dynamics, microphysics, thermodynamic_constants,
                            momentum_advection, scalar_advection,
                            boundary_conditions,
                            coriolis, forcing, closure, clock,
                            radiation, formulation_kw...)

    # Breeze ≥0.7 no longer derives the prognostic density from the reference state inside a bare
    # `set!(θ, …)` — an uninitialized model carries ρ ≡ 0, which NaNs anything that divides by density
    # (e.g. the MOST surface-flux coupling). Initialize to a resting, hydrostatically balanced state at
    # the reference θ so the returned atmosphere is valid; a later user `set!` of θ/velocities (without
    # a `ρ` entry) preserves this density. Callers that derive the full state themselves (the nested
    # child) pass `initialize = false`: this set!'s default-anchored state otherwise survives into
    # `initialize_nested_child!` and destabilizes the adiabatic balance twin (DomainError blowup).
    #
    # `HydrostaticallyBalancedDensity` is documented for `CompressibleDynamics` only. For
    # `AnelasticDynamics`, `reference_state.density` already prescribes a valid resting density —
    # applying this compressible-only set! corrupts it in place (Breeze's set_to_mean.jl copies
    # between mismatched-shape Fields), NaN-ing every field that divides by density.
    initialize && dynamics isa CompressibleDynamics &&
        set!(model; θ = potential_temperature, ρ = HydrostaticallyBalancedDensity())

    return model
end

# A radiative transfer model with its surface temperature, emissivity and direct and diffuse albedos made `Field`s that
# hold its configured values, the surface a coupled model writes at each coupling point. A surface temperature it does
# not configure starts at `surface_temperature`.
function materialize_surface_radiation(radiation::Breeze.RadiativeTransferModel, grid, surface_temperature)
    configured             = radiation.surface_radiation
    temperature            = Field{Center, Center, Nothing}(grid)
    surface_emissivity     = Field{Center, Center, Nothing}(grid)
    direct_surface_albedo  = Field{Center, Center, Nothing}(grid)
    diffuse_surface_albedo = Field{Center, Center, Nothing}(grid)

    if isnothing(configured.surface_temperature)
        set!(temperature, surface_temperature)
    else
        set!(temperature, configured_value(configured.surface_temperature))
    end
    set!(surface_emissivity,     configured_value(configured.surface_emissivity))
    set!(direct_surface_albedo,  configured_value(configured.direct_surface_albedo))
    set!(diffuse_surface_albedo, configured_value(configured.diffuse_surface_albedo))

    surface_radiation = Breeze.AtmosphereModels.SurfaceRadiation(temperature, surface_emissivity,
                                                                 direct_surface_albedo, diffuse_surface_albedo)
    return @set radiation.surface_radiation = surface_radiation
end

materialize_surface_radiation(radiation, grid, surface_temperature) = radiation

# Breeze stores a configured number as a `ConstantField`
configured_value(property::ConstantField) = property.constant
configured_value(property) = property

"""
$(TYPEDSIGNATURES)

Wrap [`atmosphere_model`](@ref NumericalEarth.Atmospheres.atmosphere_model) in an Oceananigans `Simulation`. `Δt` defaults to `Inf` because the
coupled `Simulation` / `NestedModel` owns the time step in coupled use; pass a finite `Δt` to `run!`
this `Simulation` directly. All other keyword arguments forward to `atmosphere_model`.
"""
NumericalEarth.Atmospheres.atmosphere_simulation(grid; Δt = Inf, kw...) =
    Simulation(NumericalEarth.Atmospheres.atmosphere_model(grid; kw...); Δt, verbose = false)

#####
##### bulk_drag: bulk neutral log-law surface stress into the coupling ρτˣ/ρτʸ fields
#####

@kernel function _drag_coefficient!(Cᵈ, grid, κ, z₀)
    i, j = @index(Global, NTuple)
    @inbounds begin
        z₁ = znode(i, j, 1, grid, Center(), Center(), Center()) - znode(i, j, 1, grid, Center(), Center(), Face())
        Cᵈ[i, j, 1] = (κ / log(z₁ / z₀))^2
    end
end

@kernel function _bulk_drag!(ρτˣ, ρτʸ, u, v, ρ, Cᵈ)
    i, j = @index(Global, NTuple)
    @inbounds begin
        uᶜ = (u[i, j, 1] + u[i+1, j, 1]) / 2
        vᶜ = (v[i, j, 1] + v[i, j+1, 1]) / 2
        U = sqrt(uᶜ^2 + vᶜ^2)
        ρτˣ[i, j, 1] = -ρ[i, j, 1] * Cᵈ[i, j, 1] * U * uᶜ
        ρτʸ[i, j, 1] = -ρ[i, j, 1] * Cᵈ[i, j, 1] * U * vᶜ
    end
end

function NumericalEarth.Atmospheres.bulk_drag(model::AtmosphereModel; roughness_length = 0.1, von_karman_constant = 0.4)
    grid = model.grid
    FT = eltype(grid)
    Cᵈ = Field{Center, Center, Nothing}(grid)
    launch!(architecture(grid), grid, :xy, _drag_coefficient!,
            Cᵈ, grid, convert(FT, von_karman_constant), convert(FT, roughness_length))

    ρτˣ = model.momentum.ρu.boundary_conditions.bottom.condition
    ρτʸ = model.momentum.ρv.boundary_conditions.bottom.condition
    u, v = model.velocities.u, model.velocities.v
    ρ = model.dynamics.total_density

    function apply_bulk_drag!(simulation)
        launch!(architecture(grid), grid, :xy, _bulk_drag!, ρτˣ, ρτʸ, u, v, ρ, Cᵈ)
        return nothing
    end

    return apply_bulk_drag!
end
