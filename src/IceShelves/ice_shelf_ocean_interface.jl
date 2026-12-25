#####
##### Friction velocity from ocean velocities under the ice
#####

using DocStringExtensions: TYPEDEF, TYPEDSIGNATURES

"""
$(TYPEDEF)

A friction velocity formulation that computes the friction velocity from the
ocean velocity averaged over the boundary layer beneath the ice shelf,

```math
u_* = \\max\\left[\\sqrt{C_d \\, (u^2 + v^2 + u_\\mathrm{bg}^2)}, \\, u_{*,\\min}\\right] ,
```

where ``C_d`` is a quadratic drag coefficient (default ``C_d = 0.0015``) and ``u_\\mathrm{bg}``
is a `background_velocity` that keeps the friction velocity (and thus the melt
rate) from vanishing when the resolved flow is at rest, for example to represent
unresolved tides (ISOMIP+ uses ``u_\\mathrm{bg} = 0.01`` m/s; default 0). This is the ice-shelf analog of
`MomentumBasedFrictionVelocity`, which is built from ice-ocean stress fields
that do not exist for a static ice shelf. The `minimum_friction_velocity` ``u_{*,\\min}``
(default 0) is the alternative low-velocity limit of [yung2025](@citet), who use
``u_{*,\\min} = 10^{-4}`` m/s.
"""
struct VelocityBasedFrictionVelocity{FT}
    drag_coefficient :: FT
    background_velocity :: FT
    minimum_friction_velocity :: FT
end

"""
$(TYPEDSIGNATURES)

Construct a [`VelocityBasedFrictionVelocity`](@ref).
"""
function VelocityBasedFrictionVelocity(FT::DataType = Oceananigans.defaults.FloatType;
                                       drag_coefficient = 0.0015,
                                       background_velocity = 0,
                                       minimum_friction_velocity = 0)
    return VelocityBasedFrictionVelocity(convert(FT, drag_coefficient),
                                         convert(FT, background_velocity),
                                         convert(FT, minimum_friction_velocity))
end

@inline ϕ²(i, j, k, grid, ϕ) = @inbounds ϕ[i, j, k]^2
@inline U²ᶜᶜᶜ(i, j, k, grid, u, v) = ℑxᶜᵃᵃ(i, j, k, grid, ϕ², u) + ℑyᵃᶜᵃ(i, j, k, grid, ϕ², v)

# A `Number` is a constant u★; otherwise u★ uses U² averaged over the top `H_TBL` of the wet column
@inline ice_shelf_friction_velocity(u★::Number, i, j, kd, grid, U², H_TBL) = u★

@inline function ice_shelf_friction_velocity(fv::VelocityBasedFrictionVelocity, i, j, kd, grid, U², H_TBL)
    Ū² = surface_layer_average(i, j, kd, grid, Center(), Center(), U², H_TBL)
    u★ = sqrt(fv.drag_coefficient * (Ū² + fv.background_velocity^2))
    return max(u★, fv.minimum_friction_velocity)
end

Base.summary(::VelocityBasedFrictionVelocity) = "VelocityBasedFrictionVelocity"

function Base.show(io::IO, fv::VelocityBasedFrictionVelocity)
    print(io, "VelocityBasedFrictionVelocity(drag_coefficient = ", fv.drag_coefficient,
              ", background_velocity = ", fv.background_velocity,
              ", minimum_friction_velocity = ", fv.minimum_friction_velocity, ")")
end

#####
##### The ice shelf-ocean interface
#####

"""
$(TYPEDEF)

Container for the melt-rate computation at the base of a static ice shelf,
following the sea ice-ocean interface pattern (`SeaIceOceanInterface`).
`fluxes` holds the 2D
`interface_heat` (W m⁻²), its kinematic form `temperature` (K m s⁻¹) and the `salt` flux out of the ocean,
the `freshwater` flux (m s⁻¹) into it, and `freshwater_heat_content`, and `temperature`, `salinity` and `friction_velocity` the interface
state at the ice base. `melt_physics` holds the optional `transfer_coefficients`,
`convective_limit`, `ice_heat_conduction` and `basal_slope`.
"""
mutable struct IceShelfOceanInterface{A, J, F, M, L, T, S, U, P}
    ice_concentration :: A
    fluxes :: J
    flux_formulation :: F
    melt_physics :: M
    liquidus :: L
    temperature :: T
    salinity :: S
    friction_velocity :: U
    properties :: P
end

"""
$(TYPEDSIGNATURES)

Build an `IceShelfOceanInterface` on `grid`, which is expected to be an
`ImmersedBoundaryGrid` with an immersed top (e.g. `GridFittedVerticalBoundaries`).
Melt is computed beneath the topmost wet cell of each column whose ice base lies below the top
of the domain, including drafts that only cut cell `k = Nz` partially. That cell is read from the
grid at every use, so the interface follows a draft that moves with the grid.

`ice_concentration` is the fraction of the immersed top of each column that is ice,
between 0 and 1: a number (default 1), a function of `(x, y)`, an array or a field.
The heat, salt and melt fluxes are scaled by it, so an immersed top with
`ice_concentration = 0` is inert, like rock. It may be changed during a simulation
with `set!(interface.ice_concentration, ...)`.

The default `flux_formulation` is a `ThreeEquationHeatFlux` with
friction-velocity-based transfer coefficients (αₕ = 0.0095, αₛ = αₕ/35) and
``u_*`` computed from the sub-shelf ocean velocities with drag coefficient
``C_d = 0.0015``.

The default `liquidus = nothing` is a [`TEOS10Liquidus`](@ref) with the reference density of a
`TEOS10EquationOfState` and the buoyancy's gravitational acceleration when the ocean provides them.

The ocean's reference density and heat capacity are read from its equation of state when the
fluxes are computed, so they are not stored on the interface.

`boundary_layer_thickness` sets the fixed physical thickness over which the
ocean state feeding the melt-rate solver is averaged, default 30 m
(Mathiot et al., 2017).

Optional melt physics for a `ThreeEquationHeatFlux`, all off by default:

- `transfer_coefficients = StratFeedback()` reduces the transfer coefficients
  under meltwater stratification (see [`StratFeedback`](@ref)).
  `transfer_coefficients = RotatingBoundaryLayerTransfer()` instead uses the velocity- and
  stability-dependent coefficients of [holland1999modeling](@citet), with the Coriolis
  parameter of the ocean model (see [`RotatingBoundaryLayerTransfer`](@ref)).
- `convective_limit = ConvectiveMeltLimit()` bounds the transfer coefficients
  from below by convective melting on a sloping base (see [`ConvectiveMeltLimit`](@ref)).
  It needs `basal_slope`, the magnitude of the ice-base gradient ``|∇z_d|``:
  a number, a function of `(x, y)`, an array or a field.
- `ice_heat_conduction = IceHeatConduction()` conducts heat into the ice
  (see [`IceHeatConduction`](@ref)); `IceHeatConduction(advective = true)` uses the
  advective–diffusive ice temperature profile of a melting ice shelf.

The fluxes are computed by `compute_ice_shelf_fluxes!(interface, ocean)`, where `ocean` is a
`Simulation` or an ocean model. Call it every time step so that the fluxes applied by
[`ice_shelf_tracer_forcing`](@ref) stay in sync with the ocean state, for example with
`add_callback!(simulation, sim -> compute_ice_shelf_fluxes!(interface, sim), IterationInterval(1))`.
"""
function IceShelfOceanInterface(grid;
                                flux_formulation = ThreeEquationHeatFlux(eltype(grid);
                                                                         friction_velocity = VelocityBasedFrictionVelocity(eltype(grid))),
                                liquidus = nothing,
                                ice_concentration = 1,
                                latent_heat = 334e3,
                                ice_salinity = 0,
                                boundary_layer_thickness = 30,
                                transfer_coefficients = nothing,
                                convective_limit = nothing,
                                ice_heat_conduction = nothing,
                                basal_slope = nothing)

    FT = eltype(grid)

    F = Field{Center, Center, Nothing}
    ℵ = F(grid)
    set!(ℵ, ice_concentration)

    fluxes = (interface_heat          = F(grid),
              temperature             = F(grid),
              salt                    = F(grid),
              freshwater              = F(grid),
              freshwater_heat_content = F(grid))

    if !isnothing(convective_limit) && isnothing(basal_slope)
        throw(ArgumentError("convective_limit requires basal_slope"))
    end

    melt_physics = (; transfer_coefficients, convective_limit, ice_heat_conduction,
                      basal_slope = slope_field(grid, basal_slope))

    temperature = F(grid)
    salinity = F(grid)
    friction_velocity = F(grid)

    properties = (latent_heat              = convert(FT, latent_heat),
                  ice_salinity             = convert(FT, ice_salinity),
                  boundary_layer_thickness = convert(FT, boundary_layer_thickness))

    return IceShelfOceanInterface(ℵ, fluxes, flux_formulation, melt_physics, liquidus,
                                  temperature, salinity, friction_velocity, properties)
end

slope_field(grid, ::Nothing) = nothing

function slope_field(grid, basal_slope)
    slope = Field{Center, Center, Nothing}(grid)
    set!(slope, basal_slope)
    return slope
end

# Topmost wet cell of an ice-covered column; 0 in open-ocean and fully immersed columns
@inline function ice_draft_cell(i, j, grid)
    k = clamp(wet_top_cell(i, j, grid), 1, grid.Nz)
    covered = (immersed_top_height(i, j, grid) < rnode(i, j, grid.Nz+1, grid, Center(), Center(), Face())) &
              !immersed_cell(i, j, k, grid)
    return ifelse(covered, k, 0)
end

@inline wet_top_cell(i, j, grid) = grid.Nz
@inline wet_top_cell(i, j, ibg::ImmersedTopIBG) = top_cell(i, j, ibg.underlying_grid, ibg.immersed_boundary)

Base.summary(::IceShelfOceanInterface) = "IceShelfOceanInterface"

function Base.show(io::IO, interface::IceShelfOceanInterface)
    print(io, summary(interface), '\n')
    print(io, "├── flux_formulation: ", summary(interface.flux_formulation), '\n')
    print(io, "├── liquidus: ", liquidus_summary(interface.liquidus), '\n')
    for name in (:transfer_coefficients, :convective_limit, :ice_heat_conduction)
        physics = interface.melt_physics[name]
        isnothing(physics) || print(io, "├── ", name, ": ", physics, '\n')
    end
    print(io, "└── properties: ", interface.properties)
end

liquidus_summary(liquidus) = summary(liquidus)
liquidus_summary(::Nothing) = "from the ocean's equation of state"
