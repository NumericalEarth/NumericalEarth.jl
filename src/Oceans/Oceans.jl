module Oceans

export ocean_simulation, nested_ocean_model, nested_ocean_simulation, river_mouth_vertical_diffusivity, SlabOcean, PrescribedOcean,
       TwoColorRadiation, ChlorophyllOptics, absorption_coefficient, equivalent_chlorophyll,
       earth_tidal_harmonics, earth_tidal_constituents, Frazil

using Adapt: Adapt, adapt
using Dates: Dates, DateTime
using KernelAbstractions: @kernel, @index
using Oceananigans: Oceananigans, TimeStepCallsite, instantiated_location
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Advection: WENO, WENOVectorInvariant
using Oceananigans.Architectures: architecture
using Oceananigans.BoundaryConditions: DefaultBoundaryCondition, DiscreteBoundaryFunction,
                                       FieldBoundaryConditions, FluxBoundaryCondition,
                                       IMEXFluxBoundaryCondition, IMEXFlux, TidalHarmonics, getbc
using Oceananigans.BuoyancyFormulations: BuoyancyForce, SeawaterBuoyancy
using Oceananigans.Coriolis: HydrostaticSphericalCoriolis
using Oceananigans.Fields: Field, CenterField, compute!, set!, interior
using Oceananigans.Forcings: Forcings, MultipleForcings, DiscreteForcing
using Oceananigans.Grids: Grids, inactive_node, peripheral_node, Face, Center, xspacings, yspacings, znodes, znode, rnode,
                          RectilinearGrid
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid, ImmersedBoundaryCondition, MutableGridOfSomeKind
using Oceananigans.Models.HydrostaticFreeSurfaceModels: HydrostaticFreeSurfaceModel
using Oceananigans.Models.HydrostaticFreeSurfaceModels.SplitExplicitFreeSurfaces: SplitExplicitFreeSurface
using Oceananigans.Models.NonhydrostaticModels: NonhydrostaticModel
using Oceananigans.MultiRegion: MultiRegionGrids, ConformalCubedSphereGridOfSomeKind, number_of_regions
using Oceananigans.OrthogonalSphericalShellGrids: OrthogonalSphericalShellGrids, TripolarGrid
using Oceananigans.Operators: Δzᶜᶜᶜ, active_weighted_ℑxyᶠᶜᶜ, active_weighted_ℑxyᶜᶠᶜ, ℑxᶠᵃᵃ, ℑyᵃᶠᵃ, ∂xᶠᶜᶜ, ∂yᶜᶠᶜ
using Oceananigans.Simulations: Simulation, Callback, add_callback!
using Oceananigans.TimeSteppers: Clock
using Oceananigans.TurbulenceClosures: κzᶜᶜᶠ, VerticalScalarDiffusivity
using Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities: CATKEVerticalDiffusivity,
                                                                     CATKEEquation
using Oceananigans.Units: minutes, hours
using Oceananigans.Utils: Utils, with_tracers, launch!, IterationInterval, SIGNATURES, TYPEDSIGNATURES,
                          MultiRegionObject, @apply_regionally, construct_regionally, getregion, _getregion
using ClimaSeaIce.SeaIceThermodynamics: melting_temperature, LinearLiquidus
using SeawaterPolynomials: SeawaterPolynomials
using SeawaterPolynomials.TEOS10: TEOS10EquationOfState, θᴾ_from_θ

@static if isdefined(Oceananigans.Utils, Symbol("@regional"))
    using Oceananigans.Utils: @regional
else
    using NumericalEarth: @regional
end

using ..EarthSystemModels: EarthSystemModels,
                           ocean_surface_velocities,
                           ocean_surface_salinity,
                           DegreesKelvin,
                           default_stop_time,
                           heat_capacity

using ..EarthSystemModels.InterfaceComputations: InterfaceComputations, 
                                                 ComponentExchanger, 
                                                 state2dindex, 
                                                 interface_kernel_parameters,
                                                 vector_component_boundary_conditions,
                                                 immersed_top_height

default_gravitational_acceleration = Oceananigans.defaults.gravitational_acceleration
default_planet_rotation_rate = Oceananigans.defaults.planet_rotation_rate

struct Default{V}
    value :: V
end

"""
$(SIGNATURES)

Either return `default.value`, an `alternative_default`, or an `override`.

The purpose of this function is to help define constructors with "configuration-dependent" defaults.
For example, the default bottom drag should be 0 for a single column model, but 0.003 for a global model.
We therefore need a way to specify both the "normal" default 0.003 as well as the "alternative default" 0,
all while respecting user input and changing this to a new value if specified.
"""
default_or_override(default::Default, possibly_alternative_default=default.value) = possibly_alternative_default
default_or_override(override, alternative_default=nothing) = override

include("slab_ocean.jl")
include("prescribed_ocean.jl")
include("earth_tides.jl")
include("barotropic_potential_forcing.jl")
include("radiative_forcing.jl")
include("multiple_surface_fluxes.jl")
include("frazil.jl")
include("ocean_simulation.jl")
include("nonhydrostatic_ocean_simulation.jl")
include("surface_layer_velocities.jl")
include("assemble_net_ocean_fluxes.jl")
include("nested_ocean/ocean_boundary_bands.jl")
include("nested_ocean/ocean_open_boundaries.jl")
include("nested_ocean/ocean_inverse_barometer.jl")
include("nested_ocean/ocean_boundary_relaxation.jl")
include("nested_ocean/ocean_boundary_bathymetry.jl")
include("nested_ocean/ocean_boundary_exchanger.jl")
include("nested_ocean/nested_ocean_model.jl")

forcing_barotropic_potential(nm::NestedModel) = forcing_barotropic_potential(nm.child)

frazil(ocean::Simulation{<:NestedModel}) = frazil(ocean.model.child)
add_frazil!(ocean::Simulation{<:NestedModel}, frazil::Frazil) = add_frazil!(ocean.model.child, frazil)

@regional TwoColorRadiation, BarotropicPotentialForcing, MultipleFluxes

@inline Utils.getregion(f::FreshwaterExchange{name}, r) where name =
    FreshwaterExchange{name}(_getregion(f.carrying_flux, r),
                             _getregion(f.content_flux, r),
                             _getregion(f.additional, r))

@inline Utils._getregion(f::FreshwaterExchange{name}, r) where name =
    FreshwaterExchange{name}(getregion(f.carrying_flux, r),
                             getregion(f.content_flux, r),
                             getregion(f.additional, r))

#####
##### Extend utility functions to grab the state of the ocean
#####

# An ocean simulation is not a sea ice model — used to catch swapped positional
# args in the convenience constructors (e.g. `OceanSeaIceModel`).
EarthSystemModels.is_sea_ice_component(::OceananigansModelSimulations) = false

EarthSystemModels.ocean_salinity(ocean::OceananigansModelSimulations)    = ocean.model.tracers.S
EarthSystemModels.ocean_temperature(ocean::OceananigansModelSimulations) = ocean.model.tracers.T

function EarthSystemModels.ocean_surface_salinity(ocean::OceananigansModelSimulations)
    kᴺ = size(ocean.model.grid, 3)
    return construct_regionally(view, ocean.model.tracers.S.data, :, :, kᴺ:kᴺ)
end

function EarthSystemModels.ocean_surface_temperature(ocean::OceananigansModelSimulations)
    kᴺ = size(ocean.model.grid, 3)
    return construct_regionally(view, ocean.model.tracers.T.data, :, :, kᴺ:kᴺ)
end

function EarthSystemModels.ocean_surface_velocities(ocean::OceananigansModelSimulations)
    kᴺ = size(ocean.model.grid, 3)
    return view(ocean.model.velocities.u, :, :, kᴺ), view(ocean.model.velocities.v, :, :, kᴺ)
end

@kernel function _ocean_state_to_potential_temperature!(Tᵉˣ, Tᵒᶜ, Sᵒᶜ, kᴺ)
    i, j = @index(Global, NTuple)
    @inbounds Tᵉˣ[i, j, 1] = θᴾ_from_θ(max(0, Sᵒᶜ[i, j, kᴺ]), Tᵒᶜ[i, j, kᴺ])
end

function EarthSystemModels.interpolate_state!(exchanger, grid, ocean::OceananigansModelSimulations, coupled_model)
    Tᵉˣ = exchanger.state.T
    Tᵒᶜ = ocean.model.tracers.T
    Sᵒᶜ = ocean.model.tracers.S
    kᴺ = size(ocean.model.grid, 3)
    arch = architecture(ocean.model.grid)
    params = interface_kernel_parameters(grid)
    @apply_regionally launch!(arch, grid, params, _ocean_state_to_potential_temperature!, Tᵉˣ, Tᵒᶜ, Sᵒᶜ, kᴺ)
    return nothing
end

function EarthSystemModels.InterfaceComputations.ComponentExchanger(ocean::OceananigansModelSimulations, grid)
    ocean_grid = ocean.model.grid

    if ocean_grid == grid
        u = ocean.model.velocities.u
        v = ocean.model.velocities.v
        S = ocean.model.tracers.S
    else
        u = Field{Center, Center, Nothing}(grid)
        v = Field{Center, Center, Nothing}(grid)
        S = Field{Center, Center, Nothing}(grid)
    end

    T = Field{Center, Center, Nothing}(grid)

    # Near-surface vertical tracer diffusivity, evaluated lazily inside the
    # interface flux kernel by formulations that consume it (`InteriorDiffusivity`).
    model = ocean.model
    temperature_index = findfirst(name -> name === :T, collect(keys(model.tracers)))
    κ = KernelFunctionOperation{Center, Center, Nothing}(Σκzᴺ,
                                                         ocean_grid,
                                                         model.closure,
                                                         model.closure_fields,
                                                         Val(temperature_index),
                                                         model.clock,
                                                         Oceananigans.fields(model))

    return ComponentExchanger((; u, v, T, S, κ), nothing)
end

#####
##### Near-surface vertical diffusivity assessment
#####

# Total vertical tracer diffusivity at the surface. Falls back to zero for closures without vertical diffusivity
@inline Σκzᶜᶜᶠ(i, j, k, grid, closure, K, id, clock, model_fields) = κzᶜᶜᶠ(i, j, k, grid, closure, K, id, clock, model_fields)

@inline Σκzᶜᶜᶠ(i, j, k, grid, closure::Tuple{}, K::Tuple{}, id, clock, model_fields) = zero(grid)

@inline Σκzᶜᶜᶠ(i, j, k, grid, closure::Tuple{<:Any}, K::Tuple{<:Any}, id, clock, model_fields) =
    κzᶜᶜᶠ(i, j, k, grid, closure[1], K[1], id, clock, model_fields)

@inline Σκzᶜᶜᶠ(i, j, k, grid, closure::Tuple{<:Any, <:Any}, K::Tuple{<:Any, <:Any}, id, clock, model_fields) =
    κzᶜᶜᶠ(i, j, k, grid, closure[1], K[1], id, clock, model_fields) +
    κzᶜᶜᶠ(i, j, k, grid, closure[2], K[2], id, clock, model_fields)

@inline Σκzᶜᶜᶠ(i, j, k, grid, closure::Tuple{<:Any, <:Any, <:Any}, K::Tuple{<:Any, <:Any, <:Any}, id, clock, model_fields) =
    κzᶜᶜᶠ(i, j, k, grid, closure[1], K[1], id, clock, model_fields) +
    κzᶜᶜᶠ(i, j, k, grid, closure[2], K[2], id, clock, model_fields) +
    κzᶜᶜᶠ(i, j, k, grid, closure[3], K[3], id, clock, model_fields)

@inline Σκzᶜᶜᶠ(i, j, k, grid, closure::Tuple{<:Any, <:Any, <:Any, <:Any}, K::Tuple{<:Any, <:Any, <:Any, <:Any}, id, clock, model_fields) =
    κzᶜᶜᶠ(i, j, k, grid, closure[1], K[1], id, clock, model_fields) +
    κzᶜᶜᶠ(i, j, k, grid, closure[2], K[2], id, clock, model_fields) +
    κzᶜᶜᶠ(i, j, k, grid, closure[3], K[3], id, clock, model_fields) +
    κzᶜᶜᶠ(i, j, k, grid, closure[4], K[4], id, clock, model_fields)

@inline Σκzᶜᶜᶠ(i, j, k, grid, closure::Tuple, K::Tuple, id, clock, model_fields) =
    κzᶜᶜᶠ(i, j, k, grid,  closure[1],     K[1],     id, clock, model_fields) +
    Σκzᶜᶜᶠ(i, j, k, grid, closure[2:end], K[2:end], id, clock, model_fields)

@inline function Σκzᴺ(i, j, k, grid, closure, K, id, clock, model_fields)
    Nz = size(grid, 3)
    return Σκzᶜᶜᶠ(i, j, Nz, grid, closure, K, id, clock, model_fields)
end

@inline net_flux(condition) = condition
@inline net_flux(bc::MultipleFluxes) = bc.flux_field
@inline net_flux(bc::DiscreteBoundaryFunction) = net_flux(bc.func)
@inline net_flux(bc::IMEXFlux) = net_flux(bc.explicit_flux)
@inline net_flux(f::DiscreteForcing)   = f.parameters
@inline net_flux(mf::MultipleForcings) = net_flux(mf.forcings[1])

# The implicit coefficient λ of an affine surface flux; `nothing` when the flux has no implicit part.
@inline net_flux_coefficient(condition) = nothing
@inline net_flux_coefficient(bc::IMEXFlux) = net_flux(bc.implicit_coefficient)

_extract_top_flux(grid, bcs, extractor) = extractor(bcs.top.condition)

function _extract_top_flux(grid::MultiRegionGrids, bcs, extractor)
    parts = ntuple(r -> extractor(getregion(bcs, r).top.condition), number_of_regions(grid))
    first(parts) isa Field || return first(parts)

    loc = instantiated_location(first(parts))
    data = MultiRegionObject(map(f -> f.data, parts))
    boundary_conditions = MultiRegionObject(map(f -> f.boundary_conditions, parts))
    return Field(loc, grid; data, boundary_conditions)
end

function EarthSystemModels.InterfaceComputations.net_fluxes(ocean::OceananigansModelSimulations)
    # TODO: Generalize this to work with any ocean model
    grid = ocean.model.grid
    u_bcs = ocean.model.velocities.u.boundary_conditions
    v_bcs = ocean.model.velocities.v.boundary_conditions
    net_ocean_surface_fluxes = (; u = _extract_top_flux(grid, u_bcs, net_flux),
                                  v = _extract_top_flux(grid, v_bcs, net_flux),
                                  u_coefficient = _extract_top_flux(grid, u_bcs, net_flux_coefficient),
                                  v_coefficient = _extract_top_flux(grid, v_bcs, net_flux_coefficient))

    tracers = ocean.model.tracers
    ocean_surface_tracer_fluxes = NamedTuple(name => _extract_top_flux(grid, tracers[name].boundary_conditions, net_flux) for name in keys(tracers))

    η_grid = ocean.model.free_surface isa SplitExplicitFreeSurface ? ocean.model.free_surface.displacement.grid : grid
    freshwater_volume_flux = _extract_top_flux(η_grid, tracers.S.boundary_conditions, extract_freshwater_flux)
    freshwater_heat_content = _extract_top_flux(grid, tracers.T.boundary_conditions, cond -> freshwater_exchange(cond).content_flux)

    fluxes = merge(ocean_surface_tracer_fluxes, net_ocean_surface_fluxes,
                   (; η = freshwater_volume_flux,
                      freshwater_heat_content))

    return fluxes
end

end # module
