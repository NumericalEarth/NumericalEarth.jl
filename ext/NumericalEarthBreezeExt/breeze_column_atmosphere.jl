#####
##### Breeze's spectral atmosphere, on a grid of columns, as the atmosphere of an Earth system model
#####

using Oceananigans: prognostic_state, restore_prognostic_state!
using Oceananigans.Fields: interior
using Oceananigans.Grids: OrthogonalSphericalShellGrid, Flat, Bounded
using Breeze: TKEBasedTurbulenceClosure, LiquidIcePotentialTemperatureFormulation, DryExponent

# The grid of Breeze's spectral dynamics: a column at each point of a SpeedyWeather ring grid
const ColumnGrid               = OrthogonalSphericalShellGrid{<:Any, Flat, Flat, Bounded}
const SpectralBreezeModel      = Breeze.AtmosphereModel{<:Any, <:Any, <:Any, <:Any, <:ColumnGrid}
const SpectralBreezeAtmosphere = Union{SpectralBreezeModel, Simulation{<:SpectralBreezeModel}}

"""
$(TYPEDSIGNATURES)

Return Breeze's spectral `AtmosphereModel` on `grid`, a `spectral_column_grid`, to couple as the `atmosphere` of an
`EarthSystemModel`. The coupler writes the surface fluxes into the `surface_fluxes` of its moist turbulent mixing, which
needs `microphysics` and a `TKEBasedTurbulenceClosure`, and, with a `RadiativeTransferModel` as `radiation`, the
surface the radiation sees, whose temperature starts at `surface_temperature` unless the radiation configures it.
"""
function NumericalEarth.Atmospheres.atmosphere_model(grid::ColumnGrid;
                                                     microphysics = nothing,
                                                     radiation = nothing,
                                                     closure = TKEBasedTurbulenceClosure(eltype(grid)),
                                                     surface_temperature = 288,
                                                     thermodynamic_constants = ThermodynamicConstants(eltype(grid)))

    isnothing(microphysics) && throw(ArgumentError("a coupled spectral atmosphere needs microphysics"))
    closure isa TKEBasedTurbulenceClosure || throw(ArgumentError("a coupled spectral atmosphere needs a TKEBasedTurbulenceClosure"))

    radiation = materialize_surface_radiation(radiation, grid, surface_temperature)
    dynamics  = Breeze.HydrostaticEquations.HydrostaticDynamics(discretization = Breeze.HydrostaticEquations.SpectralTransform())
    formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent())

    return Breeze.AtmosphereModel(grid; dynamics, coriolis = nothing, microphysics, radiation, closure,
                                  thermodynamic_constants, formulation)
end

# The surface fluxes summed over ocean, sea ice and land, the stress being the force on the air. The surface temperature
# is the one the radiation sees, or the air temperature at the lowest level without a radiative transfer model.
function EarthSystemModels.apply_boundaries!(atmosphere::SpectralBreezeAtmosphere, boundaries)
    model   = component_model(atmosphere)
    grid    = model.grid
    fluxes  = model.closure_fields.surface_fluxes
    ocean   = boundaries.atmosphere_ocean
    sea_ice = boundaries.atmosphere_sea_ice
    land    = boundaries.atmosphere_land

    launch!(architecture(grid), grid, :xy, _assemble_column_surface_fluxes!, fluxes, ocean, sea_ice, land)

    if model.radiation isa Breeze.RadiativeTransferModel
        rtm     = model.radiation
        surface = rtm.surface_radiation
        σ       = convert(eltype(grid), default_stefan_boltzmann_constant)
        launch!(architecture(grid), grid, :xy, _assemble_lower_boundary!,
                surface.surface_temperature, surface.surface_emissivity, surface.direct_surface_albedo,
                surface.diffuse_surface_albedo, ocean, sea_ice, land, rtm.downwelling_shortwave_flux,
                rtm.downwelling_longwave_flux, σ)
        parent(fluxes.surface_temperature) .= parent(surface.surface_temperature)
    else
        interior(fluxes.surface_temperature) .= view(interior(model.temperature), :, :, 1:1)
    end

    return nothing
end

@kernel function _assemble_column_surface_fluxes!(fluxes, ocean, sea_ice, land)
    i, j = @index(Global, NTuple)
    @inbounds begin
        fluxes.x_stress[i, j, 1]           = ocean.x_wind_stress[i, j, 1] + sea_ice.x_wind_stress[i, j, 1] + land.x_wind_stress[i, j, 1]
        fluxes.y_stress[i, j, 1]           = ocean.y_wind_stress[i, j, 1] + sea_ice.y_wind_stress[i, j, 1] + land.y_wind_stress[i, j, 1]
        fluxes.sensible_heat_flux[i, j, 1] = ocean.sensible_heat[i, j, 1] + sea_ice.sensible_heat[i, j, 1] + land.sensible_heat[i, j, 1]
        fluxes.vapor_flux[i, j, 1]         = ocean.water_vapor[i, j, 1]   + sea_ice.water_vapor[i, j, 1]   + land.water_vapor[i, j, 1]
    end
end

# The precipitation of the last step, which a restored atmosphere presents at its first coupling point
function Oceananigans.prognostic_state(model::SpectralBreezeModel)
    precipitation = Breeze.HydrostaticEquations.surface_precipitation_flux(model.dynamics)
    return merge(invoke(prognostic_state, Tuple{Breeze.AtmosphereModel}, model),
                 (; surface_precipitation = (total  = prognostic_state(precipitation.total),
                                             frozen = prognostic_state(precipitation.frozen))))
end

function Oceananigans.restore_prognostic_state!(restored::SpectralBreezeModel, from)
    invoke(restore_prognostic_state!, Tuple{Breeze.AtmosphereModel, Any}, restored, from)
    precipitation = Breeze.HydrostaticEquations.surface_precipitation_flux(restored.dynamics)
    restore_prognostic_state!(precipitation.total,  from.surface_precipitation.total)
    restore_prognostic_state!(precipitation.frozen, from.surface_precipitation.frozen)
    return restored
end
