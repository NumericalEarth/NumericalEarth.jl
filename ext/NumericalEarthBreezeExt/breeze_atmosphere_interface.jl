#####
##### A Breeze atmosphere as the atmosphere of an Earth system model
#####

using Oceananigans: zspacing
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Fields: ZeroField
using Oceananigans.Grids: Center
using Oceananigans.Operators: ℑxᶠᵃᵃ, ℑyᵃᶠᵃ
using Breeze.AtmosphereModels: thermodynamic_density, dynamics_pressure, specific_humidity, bottom_precipitation_flux
using NumericalEarth: horizontal_view
using NumericalEarth.Atmospheres: AtmosphereThermodynamicsParameters
using NumericalEarth.EarthSystemModels: EarthSystemModels, component_model, DegreesKelvin
using NumericalEarth.Radiations: default_stefan_boltzmann_constant

const BreezeAtmosphere = Union{Breeze.AtmosphereModel, Simulation{<:Breeze.AtmosphereModel}}

@inline half_lowest_spacing(i, j, k, grid) = zspacing(i, j, 1, grid, Center(), Center(), Center()) / 2

function EarthSystemModels.surface_state(atmosphere::BreezeAtmosphere)
    model = component_model(atmosphere)
    grid  = model.grid
    FT    = eltype(grid)
    return (x_velocity                 = horizontal_view(model.velocities.u, 1),
            y_velocity                 = horizontal_view(model.velocities.v, 1),
            temperature                = horizontal_view(model.temperature, 1),
            specific_humidity          = horizontal_view(specific_humidity(model), 1),
            pressure                   = horizontal_view(dynamics_pressure(model.dynamics), 1),
            rainfall                   = bottom_precipitation_flux(model),
            surface_layer_height       = KernelFunctionOperation{Center, Center, Nothing}(half_lowest_spacing, grid),
            boundary_layer_height      = 600,
            thermodynamics_parameters  = AtmosphereThermodynamicsParameters(FT),
            gravitational_acceleration = model.thermodynamic_constants.gravitational_acceleration,
            temperature_units          = DegreesKelvin(),
            downwelling_shortwave      = ZeroField(),
            downwelling_longwave       = ZeroField(),
            stefan_boltzmann_constant  = convert(FT, default_stefan_boltzmann_constant))
end

# What each surface sends the atmosphere.
const breeze_boundary_names = (:sensible_heat,
                               :water_vapor,
                               :x_wind_stress,
                               :y_wind_stress,
                               :upwelling_longwave,
                               :absorbed_longwave,
                               :reflected_shortwave)

EarthSystemModels.boundaries(::BreezeAtmosphere) = (atmosphere_ocean   = breeze_boundary_names,
                                                    atmosphere_sea_ice = breeze_boundary_names,
                                                    atmosphere_land    = breeze_boundary_names)

# The atmosphere's bottom fluxes are the sums of what its surfaces send, per unit area of the cell; the stresses are
# interpolated to the faces of the momentum they force.
function EarthSystemModels.apply_boundaries!(atmosphere::BreezeAtmosphere, boundaries)
    model   = component_model(atmosphere)
    grid    = model.grid
    ocean   = boundaries.atmosphere_ocean
    sea_ice = boundaries.atmosphere_sea_ice
    land    = boundaries.atmosphere_land

    ρτˣ = model.momentum.ρu.boundary_conditions.bottom.condition
    ρτʸ = model.momentum.ρv.boundary_conditions.bottom.condition
    Jᴱ  = thermodynamic_density(model.formulation).boundary_conditions.bottom.condition.condition
    Jᵛ  = model.moisture_density.boundary_conditions.bottom.condition

    fill_halo_regions!(ocean.x_wind_stress)
    fill_halo_regions!(ocean.y_wind_stress)
    fill_halo_regions!(sea_ice.x_wind_stress)
    fill_halo_regions!(sea_ice.y_wind_stress)
    fill_halo_regions!(land.x_wind_stress)
    fill_halo_regions!(land.y_wind_stress)

    launch!(architecture(grid), grid, :xy, _assemble_atmosphere_fluxes!, ρτˣ, ρτʸ, Jᴱ, Jᵛ, ocean, sea_ice, land, grid)

    return nothing
end

@kernel function _assemble_atmosphere_fluxes!(ρτˣ, ρτʸ, Jᴱ, Jᵛ, ocean, sea_ice, land, grid)
    i, j = @index(Global, NTuple)
    @inbounds begin
        ρτˣ[i, j, 1] = ℑxᶠᵃᵃ(i, j, 1, grid, ocean.x_wind_stress) + ℑxᶠᵃᵃ(i, j, 1, grid, sea_ice.x_wind_stress) +
                       ℑxᶠᵃᵃ(i, j, 1, grid, land.x_wind_stress)
        ρτʸ[i, j, 1] = ℑyᵃᶠᵃ(i, j, 1, grid, ocean.y_wind_stress) + ℑyᵃᶠᵃ(i, j, 1, grid, sea_ice.y_wind_stress) +
                       ℑyᵃᶠᵃ(i, j, 1, grid, land.y_wind_stress)
        Jᴱ[i, j, 1]  = ocean.sensible_heat[i, j, 1] + sea_ice.sensible_heat[i, j, 1] + land.sensible_heat[i, j, 1]
        Jᵛ[i, j, 1]  = ocean.water_vapor[i, j, 1] + sea_ice.water_vapor[i, j, 1] + land.water_vapor[i, j, 1]
    end
end
