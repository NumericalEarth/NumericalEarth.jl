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
using NumericalEarth.EarthSystemModels: EarthSystemModels, component_model, DegreesKelvin, WaterSurface, IceSurface,
                                        default_gravitational_acceleration
using NumericalEarth.Radiations: SurfaceRadiationProperties, default_stefan_boltzmann_constant, default_water_emissivity

const BreezeAtmosphere = Union{Breeze.AtmosphereModel, Simulation{<:Breeze.AtmosphereModel}}

@inline half_lowest_spacing(i, j, k, grid) = zspacing(i, j, 1, grid, Center(), Center(), Center()) / 2

# Breeze stores its downwelling fluxes negative; they are presented positive downward.
function EarthSystemModels.surface_state(atmosphere::BreezeAtmosphere)
    model = component_model(atmosphere)
    grid  = model.grid
    FT    = eltype(grid)

    if model.radiation isa Breeze.RadiativeTransferModel
        radiation = (downwelling_shortwave = - horizontal_view(model.radiation.downwelling_shortwave_flux, 1),
                     downwelling_longwave  = - horizontal_view(model.radiation.downwelling_longwave_flux, 1))
    else
        radiation = (downwelling_shortwave = ZeroField(),
                     downwelling_longwave  = ZeroField())
    end

    state = (x_velocity                 = horizontal_view(model.velocities.u, 1),
             y_velocity                 = horizontal_view(model.velocities.v, 1),
             temperature                = horizontal_view(model.temperature, 1),
             specific_humidity          = horizontal_view(specific_humidity(model), 1),
             pressure                   = horizontal_view(dynamics_pressure(model.dynamics), 1),
             rainfall                   = bottom_precipitation_flux(model),
             surface_layer_height       = KernelFunctionOperation{Center, Center, Nothing}(half_lowest_spacing, grid),
             boundary_layer_height      = 600,
             thermodynamics_parameters  = AtmosphereThermodynamicsParameters(FT),
             gravitational_acceleration = default_gravitational_acceleration,
             temperature_units          = DegreesKelvin(),
             stefan_boltzmann_constant  = convert(FT, default_stefan_boltzmann_constant))

    return merge(state, radiation)
end

function EarthSystemModels.surface_radiative_properties(atmosphere::BreezeAtmosphere, ::WaterSurface)
    if component_model(atmosphere).radiation isa Breeze.RadiativeTransferModel
        return SurfaceRadiationProperties(0.05, default_water_emissivity)
    else
        return nothing
    end
end

function EarthSystemModels.surface_radiative_properties(atmosphere::BreezeAtmosphere, ::IceSurface)
    if component_model(atmosphere).radiation isa Breeze.RadiativeTransferModel
        return SurfaceRadiationProperties(0.7, 1.0)
    else
        return nothing
    end
end

# What each surface sends the atmosphere
function EarthSystemModels.boundaries(atmosphere::BreezeAtmosphere)
    if component_model(atmosphere).radiation isa Breeze.RadiativeTransferModel
        names = (:sensible_heat, 
                 :water_vapor, 
                 :x_wind_stress, 
                 :y_wind_stress,
                 :upwelling_longwave, 
                 :absorbed_longwave, 
                 :reflected_shortwave)
    else
        names = (:sensible_heat, 
                 :water_vapor, 
                 :x_wind_stress, 
                 :y_wind_stress)
    end
    return (atmosphere_ocean = names, atmosphere_sea_ice = names, atmosphere_land = names)
end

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

    if model.radiation isa Breeze.RadiativeTransferModel
        rtm     = model.radiation
        surface = rtm.surface_radiation
        σ       = convert(eltype(grid), default_stefan_boltzmann_constant)
        launch!(architecture(grid), grid, :xy, _assemble_lower_boundary!,
                surface.surface_temperature, surface.surface_emissivity, surface.direct_surface_albedo,
                surface.diffuse_surface_albedo, ocean, sea_ice, land, rtm.downwelling_shortwave_flux,
                rtm.downwelling_longwave_flux, σ)
    end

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

# The surface the radiative transfer model sees: the emissivity that absorbs what the surfaces absorb, the temperature
# whose emission is what they emit, and the albedo that reflects what they reflect, where the sun shines. The
# downwelling fluxes at k = 1 are negative.
@kernel function _assemble_lower_boundary!(surface_temperature, surface_emissivity, direct_surface_albedo,
                                           diffuse_surface_albedo, ocean, sea_ice, land, ℐꜜˢʷ, ℐꜜˡʷ, σ)
    i, j = @index(Global, NTuple)
    @inbounds begin
        ℐₐˡʷ = ocean.absorbed_longwave[i, j, 1]   + sea_ice.absorbed_longwave[i, j, 1]   + land.absorbed_longwave[i, j, 1]
        ℐꜛˡʷ = ocean.upwelling_longwave[i, j, 1]  + sea_ice.upwelling_longwave[i, j, 1]  + land.upwelling_longwave[i, j, 1]
        ℐᵣˢʷ = ocean.reflected_shortwave[i, j, 1] + sea_ice.reflected_shortwave[i, j, 1] + land.reflected_shortwave[i, j, 1]

        ϵ = ℐₐˡʷ / ℐꜜˡʷ[i, j, 1]
        T = (ℐꜛˡʷ / (σ * ϵ))^(one(ϵ) / 4)
        α = ifelse(ℐꜜˢʷ[i, j, 1] < 0, - ℐᵣˢʷ / ℐꜜˢʷ[i, j, 1], direct_surface_albedo[i, j, 1])

        surface_emissivity[i, j, 1]     = ϵ
        surface_temperature[i, j, 1]    = T
        direct_surface_albedo[i, j, 1]  = α
        diffuse_surface_albedo[i, j, 1] = α
    end
end
