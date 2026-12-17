#####
##### A Terrarium land simulation as the land of an Earth system model
#####

# The top soil layer of a Terrarium field, on the grid the land couples on: the columns, or the rings of a
# `ColumnRingGrid` whose columns are its ring points.
top_layer(field, grid) = horizontal_view(field, size(field.grid, 3))

function top_layer(field, grid::Terrarium.ColumnRingGrid)
    all(grid.mask) || throw(ArgumentError("a Terrarium land couples on a ColumnRingGrid whose mask holds every ring point"))
    return RingGrids.Field(view(interior(field), :, 1, size(field.grid, 3)), grid.rings)
end

# The top soil layer's temperature (°C) and saturation; the land covers its whole grid.
function EarthSystemModels.surface_state(land::TerrariumSimulation)
    state = land.model.state
    grid  = land.model.grid
    return (temperature       = top_layer(state.temperature, grid),
            temperature_units = DegreesCelsius(),
            saturation        = top_layer(state.saturation_water_ice, grid),
            area_fraction     = ConstantField(one(eltype(land.model))))
end

EarthSystemModels.boundaries(::TerrariumSimulation) =
    (atmosphere_land = (:interface_temperature, 
                        :sensible_heat, 
                        :latent_heat, 
                        :surface_energy, 
                        :upwelling_longwave,
                        :reflected_shortwave),
     atmosphere      = (:temperature, 
                        :specific_humidity, 
                        :pressure, 
                        :x_velocity, 
                        :y_velocity, 
                        :rainfall, 
                        :snowfall,
                        :downwelling_shortwave, 
                        :downwelling_longwave))

"""
$(SIGNATURES)

Write what the land receives into the inputs of Terrarium's deferred surface energy balance: the interface
temperature as the skin temperature, the turbulent fluxes, the net surface energy flux (positive upward) as the ground
heat flux, the upwelling and downwelling radiation, and the near-surface air (temperature in kelvin from the
atmosphere), wind speed and precipitation.
"""
function EarthSystemModels.apply_boundaries!(land::TerrariumSimulation, boundaries)
    state     = land.model.state
    grid      = state.temperature.grid
    terrarium = (skin_temperature       = state.skin_temperature,
                 sensible_heat_flux     = state.sensible_heat_flux,
                 latent_heat_flux       = state.latent_heat_flux,
                 ground_heat_flux       = state.ground_heat_flux,
                 surface_shortwave_up   = state.surface_shortwave_up,
                 surface_longwave_up    = state.surface_longwave_up,
                 surface_shortwave_down = state.surface_shortwave_down,
                 surface_longwave_down  = state.surface_longwave_down,
                 air_temperature        = state.air_temperature,
                 specific_humidity      = state.specific_humidity,
                 air_pressure           = state.air_pressure,
                 windspeed              = state.windspeed,
                 rainfall               = state.rainfall,
                 snowfall               = state.snowfall)

    launch!(architecture(grid), grid, :xy, _apply_terrarium_boundaries!, terrarium, boundaries.atmosphere_land, boundaries.atmosphere)

    return nothing
end

# The surface energy balance fields are windowed on the top of the ground, at its last index.
@kernel function _apply_terrarium_boundaries!(terrarium, atmosphere_land, atmosphere)
    i, j = @index(Global, NTuple)

    @inbounds begin
        uᵃᵗ = atmosphere.x_velocity[i, j, 1]
        vᵃᵗ = atmosphere.y_velocity[i, j, 1]

        terrarium.skin_temperature[i, j, end]       = convert_from_kelvin(DegreesCelsius(), atmosphere_land.interface_temperature[i, j, 1])
        terrarium.sensible_heat_flux[i, j, end]     = atmosphere_land.sensible_heat[i, j, 1]
        terrarium.latent_heat_flux[i, j, end]       = atmosphere_land.latent_heat[i, j, 1]
        terrarium.ground_heat_flux[i, j, end]       = atmosphere_land.surface_energy[i, j, 1]
        terrarium.surface_shortwave_up[i, j, end]   = atmosphere_land.reflected_shortwave[i, j, 1]
        terrarium.surface_longwave_up[i, j, end]    = atmosphere_land.upwelling_longwave[i, j, 1]
        terrarium.surface_shortwave_down[i, j, end] = atmosphere.downwelling_shortwave[i, j, 1]
        terrarium.surface_longwave_down[i, j, end]  = atmosphere.downwelling_longwave[i, j, 1]
        terrarium.air_temperature[i, j, 1]          = convert_from_kelvin(DegreesCelsius(), atmosphere.temperature[i, j, 1])
        terrarium.specific_humidity[i, j, 1]        = atmosphere.specific_humidity[i, j, 1]
        terrarium.air_pressure[i, j, 1]             = atmosphere.pressure[i, j, 1]
        terrarium.windspeed[i, j, 1]                = sqrt(uᵃᵗ^2 + vᵃᵗ^2)
        terrarium.rainfall[i, j, 1]                 = atmosphere.rainfall[i, j, 1]
        terrarium.snowfall[i, j, 1]                 = atmosphere.snowfall[i, j, 1]
    end
end

function EarthSystemModels.default_formulation(::Val{:atmosphere_land}, atmosphere, land::TerrariumSimulation)
    turbulent_fluxes     = default_atmosphere_land_fluxes(eltype(land.model))
    radiative_properties = surface_radiative_properties(atmosphere, LandSurface())

    return AtmosphereSurfaceFluxes(LandSurface(), turbulent_fluxes, default_al_interface_state(), RelativeVelocity(), radiative_properties)
end

EarthSystemModels.default_formulation(::Val{:land_ocean}, land::TerrariumSimulation, ocean) = NoFluxes()
