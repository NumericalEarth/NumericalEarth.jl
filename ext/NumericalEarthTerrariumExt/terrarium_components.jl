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

# A surface field of Terrarium, or a lazy operation on its fields, on the grid the land couples on: itself, or its view
# on the rings of a `ColumnRingGrid`.
surface_layer(field, grid) = field
surface_layer(field::Field, grid::Terrarium.ColumnRingGrid) = RingGrids.Field(view(interior(field), :, 1, 1), grid.rings)
surface_layer(operation, grid::Terrarium.ColumnRingGrid)    = RingGrids.Field(view(operation, :, 1, only(axes(operation, 3))), grid.rings)

# Terrarium's grid-cell evaporation and transpiration, with its sublimation at the top face of the ground where it has
# snow (m s⁻¹ of liquid water).
vapor_flux(state, model, ::Nothing) = Terrarium.diagnose_evaporation_flux(state, model)
vapor_flux(state, model, snow)      = Terrarium.diagnose_evaporation_flux(state, model) +
                                      horizontal_view(state.sublimation, size(state.sublimation.grid, 3) + 1)

# The surface Terrarium closes its energy balance on: its radiative skin temperature (°C), albedo and emissivity, the
# turbulent fluxes and the vapor of its last step, and the saturation of its top soil layer; the land covers its whole
# grid.
function EarthSystemModels.surface_state(land::TerrariumSimulation)
    state = land.model.state
    model = land.model.model
    grid  = land.model.grid
    ρʷ    = model.constants.material.density_water
    return (temperature       = surface_layer(state.skin_temperature, grid),
            temperature_units = DegreesCelsius(),
            saturation        = top_layer(state.saturation_water_ice, grid),
            sensible_heat     = surface_layer(state.sensible_heat_flux, grid),
            latent_heat       = surface_layer(state.latent_heat_flux, grid),
            water_vapor       = surface_layer(ρʷ * vapor_flux(state, model, model.snow), grid),
            albedo            = surface_layer(state.albedo, grid),
            emissivity        = surface_layer(state.emissivity, grid),
            area_fraction     = ConstantField(one(eltype(land.model))))
end

# The water Terrarium sheds over its step (kg m⁻² s⁻¹): its surface runoff, all of it, its soil bottom being impermeable.
function NumericalEarth.Lands.runoff(land::TerrariumSimulation)
    ρʷ = land.model.model.constants.material.density_water
    return surface_layer(ρʷ * land.model.state.surface_runoff, land.model.grid)
end

EarthSystemModels.boundaries(::TerrariumSimulation) =
    (atmosphere_land = (:friction_velocity,
                        :temperature_transfer_coefficient),
     atmosphere      = (:temperature,
                        :specific_humidity,
                        :pressure,
                        :surface_layer_height,
                        :x_velocity,
                        :y_velocity,
                        :rainfall,
                        :snowfall,
                        :downwelling_shortwave,
                        :downwelling_longwave))

"""
$(SIGNATURES)

Write what the land receives into the inputs of Terrarium's atmosphere: the near-surface air, its potential temperature
`θₐ = Tₐ + g z / cₚ` at the height `z` of the atmosphere's lowest level, wind speed, precipitation (kg m⁻² s⁻¹ from the
atmosphere, m s⁻¹ of water in Terrarium) and downwelling radiation, and the aerodynamic resistance `1 / (u★ Ξθ)` of the
coupler's friction velocity and transfer coefficient. At the land's first iteration, Terrarium then diagnoses its surface
fluxes from these, which the first coupling presents.
"""
function EarthSystemModels.apply_boundaries!(land::TerrariumSimulation, boundaries)
    state     = land.model.state
    model     = land.model.model
    grid      = state.temperature.grid
    constants = (ρʷ = model.constants.material.density_water,
                 g  = model.constants.universal.gravitational_acceleration,
                 cᵖ = model.constants.thermodynamics.specific_heat_capacity_dry_air)
    terrarium = (air_temperature        = state.air_temperature,
                 specific_humidity      = state.specific_humidity,
                 air_pressure           = state.air_pressure,
                 windspeed              = state.windspeed,
                 rainfall               = state.rainfall,
                 snowfall               = state.snowfall,
                 surface_shortwave_down = state.surface_shortwave_down,
                 surface_longwave_down  = state.surface_longwave_down,
                 aerodynamic_resistance = state.aerodynamic_resistance)

    launch!(architecture(grid), grid, :xy, _apply_terrarium_boundaries!, terrarium, boundaries.atmosphere_land,
            boundaries.atmosphere, constants)

    if land.model.clock.iteration == 0
        Oceananigans.TimeSteppers.update_state!(land.model; compute_tendencies = false)
    end

    return nothing
end

@kernel function _apply_terrarium_boundaries!(terrarium, atmosphere_land, atmosphere, constants)
    i, j = @index(Global, NTuple)

    @inbounds begin
        uᵃᵗ = atmosphere.x_velocity[i, j, 1]
        vᵃᵗ = atmosphere.y_velocity[i, j, 1]
        Vᵃᵗ = sqrt(uᵃᵗ^2 + vᵃᵗ^2)
        zᵃᵗ = stateindex(atmosphere.surface_layer_height, i, j, 1)
        θᵃᵗ = atmosphere.temperature[i, j, 1] + constants.g * zᵃᵗ / constants.cᵖ
        u★  = atmosphere_land.friction_velocity[i, j, 1]
        Ξθ  = atmosphere_land.temperature_transfer_coefficient[i, j, 1]

        terrarium.air_temperature[i, j, 1]        = convert_from_kelvin(DegreesCelsius(), θᵃᵗ)
        terrarium.specific_humidity[i, j, 1]      = atmosphere.specific_humidity[i, j, 1]
        terrarium.air_pressure[i, j, 1]           = atmosphere.pressure[i, j, 1]
        terrarium.windspeed[i, j, 1]              = Vᵃᵗ
        terrarium.rainfall[i, j, 1]               = atmosphere.rainfall[i, j, 1] / constants.ρʷ
        terrarium.snowfall[i, j, 1]               = atmosphere.snowfall[i, j, 1] / constants.ρʷ
        terrarium.surface_shortwave_down[i, j, 1] = atmosphere.downwelling_shortwave[i, j, 1]
        terrarium.surface_longwave_down[i, j, 1]  = atmosphere.downwelling_longwave[i, j, 1]
        terrarium.aerodynamic_resistance[i, j, 1] = 1 / (u★ * Ξθ)
    end
end

function EarthSystemModels.default_formulation(::Val{:atmosphere_land}, atmosphere, land::TerrariumSimulation)
    turbulent_fluxes     = default_atmosphere_land_fluxes(eltype(land.model))
    radiative_properties = surface_radiative_properties(atmosphere, LandSurface())

    return AtmosphereSurfaceFluxes(LandSurface(), turbulent_fluxes, LandSurfaceEnergyBalance(), RelativeVelocity(),
                                   radiative_properties)
end
