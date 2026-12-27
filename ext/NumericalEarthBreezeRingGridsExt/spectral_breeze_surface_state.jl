#####
##### The surface Breeze's spectral atmosphere presents, on the rings of its columns
#####

# A value of the columns at the lowest level, k = 1, on their rings
lowest_level(field::Field, rings) = RingGrids.Field(view(interior(field), :, 1, 1), rings)
lowest_level(operation, rings)    = RingGrids.Field(view(operation, :, 1, 1), rings)

# The height of the lowest level above the surface, from its geopotential at the level's center
@inline surface_layer_height(i, j, k, grid, Φ, Φˢ, g) = @inbounds (Φ[i, j, 1] - Φˢ[i, j, 1]) / g

# The lowest level of the atmosphere on the rings of its columns, with the downwelling radiation positive downward
function EarthSystemModels.surface_state(atmosphere::SpectralBreezeAtmosphere)
    model         = component_model(atmosphere)
    grid          = model.grid
    FT            = eltype(grid)
    rings         = ring_grid(grid)
    dynamics      = model.dynamics
    g             = model.thermodynamic_constants.gravitational_acceleration
    precipitation = Breeze.HydrostaticEquations.surface_precipitation_flux(dynamics)
    height        = KernelFunctionOperation{Center, Center, Nothing}(surface_layer_height, grid, dynamics.geopotential,
                                                                     dynamics.surface_geopotential, g)

    if model.radiation isa Breeze.RadiativeTransferModel
        radiation = (downwelling_shortwave = lowest_level(- model.radiation.downwelling_shortwave_flux, rings),
                     downwelling_longwave  = lowest_level(- model.radiation.downwelling_longwave_flux, rings))
    else
        radiation = (downwelling_shortwave = ZeroField(),
                     downwelling_longwave  = ZeroField())
    end

    state = (x_velocity                 = lowest_level(model.velocities.u, rings),
             y_velocity                 = lowest_level(model.velocities.v, rings),
             temperature                = lowest_level(model.temperature, rings),
             specific_humidity          = lowest_level(specific_humidity(model), rings),
             pressure                   = lowest_level(dynamics.pressure, rings),
             rainfall                   = lowest_level(precipitation.total - precipitation.frozen, rings),
             snowfall                   = lowest_level(precipitation.frozen, rings),
             surface_layer_height       = lowest_level(height, rings),
             boundary_layer_height      = 600,
             thermodynamics_parameters  = AtmosphereThermodynamicsParameters(FT),
             gravitational_acceleration = default_gravitational_acceleration,
             temperature_units          = DegreesKelvin(),
             stefan_boltzmann_constant  = convert(FT, default_stefan_boltzmann_constant))

    return merge(state, radiation)
end
