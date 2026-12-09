#####
##### A prescribed atmosphere as a component: its time series read lazily at its clock's time, on its own grid
#####

using Oceananigans.OutputReaders: TimeSeriesInterpolation
using ..EarthSystemModels: DegreesKelvin, default_gravitational_acceleration

# Precipitation the atmosphere does not carry is not presented.
precipitation(::Nothing, atmosphere) = NamedTuple()
precipitation(flux::PrescribedPrecipitationFlux, atmos) =
    merge(isnothing(flux.rain) ? NamedTuple() : (; rainfall = TimeSeriesInterpolation(flux.rain, atmos.grid; atmos.clock)),
          isnothing(flux.snow) ? NamedTuple() : (; snowfall = TimeSeriesInterpolation(flux.snow, atmos.grid; atmos.clock)))

function EarthSystemModels.surface_state(atmos::PrescribedAtmosphere)
    state = (temperature                = TimeSeriesInterpolation(atmos.temperature,       atmos.grid; atmos.clock),
             specific_humidity          = TimeSeriesInterpolation(atmos.specific_humidity, atmos.grid; atmos.clock),
             pressure                   = TimeSeriesInterpolation(atmos.pressure,          atmos.grid; atmos.clock),
             x_velocity                 = TimeSeriesInterpolation(atmos.velocities.u,      atmos.grid; atmos.clock),
             y_velocity                 = TimeSeriesInterpolation(atmos.velocities.v,      atmos.grid; atmos.clock),
             surface_layer_height       = atmos.surface_layer_height,
             boundary_layer_height      = atmos.boundary_layer_height,
             thermodynamics_parameters  = atmos.thermodynamics_parameters,
             gravitational_acceleration = default_gravitational_acceleration,
             temperature_units          = DegreesKelvin())

    atmos_tracers = atmos.tracers
    tracer_names  = keys(atmos_tracers)

    tracers = NamedTuple{tracer_names}(
        ntuple(length(tracer_names)) do n
            TimeSeriesInterpolation(atmos_tracers[n], atmos.grid; atmos.clock)
        end
    )

    return merge(state,
                 tracers,
                 precipitation(atmos.precipitation_flux, atmos))
end
