#####
##### A prescribed atmosphere as a component: its time series read lazily at its clock's time, on its own grid
#####

using Oceananigans.Fields: ZeroField
using Oceananigans.OutputReaders: TimeSeriesInterpolation
using ..EarthSystemModels: DegreesKelvin, default_gravitational_acceleration, WaterSurface, IceSurface
using ..Radiations: SurfaceRadiationProperties, default_water_emissivity, default_stefan_boltzmann_constant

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
             stefan_boltzmann_constant  = convert(eltype(atmos.grid), default_stefan_boltzmann_constant),
             temperature_units          = DegreesKelvin())

    # Downwelling radiation is presented positive downward.
    if isnothing(atmos.downwelling_shortwave)
        radiation = (downwelling_shortwave = ZeroField(),
                     downwelling_longwave  = ZeroField())
    else
        radiation = (downwelling_shortwave = TimeSeriesInterpolation(atmos.downwelling_shortwave, atmos.grid; atmos.clock),
                     downwelling_longwave  = TimeSeriesInterpolation(atmos.downwelling_longwave,  atmos.grid; atmos.clock))
    end

    atmos_tracers = atmos.tracers
    tracer_names  = keys(atmos_tracers)

    tracers = NamedTuple{tracer_names}(
        ntuple(length(tracer_names)) do n
            TimeSeriesInterpolation(atmos_tracers[n], atmos.grid; atmos.clock)
        end
    )

    return merge(state,
                 radiation,
                 tracers,
                 precipitation(atmos.precipitation_flux, atmos))
end

function EarthSystemModels.surface_radiative_properties(atmos::PrescribedAtmosphere, ::WaterSurface)
    if isnothing(atmos.downwelling_shortwave)
        return nothing
    else
        return SurfaceRadiationProperties(0.05, default_water_emissivity)
    end
end

function EarthSystemModels.surface_radiative_properties(atmos::PrescribedAtmosphere, ::IceSurface)
    if isnothing(atmos.downwelling_shortwave)
        return nothing
    else
        return SurfaceRadiationProperties(0.7, 1.0)
    end
end
