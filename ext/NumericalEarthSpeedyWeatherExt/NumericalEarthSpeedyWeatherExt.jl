module NumericalEarthSpeedyWeatherExt

using Oceananigans: Oceananigans
using Oceananigans.Utils: SIGNATURES
using NumericalEarth: NumericalEarth
using NumericalEarth.Atmospheres: AtmosphereThermodynamicsParameters
using NumericalEarth.EarthSystemModels: EarthSystemModels, DegreesKelvin, WaterSurface, IceSurface, LandSurface
using NumericalEarth.Radiations: SpeedyRadiation, SurfaceRadiationProperties
using SpeedyWeather: SpeedyWeather, RingGrids
using Base: @propagate_inbounds

include("oceananigans_changes.jl")
include("speedy_atmosphere_simulations.jl")
include("speedy_components.jl")

end # module NumericalEarthSpeedyWeatherExt
