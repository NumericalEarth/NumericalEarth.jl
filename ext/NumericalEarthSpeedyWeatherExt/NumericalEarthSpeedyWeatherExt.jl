module NumericalEarthSpeedyWeatherExt

using KernelAbstractions: @kernel, @index
using Oceananigans: Oceananigans
using Oceananigans.Architectures: architecture, device, on_architecture
using Oceananigans.Fields: Field, FractionalIndices, interpolate, location
using Oceananigans.Grids: Center
using Oceananigans.Utils: SIGNATURES
using NumericalEarth: NumericalEarth
using NumericalEarth.Atmospheres: AtmosphereThermodynamicsParameters
using NumericalEarth.DataWrangling: Metadatum, MetadataSet
using NumericalEarth.DataWrangling.ERA5: ERA5, standard_atmosphere_z_interfaces
using NumericalEarth.EarthSystemModels: EarthSystemModels, DegreesKelvin, WaterSurface, IceSurface, LandSurface
using NumericalEarth.Radiations: SurfaceRadiationProperties
using SpeedyWeather: SpeedyWeather, RingGrids
using Base: @propagate_inbounds

include("speedy_atmosphere_simulations.jl")
include("speedy_components.jl")

end # module NumericalEarthSpeedyWeatherExt
