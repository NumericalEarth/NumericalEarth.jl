module Radiations

export SurfaceRadiationProperties,
       LatitudeDependentAlbedo,
       TabulatedAlbedo,
       SeaIceAlbedo,
       default_stefan_boltzmann_constant,
       default_water_emissivity

# CODATA 2018 value of the Stefan–Boltzmann constant, in W m⁻² K⁻⁴.
const default_stefan_boltzmann_constant = 5.670374419e-8

# Broadband longwave emissivity of a water surface
const default_water_emissivity = 0.97

using Adapt: Adapt
using Oceananigans: Oceananigans
using Oceananigans.Architectures: CPU
using Oceananigans.Grids: on_architecture
using Oceananigans.Units: Time
using Oceananigans.Utils: prettysummary, interpolator, SIGNATURES

using ..DataWrangling: DataWrangling, stateindex
using ..EarthSystemModels: DegreesCelsius, convert_from_kelvin
using ..EarthSystemModels.InterfaceComputations: InterfaceComputations, state2dindex

include("surface_radiation_properties.jl")
include("latitude_dependent_albedo.jl")
include("tabulated_albedo.jl")
include("sea_ice_albedo.jl")

end # module Radiations
