module Radiations

export PrescribedRadiation,
       SurfaceRadiationProperties,
       LatitudeDependentAlbedo,
       TabulatedAlbedo,
       SeaIceAlbedo,
       default_stefan_boltzmann_constant,
       default_water_emissivity,
       ERA5PrescribedRadiation,
       JRA55PrescribedRadiation,
       ECCOPrescribedRadiation,
       SpeedyRadiation

# CODATA 2018 value of the Stefan–Boltzmann constant, in W m⁻² K⁻⁴.
const default_stefan_boltzmann_constant = 5.670374419e-8

# Broadband longwave emissivity of a water surface
const default_water_emissivity = 0.97

using Adapt: Adapt
using KernelAbstractions: @kernel, @index
using Oceananigans: Oceananigans, prognostic_state, restore_prognostic_state!
using Oceananigans.Architectures: architecture, CPU
using Oceananigans.Fields: Center, Field
using Oceananigans.Grids: grid_name, ηnode, _node, topology, Flat, on_architecture
using Oceananigans.OutputReaders: FieldTimeSeries, TimeSeriesInterpolation, update_field_time_series!, extract_field_time_series
using Oceananigans.Simulations: Simulation
using Oceananigans.TimeSteppers: Clock, tick!, update_state!
using Oceananigans.Units: Time
using Oceananigans.Utils: launch!, prettysummary, interpolator, SIGNATURES, TYPEDSIGNATURES

using ..DataWrangling: DataWrangling, stateindex
using ..EarthSystemModels: EarthSystemModels, AbstractPrescribedComponent, set_prescribed_field!, DegreesCelsius,
                           convert_from_kelvin, WaterSurface, IceSurface, LandSurface
using ..EarthSystemModels.InterfaceComputations: InterfaceComputations, state2dindex

include("surface_radiation_properties.jl")
include("latitude_dependent_albedo.jl")
include("tabulated_albedo.jl")
include("sea_ice_albedo.jl")
include("speedy_radiation.jl")
include("prescribed_radiation.jl")
include("dataset_radiations.jl")
include("prescribed_radiation_component.jl")

end # module Radiations
