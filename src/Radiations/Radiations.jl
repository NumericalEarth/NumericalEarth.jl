module Radiations

export PrescribedRadiation,
       SurfaceRadiationProperties,
       InterfaceRadiationFlux,
       LatitudeDependentAlbedo,
       TabulatedAlbedo,
       SeaIceAlbedo,
       default_stefan_boltzmann_constant,
       default_water_emissivity,
       ERA5PrescribedRadiation,
       JRA55PrescribedRadiation,
       ECCOPrescribedRadiation

# CODATA 2018 value of the Stefan–Boltzmann constant, in W m⁻² K⁻⁴.
const default_stefan_boltzmann_constant = 5.670374419e-8

# Broadband longwave emissivity of a water surface
const default_water_emissivity = 0.97

using Adapt: Adapt
using KernelAbstractions: @kernel, @index
using Oceananigans: Oceananigans, prognostic_state, restore_prognostic_state!
using Oceananigans.Architectures: architecture, CPU
using Oceananigans.Fields: Center, Field, ZeroField, FractionalIndices
using Oceananigans.Grids: grid_name, ηnode, _node, topology, Flat, on_architecture
using Oceananigans.OutputReaders: FieldTimeSeries, cpu_interpolating_time_indices,
                                  update_field_time_series!, extract_field_time_series
using Oceananigans.Simulations: Simulation
using Oceananigans.TimeSteppers: Clock, tick!, update_state!
using Oceananigans.Units: Time
using Oceananigans.Utils: launch!, prettysummary, interpolator, SIGNATURES, TYPEDSIGNATURES,
                          @apply_regionally

@static if isdefined(Oceananigans.Utils, Symbol("@regional"))
    using Oceananigans.Utils: @regional
else
    using NumericalEarth: @regional
end

using ..DataWrangling: DataWrangling, stateindex
using ..EarthSystemModels: EarthSystemModels, AbstractPrescribedComponent, sea_ice_concentration, set_prescribed_field!,
                           default_prescribed_clock, prognostic_model
using ..EarthSystemModels.InterfaceComputations: interface_kernel_parameters,
                                                 _compute_fractional_indices!,
                                                 ComponentExchanger,
                                                 kernel_radiation_properties,
                                                 air_sea_interface_radiation_state,
                                                 air_sea_ice_interface_radiation_state,
                                                 air_land_interface_radiation_state,
                                                 land_surface_energy_flux,
                                                 land_surface_shortwave_up,
                                                 land_surface_longwave_up,
                                                 AirLandRadiationState

include("surface_radiation_properties.jl")
include("interface_radiation_flux.jl")
include("radiation_kernels.jl")
include("latitude_dependent_albedo.jl")
include("tabulated_albedo.jl")
include("sea_ice_albedo.jl")
include("prescribed_radiation.jl")
include("dataset_radiations.jl")
include("prescribed_radiation_regridder.jl")
include("interpolate_radiation_state.jl")
include("air_sea_interface_radiation_state.jl")
include("apply_air_sea_radiative_fluxes.jl")
include("apply_air_sea_ice_radiative_fluxes.jl")
include("apply_air_land_radiative_fluxes.jl")

end # module Radiations
