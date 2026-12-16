module NumericalEarthTerrariumExt

using Oceananigans.Utils: SIGNATURES
using KernelAbstractions: @kernel, @index
using Oceananigans: Oceananigans, Simulation, architecture, prognostic_state, restore_prognostic_state!
using Oceananigans.Fields: Field, ConstantField, interior
using Oceananigans.Grids: AbstractGrid
using Oceananigans.Utils: launch!
using Oceananigans.Simulations: conjure_time_step_wizard!

using Terrarium: Terrarium
using Terrarium.RingGrids: RingGrids
using NumericalEarth: NumericalEarth, horizontal_view
using NumericalEarth.Lands: land_model
using NumericalEarth.EarthSystemModels: EarthSystemModels, DegreesCelsius, convert_from_kelvin, AtmosphereSurfaceFluxes,
                                        LandSurface, NoFluxes, surface_radiative_properties
using NumericalEarth.EarthSystemModels.InterfaceComputations: RelativeVelocity, default_atmosphere_land_fluxes,
                                                              default_al_interface_state

const TerrariumSimulation = Simulation{<:Terrarium.ModelIntegrator}

include("terrarium_land_simulations.jl")
include("terrarium_components.jl")
include("terrarium_input_sources.jl")

end # module NumericalEarthTerrariumExt
