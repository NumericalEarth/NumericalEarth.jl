module NumericalEarthBreezeExt

using Breeze: Breeze
using KernelAbstractions: @kernel, @index
using Oceananigans: Oceananigans
using Oceananigans.Architectures: architecture
using Oceananigans.Advection: cell_advection_timescale
using Oceananigans.Diagnostics: cell_diffusion_timescale
using Oceananigans.BoundaryConditions: FluxBoundaryCondition, FieldBoundaryConditions
using Oceananigans.Simulations: Simulation
using Oceananigans.Utils: launch!, SIGNATURES, TYPEDSIGNATURES
using NumericalEarth: NumericalEarth
using NumericalEarth.EarthSystemModels: sea_ice_concentration
using NumericalEarth.EarthSystemModels.InterfaceComputations: ComponentExchanger, computed_fluxes

Oceananigans.OutputReaders.extract_field_time_series(::Oceananigans.Solvers.DiscreteTransform) = ()

include("coupled_radiation.jl")
include("breeze_atmosphere_interface.jl")
include("breeze_atmosphere_simulation.jl")
include("breeze_prognostic_state.jl")
include("breeze_state_exchanger.jl")
include("breeze_nested_atmosphere.jl")
include("breeze_air_land_radiation.jl")
include("breeze_surface_albedo.jl")

end # module NumericalEarthBreezeExt
