module NumericalEarthBreezeExt

using Breeze: Breeze
using KernelAbstractions: @kernel, @index
using Oceananigans: Oceananigans
using Oceananigans.Architectures: architecture
using Oceananigans.BoundaryConditions: FluxBoundaryCondition, FieldBoundaryConditions
using Oceananigans.Simulations: Simulation
using Oceananigans.Utils: launch!, SIGNATURES, TYPEDSIGNATURES
using NumericalEarth: NumericalEarth

include("breeze_atmosphere_interface.jl")
include("breeze_atmosphere_simulation.jl")
include("breeze_column_atmosphere.jl")
include("breeze_prognostic_state.jl")
include("breeze_state_exchanger.jl")
include("breeze_nested_atmosphere.jl")
include("breeze_surface_albedo.jl")

end # module NumericalEarthBreezeExt
