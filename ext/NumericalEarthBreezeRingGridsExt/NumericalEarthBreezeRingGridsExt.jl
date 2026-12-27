module NumericalEarthBreezeRingGridsExt

using Breeze: Breeze
using Breeze.AtmosphereModels: specific_humidity
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Architectures: architecture
using Oceananigans.Fields: Field, ZeroField, interior
using Oceananigans.Grids: OrthogonalSphericalShellGrid, Flat, Bounded, Center
using Oceananigans.Simulations: Simulation
using NumericalEarth.Atmospheres: AtmosphereThermodynamicsParameters
using NumericalEarth.EarthSystemModels: EarthSystemModels, component_model, DegreesKelvin, default_gravitational_acceleration
using NumericalEarth.Radiations: default_stefan_boltzmann_constant
using RingGrids: RingGrids

include("breeze_changes.jl")
include("spectral_breeze_surface_state.jl")

end # module NumericalEarthBreezeRingGridsExt
