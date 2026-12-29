module NumericalEarthVerosExt

using CondaPkg: CondaPkg
using Downloads: Downloads
using Oceananigans: Oceananigans
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Fields: Field, interior, location
using Oceananigans.Architectures: CPU
using Oceananigans.Grids: Bounded, Periodic, Center, Face, LatitudeLongitudeGrid, halo_size
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid, GridFittedBottom
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.Utils: SIGNATURES
using ClimaSeaIce.SeaIceThermodynamics: LinearLiquidus
using NumericalEarth: NumericalEarth
using NumericalEarth.Oceans: Frazil
using PythonCall: Py, PyArray, pybuiltins, pyconvert, pyexec, pyimport, pyin

include("veros_ocean_simulation.jl")
include("veros_ocean_component.jl")

end # module NumericalEarthVerosExt
