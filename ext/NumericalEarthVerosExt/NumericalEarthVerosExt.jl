module NumericalEarthVerosExt

using CondaPkg: CondaPkg
using Downloads: Downloads
using Oceananigans: Oceananigans
using Oceananigans.Architectures: CPU
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Fields: Field, interior
using Oceananigans.Grids: Bounded, Flat, Periodic, Center, Face, LatitudeLongitudeGrid, halo_size
using Oceananigans.ImmersedBoundaries: GridFittedBottom, ImmersedBoundaryGrid
using Oceananigans.Utils: SIGNATURES
using NumericalEarth: NumericalEarth
using PythonCall: Py, PyArray, pyconvert, pyexec, pyimport

include("veros_ocean_simulation.jl")
include("veros_state_exchanger.jl")

end # module NumericalEarthVerosExt
