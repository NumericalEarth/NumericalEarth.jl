module NumericalEarthVerosExt

using CondaPkg: CondaPkg
using Downloads: Downloads
using Oceananigans: Oceananigans
using Oceananigans.Architectures: CPU
using Oceananigans.Fields: Field
using Oceananigans.Grids: Bounded, Flat, Periodic, Center, Face, LatitudeLongitudeGrid
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.Utils: SIGNATURES
using NumericalEarth: NumericalEarth
using PythonCall: Py, PyArray, pyconvert, pyexec, pyimport

include("veros_ocean_simulation.jl")
include("veros_ocean_component.jl")

end # module NumericalEarthVerosExt
