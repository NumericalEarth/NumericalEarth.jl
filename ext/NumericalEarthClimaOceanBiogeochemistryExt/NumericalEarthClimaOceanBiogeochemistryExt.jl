module NumericalEarthClimaOceanBiogeochemistryExt

using KernelAbstractions: @kernel, @index
using Oceananigans.Architectures: architecture
using Oceananigans.Fields: set!
using Oceananigans.Grids: inactive_cell
using Oceananigans.Utils: launch!
using NumericalEarth: NumericalEarth

using ClimaOceanBiogeochemistry: CarbonAlkalinityNutrients

include("radiation.jl")
include("gas_exchange.jl")

end # module NumericalEarthClimaOceanBiogeochemistryExt
