module NumericalEarthBreezeExt

using Breeze: Breeze
using KernelAbstractions: @kernel, @index
using Oceananigans: Oceananigans
using Oceananigans.Architectures: architecture
using Oceananigans.Advection: cell_advection_timescale
using Oceananigans.BoundaryConditions: FluxBoundaryCondition, FieldBoundaryConditions
using Oceananigans.Simulations: Simulation
using Oceananigans.Utils: launch!
using NumericalEarth: NumericalEarth, SIGNATURES, TYPEDSIGNATURES
using NumericalEarth.EarthSystemModels: sea_ice_concentration
using NumericalEarth.EarthSystemModels.InterfaceComputations: ComponentExchanger, computed_fluxes

include("coupled_radiation.jl")
include("breeze_atmosphere_interface.jl")
include("breeze_atmosphere_simulation.jl")
include("breeze_prognostic_state.jl")
include("breeze_state_exchanger.jl")
include("breeze_nested_atmosphere.jl")
include("breeze_air_land_radiation.jl")
include("breeze_surface_radiation.jl")
include("breeze_surface_albedo.jl")

# Breeze's hydrostatic dynamical core is not in every supported version of Breeze
@static if isdefined(Breeze, :HydrostaticDynamics)
    include("breeze_hydrostatic_atmosphere.jl")
end

# The Yin-Yang adapters of moist `HydrostaticDynamics` on a `PressureLevelGrid`: the pressure-level
# adapter reuses the exchange of the moist hydrostatic adapter and the `CompressibleExchange` of the
# compressible one, so all three are included, in this order
@static if isdefined(Breeze, :HydrostaticDynamics) && isdefined(Breeze, :PressureLevelDiscretization) &&
           isdefined(Breeze.HydrostaticEquations, :MoistHydrostaticModel)
    include("breeze_yin_yang_moist_hydrostatic_atmosphere.jl")
    include("breeze_yin_yang_compressible_atmosphere.jl")
    include("breeze_yin_yang_pressure_level_atmosphere.jl")
end

end # module NumericalEarthBreezeExt
