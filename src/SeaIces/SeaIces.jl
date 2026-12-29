module SeaIces

export sea_ice_simulation, FreezingLimitedOceanTemperature, LandfastBasalStress

using Oceananigans: Oceananigans
using Oceananigans.Architectures: architecture
using Oceananigans.Coriolis: HydrostaticSphericalCoriolis
using Oceananigans.BoundaryConditions: BoundaryCondition, FieldBoundaryConditions, ValueBoundaryCondition, Zipper,
                                      fill_halo_regions!
using Oceananigans.Fields: Field, ZeroField
using Oceananigans.Grids: inactive_node, Face, Center
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Models.HydrostaticFreeSurfaceModels: HydrostaticFreeSurfaceModel
using Oceananigans.Operators: ℑxᶠᵃᵃ, ℑyᵃᶠᵃ
using Oceananigans.OrthogonalSphericalShellGrids: OrthogonalSphericalShellGrids
using Oceananigans.Simulations: Simulation
using Oceananigans.TimeSteppers: Clock
using Oceananigans.Units: minutes
using Oceananigans.Utils: launch!, SIGNATURES
using KernelAbstractions: @kernel, @index

using ..EarthSystemModels: EarthSystemModels, default_stop_time, surface_state
using ..EarthSystemModels.InterfaceComputations: InterfaceComputations, ComponentExchanger, ThreeEquationHeatFlux

include("freezing_limited_ocean_temperature.jl")
include("sea_ice_simulation.jl")
include("assemble_net_sea_ice_fluxes.jl")

EarthSystemModels.default_sea_ice() = FreezingLimitedOceanTemperature()

# A sea ice simulation is not an ocean — used to catch swapped positional args
# in the convenience constructors (e.g. `OceanSeaIceModel`).
EarthSystemModels.is_ocean_component(::Simulation{<:SeaIceModel}) = false

# The first interface fluxes average the ice state to the velocity faces, so its halos are filled first
function Oceananigans.initialize!(::ComponentExchanger, grid, sea_ice::Simulation{<:SeaIceModel})
    model = sea_ice.model
    ice_state = (model.ice_concentration, model.ice_thickness, model.velocities.u, model.velocities.v)
    fill_halo_regions!(ice_state, model.clock, Oceananigans.fields(model))
    return nothing
end

# ComponentExchangers
InterfaceComputations.ComponentExchanger(sea_ice::FreezingLimitedOceanTemperature, grid) = nothing

# When using a ClimaSeaIce simulation, we assume that the exchange grid is the sea-ice grid
InterfaceComputations.ComponentExchanger(sea_ice::Simulation{<:SeaIceModel}, grid) =
    ComponentExchanger(surface_state(sea_ice), nothing)

end # module SeaIces
