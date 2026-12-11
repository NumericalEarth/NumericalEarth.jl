module SeaIces

export sea_ice_simulation, LandfastBasalStress

using Oceananigans: Oceananigans
using Oceananigans.Architectures: architecture
using Oceananigans.Coriolis: HydrostaticSphericalCoriolis
using Oceananigans.BoundaryConditions: BoundaryCondition, FieldBoundaryConditions, ValueBoundaryCondition, Zipper
using Oceananigans.Fields: Field, ZeroField, set!
using Oceananigans.Grids: Grids, inactive_node, Face, Center
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Operators: ℑxᶜᵃᵃ, ℑxᶠᵃᵃ, ℑyᵃᶜᵃ, ℑyᵃᶠᵃ
using Oceananigans.OrthogonalSphericalShellGrids: OrthogonalSphericalShellGrids
using Oceananigans.Simulations: Simulation
using Oceananigans.TimeSteppers: Clock
using Oceananigans.Units: minutes
using Oceananigans.Utils: launch!, SIGNATURES
using KernelAbstractions: @kernel, @index

using ..EarthSystemModels: EarthSystemModels, default_stop_time

include("sea_ice_simulation.jl")
include("sea_ice_component.jl")

end # module SeaIces
