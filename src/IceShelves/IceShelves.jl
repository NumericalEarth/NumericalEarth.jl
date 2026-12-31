module IceShelves

export IceShelfOceanInterface,
       StratFeedback,
       RotatingBoundaryLayerTransfer,
       ConvectiveMeltLimit,
       IceHeatConduction,
       TEOS10Liquidus,
       VelocityBasedFrictionVelocity,
       compute_ice_shelf_fluxes!,
       ice_shelf_boundary_conditions,
       ice_shelf_tracer_forcing

using Oceananigans: Oceananigans
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Architectures: architecture
using Oceananigans.BoundaryConditions: FieldBoundaryConditions
using Oceananigans.BuoyancyFormulations: BuoyancyForce, SeawaterBuoyancy
using Oceananigans.Coriolis: fᶜᶜᵃ
using Oceananigans.Fields: Field, set!
using Oceananigans.Grids: Center, Face, rnode
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryCondition, ImmersedTopIBG, immersed_cell, top_cell
using Oceananigans.Operators: ℑxᶜᵃᵃ, ℑyᵃᶜᵃ, Δzᶜᶜᶜ
using Oceananigans.Simulations: Simulation
using Oceananigans.Utils: launch!
using KernelAbstractions: @kernel, @index
using SeawaterPolynomials.TEOS10: TEOS10EquationOfState, θᶠʳ, ∂Sᴬ_θᶠʳ
using ClimaSeaIce.SeaIceThermodynamics: SeaIceThermodynamics, LinearLiquidus, melting_temperature

using ..EarthSystemModels: reference_density, heat_capacity
using ..EarthSystemModels.InterfaceComputations: InterfaceComputations, ThreeEquationHeatFlux, compute_interface_heat_flux,
                                                   ice_ocean_interface_fluxes, immersed_top_height, interface_conditions, at_depth
using ..Oceans: bottom_drag_bc,
                u_immersed_drag_coefficient, v_immersed_drag_coefficient,
                u_immersed_bottom_drag, v_immersed_bottom_drag,
                surface_layer_average

include("teos10_liquidus.jl")
include("ice_shelf_ocean_interface.jl")
include("ice_shelf_melt_physics.jl")
include("ice_shelf_fluxes.jl")
include("ice_shelf_boundary_conditions.jl")
include("ice_shelf_tracer_forcing.jl")

end # module IceShelves
