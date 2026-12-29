module Diagnostics

export MixedLayerDepthField, MixedLayerDepthOperand
export meridional_heat_transport
export surface_layer_diagnostics
export net_ocean_heat_flux, sea_ice_ocean_heat_flux, atmosphere_ocean_heat_flux, frazil_heat_flux,
       net_ocean_freshwater_flux, sea_ice_ocean_freshwater_flux, atmosphere_ocean_freshwater_flux

using KernelAbstractions: @index, @kernel
using SeawaterPolynomials: BoussinesqEquationOfState, ρ′

using Oceananigans: Oceananigans
using Oceananigans.AbstractOperations: Integral, KernelFunctionOperation
using Oceananigans.Architectures: architecture
using Oceananigans.BoundaryConditions: DiscreteBoundaryFunction, FieldBoundaryConditions, fill_halo_regions!
using Oceananigans.BuoyancyFormulations: BuoyancyForce, SeawaterBuoyancy, get_temperature_and_salinity, θ_and_sᴬ
using Oceananigans.Fields: Field, FieldStatus, ZeroField
using Oceananigans.Grids: new_data, inactive_cell, znode, Face, Center, OrthogonalSphericalShellGrid
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Models: buoyancy_operation
using Oceananigans.Units: Time
using Oceananigans.Utils: getvalue, launch!, SIGNATURES

using ..EarthSystemModels: EarthSystemModel, interfaces
using ..EarthSystemModels.InterfaceComputations: TiledLandInterface, local_interface_formulation, surface_layer_profile,
                                                 tile_profile_states, validate_surface_layer_profile, convert_height,
                                                 vegetated_state_names, bare_state_names
using ..Oceans: MultipleFluxes, frazil, reference_density, heat_capacity

include("mixed_layer_depth.jl")
include("meridional_heat_transport.jl")
include("interface_fluxes.jl")
include("surface_layer_diagnostics.jl")

end # module
