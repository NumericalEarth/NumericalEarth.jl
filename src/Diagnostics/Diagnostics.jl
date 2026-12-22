module Diagnostics

export MixedLayerDepthField, MixedLayerDepthOperand
export meridional_heat_transport
export zonal_average, basin_mask
export net_ocean_heat_flux, sea_ice_ocean_heat_flux, atmosphere_ocean_heat_flux, frazil_heat_flux,
       net_ocean_freshwater_flux, sea_ice_ocean_freshwater_flux, atmosphere_ocean_freshwater_flux

using NumericalEarth: SIGNATURES
using KernelAbstractions: @index, @kernel

using Oceananigans: Oceananigans
using Oceananigans.AbstractOperations: Integral
using Oceananigans.Architectures: architecture, on_architecture
using Oceananigans.BoundaryConditions: DiscreteBoundaryFunction, FieldBoundaryConditions, fill_halo_regions!
using Oceananigans.Fields: Field, FieldStatus, ZeroField, interior, instantiated_location
using Oceananigans.Grids: new_data, inactive_cell, inactive_node, znode, λnode, φnode, rnodes, Face, Center,
                          Flat, Bounded, LatitudeLongitudeGrid, OrthogonalSphericalShellGrid
using Oceananigans.Operators: volume
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Models: buoyancy_operation
using Oceananigans.Utils: launch!

using ..EarthSystemModels: EarthSystemModel, NoSeaIceInterfaceModel,
                           NoOceanInterfaceModel, NoInterfaceModel
using ..Oceans: MultipleFluxes

include("mixed_layer_depth.jl")
include("meridional_heat_transport.jl")
include("interface_fluxes.jl")
include("zonal_average.jl")
include("basin_mask.jl")

end # module
