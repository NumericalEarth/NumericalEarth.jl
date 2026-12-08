module Diagnostics

export MixedLayerDepthField, MixedLayerDepthOperand
export meridional_heat_transport
export LatitudeSections, OverturningTransport, DepthCoordinate, PotentialDensityCoordinate, ZonalAverage
export net_ocean_heat_flux, sea_ice_ocean_heat_flux, atmosphere_ocean_heat_flux, frazil_heat_flux,
       net_ocean_freshwater_flux, sea_ice_ocean_freshwater_flux, atmosphere_ocean_freshwater_flux

using KernelAbstractions: @atomic, @index, @kernel
using SeawaterPolynomials: BoussinesqEquationOfState, ρ, ρ′

using Oceananigans: Oceananigans
using Oceananigans.AbstractOperations: Integral, KernelFunctionOperation
using Oceananigans.Architectures: CPU, architecture, on_architecture
using Oceananigans.BoundaryConditions: DiscreteBoundaryFunction, FieldBoundaryConditions, fill_halo_regions!
using Oceananigans.BuoyancyFormulations: BuoyancyForce, SeawaterBuoyancy, get_temperature_and_salinity, θ_and_sᴬ
using Oceananigans.Fields: Field, FieldStatus, ZeroField, interior, location
using Oceananigans.Grids: new_data, inactive_cell, inactive_node, peripheral_node, znode, φnode, topology,
                          Face, Center, Bounded, Periodic, OrthogonalSphericalShellGrid
using Oceananigans.Operators: Axᶠᶜᶜ, Ayᶜᶠᶜ, Vᶜᶜᶜ
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Models: buoyancy_operation
using Oceananigans.Utils: launch!, SIGNATURES, TYPEDSIGNATURES

using ..EarthSystemModels: EarthSystemModel, NoSeaIceInterfaceModel,
                           NoOceanInterfaceModel, NoInterfaceModel
using ..Oceans: MultipleFluxes
using ..Bathymetry: Basin

include("mixed_layer_depth.jl")
include("meridional_heat_transport.jl")
include("latitude_sections.jl")
include("interface_fluxes.jl")

end # module
