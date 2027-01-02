#####
##### ESM component interface: a NestedModel couples like its child
#####
##### The parent enters only through the child's lateral BCs and relaxation, so every
##### surface-coupling call forwards (explicitly, not via getproperty) to the child.
#####

const NestedModelSimulation = Simulation{<:NestedModel}
const NestedComponent = Union{NestedModel, NestedModelSimulation}

EarthSystemModels.thermodynamics_parameters(nm::NestedComponent) = EarthSystemModels.thermodynamics_parameters(component_model(nm).child)
EarthSystemModels.surface_layer_height(nm::NestedComponent)      = EarthSystemModels.surface_layer_height(component_model(nm).child)
EarthSystemModels.boundary_layer_height(nm::NestedComponent)     = EarthSystemModels.boundary_layer_height(component_model(nm).child)

# Forward the grid-aware form too: a child on a terrain-following grid resolves its
# reference height per column, which the generic scalar fallback cannot express.
EarthSystemModels.surface_layer_height(nm::NestedComponent, exchange_grid) =
    EarthSystemModels.surface_layer_height(component_model(nm).child, exchange_grid)

InterfaceComputations.ComponentExchanger(nm::NestedComponent, exchange_grid; kw...) =
    ComponentExchanger(component_model(nm).child, exchange_grid; kw...)

EarthSystemModels.interpolate_state!(exchanger, exchange_grid, nm::NestedComponent, coupled_model) =
    EarthSystemModels.interpolate_state!(exchanger, exchange_grid, component_model(nm).child, coupled_model)

InterfaceComputations.net_fluxes(nm::NestedComponent) = InterfaceComputations.net_fluxes(component_model(nm).child)

EarthSystemModels.update_net_fluxes!(coupled_model, nm::NestedComponent) =
    EarthSystemModels.update_net_fluxes!(coupled_model, component_model(nm).child)

EarthSystemModels.prognostic_model(nm::NestedModel) = EarthSystemModels.prognostic_model(nm.child)

# The ocean interface: a nested ocean couples like its child.
EarthSystemModels.is_sea_ice_component(nm::NestedComponent)      = EarthSystemModels.is_sea_ice_component(component_model(nm).child)
EarthSystemModels.reference_density(nm::NestedComponent)         = EarthSystemModels.reference_density(component_model(nm).child)
EarthSystemModels.heat_capacity(nm::NestedComponent)             = EarthSystemModels.heat_capacity(component_model(nm).child)
EarthSystemModels.ocean_temperature(nm::NestedComponent)         = EarthSystemModels.ocean_temperature(component_model(nm).child)
EarthSystemModels.ocean_salinity(nm::NestedComponent)            = EarthSystemModels.ocean_salinity(component_model(nm).child)
EarthSystemModels.ocean_surface_temperature(nm::NestedComponent) = EarthSystemModels.ocean_surface_temperature(component_model(nm).child)
EarthSystemModels.ocean_surface_salinity(nm::NestedComponent)    = EarthSystemModels.ocean_surface_salinity(component_model(nm).child)
EarthSystemModels.ocean_surface_velocities(nm::NestedComponent)  = EarthSystemModels.ocean_surface_velocities(component_model(nm).child)

EarthSystemModels.surface_layer_velocities(nm::NestedComponent, reference_depth) =
    EarthSystemModels.surface_layer_velocities(component_model(nm).child, reference_depth)

Oceananigans.Grids.grid(nm::NestedComponent) = EarthSystemModels.prognostic_model(nm).grid

# The advective CFL belongs to the innermost prognostic model (the child).
Oceananigans.Advection.cell_advection_timescale(esm::EarthSystemModels.EarthSystemModel{<:Any, <:Union{NestedModel, NestedModelSimulation}}) =
    Oceananigans.Advection.cell_advection_timescale(component_model(esm.atmosphere))

# A nested ocean: the child ocean's advective timescale, or the sea ice's where that is shorter.
const NestedOceanEarthSystemModel = EarthSystemModels.EarthSystemModel{<:Any, <:Any, <:Any, <:Any, <:NestedModelSimulation}

sea_ice_advection_timescale(sea_ice::Simulation) = Oceananigans.Advection.cell_advection_timescale(sea_ice.model)
sea_ice_advection_timescale(sea_ice) = Inf

Oceananigans.Advection.cell_advection_timescale(esm::NestedOceanEarthSystemModel) =
    min(Oceananigans.Advection.cell_advection_timescale(component_model(esm.ocean)),
        sea_ice_advection_timescale(esm.sea_ice))
