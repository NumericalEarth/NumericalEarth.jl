#####
##### ESM component interface: a NestedModel couples like its child
#####
##### The parent enters only through the child's lateral BCs and relaxation, so every
##### surface-coupling call forwards (explicitly, not via getproperty) to the child.
#####

const NestedModelSimulation = Simulation{<:NestedModel}
const NestedComponent = Union{NestedModel, NestedModelSimulation}

child(nm::NestedModel) = nm.child
child(simulation::NestedModelSimulation) = simulation.model.child

EarthSystemModels.thermodynamics_parameters(nm::NestedComponent) = EarthSystemModels.thermodynamics_parameters(child(nm))
EarthSystemModels.surface_layer_height(nm::NestedComponent)      = EarthSystemModels.surface_layer_height(child(nm))
EarthSystemModels.boundary_layer_height(nm::NestedComponent)     = EarthSystemModels.boundary_layer_height(child(nm))

# Forward the grid-aware form too: a child on a terrain-following grid resolves its
# reference height per column, which the generic scalar fallback cannot express.
EarthSystemModels.surface_layer_height(nm::NestedComponent, exchange_grid) =
    EarthSystemModels.surface_layer_height(child(nm), exchange_grid)

InterfaceComputations.ComponentExchanger(nm::NestedComponent, exchange_grid; kw...) =
    ComponentExchanger(child(nm), exchange_grid; kw...)

EarthSystemModels.interpolate_state!(exchanger, exchange_grid, nm::NestedComponent, coupled_model) =
    EarthSystemModels.interpolate_state!(exchanger, exchange_grid, child(nm), coupled_model)

InterfaceComputations.net_fluxes(nm::NestedComponent) = InterfaceComputations.net_fluxes(child(nm))

EarthSystemModels.update_net_fluxes!(coupled_model, nm::NestedComponent) =
    EarthSystemModels.update_net_fluxes!(coupled_model, child(nm))

EarthSystemModels.prognostic_model(nm::NestedModel) = EarthSystemModels.prognostic_model(nm.child)

# The ocean interface: a nested ocean couples like its child.
for f in (:is_sea_ice_component, :reference_density, :heat_capacity,
          :ocean_temperature, :ocean_salinity,
          :ocean_surface_temperature, :ocean_surface_salinity, :ocean_surface_velocities)
    @eval EarthSystemModels.$f(nm::NestedComponent) = EarthSystemModels.$f(child(nm))
end

EarthSystemModels.surface_layer_velocities(nm::NestedComponent, reference_depth) =
    EarthSystemModels.surface_layer_velocities(child(nm), reference_depth)

Oceananigans.Grids.grid(nm::NestedComponent) = component_model(child(nm)).grid

# The advective CFL belongs to the innermost prognostic model (the child).
Oceananigans.Advection.cell_advection_timescale(esm::EarthSystemModels.EarthSystemModel{<:Any, <:NestedModelSimulation}) =
    Oceananigans.Advection.cell_advection_timescale(component_model(esm.atmosphere))

# A nested ocean: the child ocean's advective timescale, or the sea ice's where that is shorter.
const NestedOceanEarthSystemModel = EarthSystemModels.EarthSystemModel{<:Any, <:Any, <:Any, <:Any, <:NestedModelSimulation}

sea_ice_advection_timescale(sea_ice::Simulation) = Oceananigans.Advection.cell_advection_timescale(sea_ice.model)
sea_ice_advection_timescale(sea_ice) = Inf

Oceananigans.Advection.cell_advection_timescale(esm::NestedOceanEarthSystemModel) =
    min(Oceananigans.Advection.cell_advection_timescale(component_model(esm.ocean)),
        sea_ice_advection_timescale(esm.sea_ice))
