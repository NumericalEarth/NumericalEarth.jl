#####
##### ESM component interface: a NestedModel couples like its child
#####
##### The parent enters only through the child's lateral BCs and relaxation, so every
##### surface-coupling call forwards (explicitly, not via getproperty) to the child.
#####

const NestedModelSimulation = Simulation{<:NestedModel}

EarthSystemModels.thermodynamics_parameters(nm::NestedModel) =
    EarthSystemModels.thermodynamics_parameters(component_model(nm.child))

EarthSystemModels.surface_layer_height(nm::NestedModel) =
    EarthSystemModels.surface_layer_height(component_model(nm.child))

# Forward the grid-aware form too: a child on a terrain-following grid resolves its
# reference height per column, which the generic scalar fallback cannot express.
EarthSystemModels.surface_layer_height(nm::NestedModel, exchange_grid) =
    EarthSystemModels.surface_layer_height(component_model(nm.child), exchange_grid)

EarthSystemModels.boundary_layer_height(nm::NestedModel) =
    EarthSystemModels.boundary_layer_height(component_model(nm.child))

EarthSystemModels.surface_state(nm::NestedModel) = EarthSystemModels.surface_state(component_model(nm.child))

EarthSystemModels.surface_radiative_properties(nm::NestedModel, surface) =
    EarthSystemModels.surface_radiative_properties(component_model(nm.child), surface)

InterfaceComputations.ComponentExchanger(nm::NestedModel, exchange_grid; kw...) =
    ComponentExchanger(component_model(nm.child), exchange_grid; kw...)

EarthSystemModels.interpolate_state!(exchanger, exchange_grid, nm::NestedModel, coupled_model) =
    EarthSystemModels.interpolate_state!(exchanger, exchange_grid, component_model(nm.child), coupled_model)

InterfaceComputations.net_fluxes(nm::NestedModel) = InterfaceComputations.net_fluxes(component_model(nm.child))

EarthSystemModels.boundaries(nm::NestedModel) = EarthSystemModels.boundaries(component_model(nm.child))

EarthSystemModels.apply_boundaries!(nm::NestedModel, boundaries) =
    EarthSystemModels.apply_boundaries!(component_model(nm.child), boundaries)

# Simulation-wrapped delegates: unwrap once to the NestedModel.

EarthSystemModels.thermodynamics_parameters(sim::NestedModelSimulation) =
    EarthSystemModels.thermodynamics_parameters(component_model(sim))

EarthSystemModels.surface_layer_height(sim::NestedModelSimulation) =
    EarthSystemModels.surface_layer_height(component_model(sim))

EarthSystemModels.surface_layer_height(sim::NestedModelSimulation, exchange_grid) =
    EarthSystemModels.surface_layer_height(component_model(sim), exchange_grid)

EarthSystemModels.boundary_layer_height(sim::NestedModelSimulation) =
    EarthSystemModels.boundary_layer_height(component_model(sim))

EarthSystemModels.surface_state(sim::NestedModelSimulation) = EarthSystemModels.surface_state(component_model(sim))

EarthSystemModels.surface_radiative_properties(sim::NestedModelSimulation, surface) =
    EarthSystemModels.surface_radiative_properties(component_model(sim), surface)

InterfaceComputations.ComponentExchanger(sim::NestedModelSimulation, exchange_grid; kw...) =
    ComponentExchanger(component_model(sim), exchange_grid; kw...)

EarthSystemModels.interpolate_state!(exchanger, exchange_grid, sim::NestedModelSimulation, coupled_model) =
    EarthSystemModels.interpolate_state!(exchanger, exchange_grid, component_model(sim), coupled_model)

InterfaceComputations.net_fluxes(sim::NestedModelSimulation) =
    InterfaceComputations.net_fluxes(component_model(sim))

EarthSystemModels.boundaries(sim::NestedModelSimulation) = EarthSystemModels.boundaries(component_model(sim))

EarthSystemModels.apply_boundaries!(sim::NestedModelSimulation, boundaries) =
    EarthSystemModels.apply_boundaries!(component_model(sim), boundaries)

# The advective CFL belongs to the innermost prognostic model (the child).
Oceananigans.Advection.cell_advection_timescale(esm::EarthSystemModels.EarthSystemModel{<:NestedModelSimulation}) =
    Oceananigans.Advection.cell_advection_timescale(component_model(esm.atmosphere))
