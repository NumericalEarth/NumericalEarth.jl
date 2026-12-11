#####
##### A nested model couples as its child: the parent enters only through the child's lateral boundary conditions and
##### relaxation.
#####

const NestedModelSimulation = Simulation{<:NestedModel}
const NestedComponent = Union{NestedModel, NestedModelSimulation}

child(nm::NestedModel)                   = nm.child
child(simulation::NestedModelSimulation) = simulation.model.child

EarthSystemModels.surface_state(nm::NestedComponent)                 = surface_state(child(nm))
EarthSystemModels.boundaries(nm::NestedComponent)                    = boundaries(child(nm))
EarthSystemModels.apply_boundaries!(nm::NestedComponent, boundaries) = apply_boundaries!(child(nm), boundaries)

EarthSystemModels.surface_radiative_properties(nm::NestedComponent, surface) = surface_radiative_properties(child(nm), surface)
