Base.summary(::TerrariumSimulation) = "Terrarium.ModelIntegrator"

"""
    land_model(grid::AbstractGrid; kwargs...)

Return a `Terrarium.LandModel` on the given land `grid` with components listed in `kwargs`. Terrarium closes its own
surface energy balance; its atmosphere takes the coupler's aerodynamic resistance (`PrescribedAerodynamicResistance`).
"""
function NumericalEarth.Lands.land_model(grid::AbstractGrid;
                                         atmosphere = Terrarium.PrescribedAtmosphere(eltype(grid); aerodynamics = Terrarium.PrescribedAerodynamicResistance(eltype(grid))),
                                         kwargs...)
    # `Terrarium.LandModel` accepts either a plain Oceananigans grid (from which it builds its
    # multi-domain `LandGrid` via `create_land_grid`) or an `AbstractLandGrid` directly, so this
    # dispatches on the Oceananigans supertype rather than on `Terrarium.AbstractLandGrid`.
    return Terrarium.LandModel(grid; atmosphere, kwargs...)
end

"""
$(SIGNATURES)

Build a Terrarium `LandModel` on `grid` that closes its own surface energy balance, initialize it, and wrap it in an
Oceananigans `Simulation` ready to pass as the `land` component of an `EarthSystemModel`. Extra `kwargs` are forwarded to `Terrarium.LandModel` (e.g. `soil`,
`vegetation`, `snow`); `initializers` and `inputs` are forwarded to `Terrarium.initialize`.
"""
function NumericalEarth.Lands.land_simulation(
        grid::AbstractGrid;
        Δt = 300,
        initializers = (;),
        inputs = Terrarium.InputSources(eltype(grid)),
        kwargs...
    )
    model = land_model(grid; kwargs...)
    integrator = Terrarium.initialize(model; initializers, inputs)
    simulation = Simulation(integrator; Δt, verbose = false)
    # Adaptive diffusive time step for the soil column (inert while the coupler forces `Δt`,
    # active only when the land `Simulation` is stepped on its own).
    conjure_time_step_wizard!(simulation; show_progress = false)
    return simulation
end

# Terrarium steps once from the fluxes it diagnoses at the start of the step and keeps them: the land presents the
# fluxes it used.
Oceananigans.TimeSteppers.time_step!(land::TerrariumSimulation, Δt) = Terrarium.timestep!(land.model, Δt; finalize = false)

#####
##### Checkpointing
#####

# A Terrarium integrator's clock, and its prognostic and auxiliary fields nested as its namespaces are: the auxiliary
# fields hold the surface fluxes of the last step, which the land presents; the tendencies follow from the state.
Oceananigans.prognostic_state(integrator::Terrarium.ModelIntegrator) =
    (clock = prognostic_state(integrator.clock),
     state = prognostic_state(integrator.state))

Oceananigans.prognostic_state(state::Terrarium.StateVariables) =
    (prognostic = prognostic_state(getfield(state, :prognostic)),
     auxiliary  = prognostic_state(getfield(state, :auxiliary)),
     namespaces = prognostic_state(getfield(state, :namespaces)))

function Oceananigans.restore_prognostic_state!(integrator::Terrarium.ModelIntegrator, from)
    restore_prognostic_state!(integrator.clock, from.clock)
    restore_prognostic_state!(integrator.state, from.state)
    return integrator
end

function Oceananigans.restore_prognostic_state!(state::Terrarium.StateVariables, from)
    restore_prognostic_state!(getfield(state, :prognostic), from.prognostic)
    restore_prognostic_state!(getfield(state, :auxiliary), from.auxiliary)
    restore_prognostic_state!(getfield(state, :namespaces), from.namespaces)
    return state
end
