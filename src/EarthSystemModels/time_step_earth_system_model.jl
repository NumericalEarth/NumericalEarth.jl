#####
##### The time step: components step independently between coupling points
#####

function Oceananigans.TimeSteppers.maybe_prepare_first_time_step!(model::EarthSystemModel, Δt, callbacks)
    # The coupling point of the state set since construction.
    if model.clock.iteration == 0
        update_state!(model, callbacks)
    end
    return nothing
end

function Oceananigans.TimeSteppers.time_step!(model::EarthSystemModel, Δt; callbacks = [])
    maybe_prepare_first_time_step!(model, Δt, callbacks)
    step_couplings!(model, Δt)

    foreach_element(values(model.components)) do component
        time_step!(component, Δt)
    end

    tick!(model.clock, Δt)
    update_state!(model, callbacks)
    return nothing
end

Oceananigans.initialize!(model::EarthSystemModel) = nothing

"""
$(SIGNATURES)

Advance the prognostic interface state of the couplings that have one over `Δt`, before the components step: their
step-mean fluxes are regridded to their partners, which apply them.
"""
function step_couplings!(model::EarthSystemModel, Δt)
    partners = Symbol[]
    for (name, coupling) in pairs(model.couplings)
        if !isempty(prognostic_state_names(coupling.formulation))
            step_fluxes!(model, Val(name), Δt)
            for components in coupling.partners
                append!(partners, components)
            end
        end
    end

    for name in unique(partners)
        compute_boundaries!(model, Val(name))
    end

    for name in unique(partners)
        apply_boundaries!(model, Val(name))
    end

    return nothing
end

"""
$(SIGNATURES)

The coupling point of `model`: the values are interpolated to the exchange grid, the couplings diagnose their fluxes
with their prognostic interface state held, the boundaries are regridded to the components, and every component
applies its own; then the `callbacks` at `UpdateStateCallsite` run. At iteration 0 the prognostic interface state,
unless set or restored, starts from the solution of the massless interface.
"""
function Oceananigans.TimeSteppers.update_state!(model::EarthSystemModel, callbacks = [])
    foreach_name(model.components) do _, name
        compute_values!(model, name)
    end

    foreach_name(model.couplings) do _, name
        maybe_initialize_interface_state!(model, name)
    end

    foreach_name(model.couplings) do _, name
        compute_fluxes!(model, name)
    end

    # Every boundary is computed before any component applies its own: applying changes what a component presents.
    foreach_name(model.components) do _, name
        compute_boundaries!(model, name)
    end

    foreach_name(model.components) do _, name
        apply_boundaries!(model, name)
    end

    for callback in callbacks
        if callback.callsite isa UpdateStateCallsite
            callback(model)
        end
    end

    return nothing
end

Oceananigans.TimeSteppers.reconcile_state!(model::EarthSystemModel) = update_state!(model)

function compute_values!(model::EarthSystemModel, ::Val{name}) where name
    values = model.exchange.values[name]
    compute!(values)
    interpolate_values!(values, model.exchange.grid)
    return nothing
end

compute_fluxes!(model::EarthSystemModel, ::Val{name}) where name   = compute_fluxes!(model.couplings[name], model.exchange.values, model.exchange.fluxes[name], model.clock)
step_fluxes!(model::EarthSystemModel, ::Val{name}, Δt) where name  = step_fluxes!(model.couplings[name], model.exchange.values, model.exchange.fluxes[name], model.clock, Δt)

# At iteration 0 a prognostic interface state, unless set or restored, is the solution of the massless formulation.
function maybe_initialize_interface_state!(model::EarthSystemModel, ::Val{name}) where name
    coupling = model.couplings[name]
    if !isempty(prognostic_state_names(coupling.formulation)) && model.clock.iteration == 0 && !model.interface_state_is_set
        massless_coupling = Coupling(massless(coupling.formulation), coupling.partners, coupling.active_cells, coupling.area_fraction)
        compute_fluxes!(massless_coupling, model.exchange.values, model.exchange.fluxes[name], model.clock)
    end
    return nothing
end
apply_boundaries!(model::EarthSystemModel, ::Val{name}) where name   = apply_boundaries!(model.components[name], model.boundaries[name])

# The time step of a coupled model follows its atmosphere's.
Oceananigans.Advection.cell_advection_timescale(model::EarthSystemModel)  = Oceananigans.Advection.cell_advection_timescale(model.components.atmosphere)
Oceananigans.Diagnostics.cell_diffusion_timescale(model::EarthSystemModel) = Oceananigans.Diagnostics.cell_diffusion_timescale(model.components.atmosphere)
