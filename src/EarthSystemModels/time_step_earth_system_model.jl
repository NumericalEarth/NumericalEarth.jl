#####
##### The time step: the interfaces and the components step independently between coupling points
#####

function Oceananigans.TimeSteppers.maybe_prepare_first_time_step!(model::EarthSystemModel, Δt, callbacks)
    # The coupling point of the state set since construction, before the first step.
    if model.clock.iteration == 0
        update_state!(model, callbacks)
    end
    return nothing
end

"""
$(SIGNATURES)

Advance `model` by `Δt`: the interfaces advance their prognostic state, and the components that receive what the
stepped interfaces output take it; then every component takes its step, the clock ticks, and `update_state!` couples
them at the new time.
"""
function Oceananigans.TimeSteppers.time_step!(model::EarthSystemModel, Δt; callbacks = [])
    maybe_prepare_first_time_step!(model, Δt, callbacks)

    stepped = ()
    for (name, interface) in pairs(model.interfaces)
        if !isempty(prognostic_fields(interface.formulation, interface.state))
            time_step!(interface, Δt)
            stepped = (stepped..., name)
        end
    end

    receivers = ()
    for (name, boundaries) in pairs(model.exchanger.boundaries)
        if any(origin -> origin in stepped, keys(boundaries))
            receivers = (receivers..., name)
        end
    end

    # Every boundary is computed before any component applies its own: applying changes what a component presents.
    for name in receivers
        compute_boundaries!(model, Val(name))
    end

    for name in receivers
        apply_boundaries!(model, Val(name))
    end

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

The coupling point of `model`: the exchanger interpolates the values onto the interfaces' grid, the interfaces diagnose
their state, the exchanger regrids the boundaries to the components, and every component applies its own; then the
`callbacks` at `UpdateStateCallsite` run.
"""
function Oceananigans.TimeSteppers.update_state!(model::EarthSystemModel, callbacks = [])
    foreach_name(model.components) do _, name
        compute_values!(model, name)
    end

    foreach_element(values(model.interfaces)) do interface
        update_state!(interface)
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
    values = model.exchanger.values[name]
    compute!(values)
    interpolate_values!(values)
    return nothing
end

apply_boundaries!(model::EarthSystemModel, ::Val{name}) where name = apply_boundaries!(model.components[name], model.exchanger.boundaries[name])

# The time step of a coupled model follows its atmosphere's.
Oceananigans.Advection.cell_advection_timescale(model::EarthSystemModel)  = Oceananigans.Advection.cell_advection_timescale(model.components.atmosphere)
Oceananigans.Diagnostics.cell_diffusion_timescale(model::EarthSystemModel) = Oceananigans.Diagnostics.cell_diffusion_timescale(model.components.atmosphere)
