#####
##### The time step: components step independently between coupling points
#####

using Oceananigans.TimeSteppers: maybe_prepare_first_time_step!

function Oceananigans.TimeSteppers.time_step!(model::EarthSystemModel, Δt; callbacks = [])
    maybe_prepare_first_time_step!(model, Δt, callbacks)

    # Time-step the components 
    # TODO: for multi-GPU just switch the device!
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

The coupling point of `model`, with the time step its clock last took: the values move onto the exchange grid, the
couplings compute their fluxes, the boundaries are computed, and every component applies its own; then the `callbacks`
at `UpdateStateCallsite` run.
"""
function Oceananigans.TimeSteppers.update_state!(model::EarthSystemModel, callbacks = [])
    Δt = model.clock.last_Δt

    foreach_name(model.components) do _, name
        compute_values!(model, name)
    end

    foreach_name(model.couplings) do _, name
        compute_fluxes!(model, name, Δt)
    end

    # Every boundary is computed before any component applies its own: applying changes what a component presents.
    foreach_name(model.components) do _, name
        compute_boundaries!(model, name)
    end

    foreach_name(model.components) do _, name
        apply_boundaries!(model, name)
    end

    for callback in callbacks
        callback.callsite isa UpdateStateCallsite && callback(model)
    end

    return nothing
end

function compute_boundaries!(model, ::Val{name}) where name
    foreach_element(values(model.boundaries[name])) do side
        foreach_element(values(side)) do boundary
            compute_at!(boundary, nothing)
        end
    end
end

function compute_values!(model, ::Val{name}) where name
    foreach_element(values(model.exchange.values[name])) do value
        value isa AbstractField && compute_at!(value, nothing)
    end
end

compute_fluxes!(model, ::Val{name}, Δt) where name = compute_fluxes!(model.couplings[name], model.exchange.values, model.exchange.fluxes[name], model.clock, Δt)

apply_boundaries!(model::EarthSystemModel, ::Val{name}) where name = apply_boundaries!(model.components[name], model.boundaries[name])
