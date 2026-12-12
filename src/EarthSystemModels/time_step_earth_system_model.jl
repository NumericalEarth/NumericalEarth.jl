#####
##### The time step: components step independently between coupling points
#####

function Oceananigans.TimeSteppers.maybe_prepare_first_time_step!(model::EarthSystemModel, Δt, callbacks)
    # The coupling point of the state set since construction: no step taken yet, so Δt = 0.
    if model.clock.iteration == 0
        update_state!(model, callbacks; Δt = 0)
    end
    return nothing
end

function Oceananigans.TimeSteppers.time_step!(model::EarthSystemModel, Δt; callbacks = [])
    maybe_prepare_first_time_step!(model, Δt, callbacks)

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

The coupling point of `model` after a step of `Δt`: the values are interpolated to the exchange grid, the couplings
compute their fluxes, the boundaries are regridded to the components, and every component applies its own; then the
`callbacks` at `UpdateStateCallsite` run.
"""
function Oceananigans.TimeSteppers.update_state!(model::EarthSystemModel, callbacks = []; Δt = model.clock.last_Δt)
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
        if callback.callsite isa UpdateStateCallsite
            callback(model)
        end
    end

    return nothing
end

Oceananigans.TimeSteppers.reconcile_state!(model::EarthSystemModel) = update_state!(model; Δt = 0)

function compute_values!(model::EarthSystemModel, ::Val{name}) where name
    values = model.exchange.values[name]
    compute!(values)
    interpolate_values!(values, model.exchange.grid)
    return nothing
end

compute_fluxes!(model::EarthSystemModel, ::Val{name}, Δt) where name = compute_fluxes!(model.couplings[name], model.exchange.values, model.exchange.fluxes[name], model.clock, Δt)
apply_boundaries!(model::EarthSystemModel, ::Val{name}) where name   = apply_boundaries!(model.components[name], model.boundaries[name])

# The time step of a coupled model follows its atmosphere's.
Oceananigans.Advection.cell_advection_timescale(model::EarthSystemModel)  = Oceananigans.Advection.cell_advection_timescale(model.components.atmosphere)
Oceananigans.Diagnostics.cell_diffusion_timescale(model::EarthSystemModel) = Oceananigans.Diagnostics.cell_diffusion_timescale(model.components.atmosphere)
