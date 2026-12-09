#####
##### The time step: components step independently between coupling points
#####

using Oceananigans.TimeSteppers: maybe_prepare_first_time_step!

function Oceananigans.TimeSteppers.time_step!(model::EarthSystemModel, Δt; callbacks = [])
    
    maybe_prepare_first_time_step!(model, Δt, callbacks)
    
    # Compute "implicit" fluxes
    couple!(model, BeforeStep(), Δt)

    # Time-step the components 
    # TODO: for multi-GPU just switch the device!
    foreach_element(model.components) do component
        time_step!(component, Δt)
    end
    
    tick!(model.clock, Δt)
    
    # Couple "explicit" fluxes
    update_state!(model) # -> couple!(model, AfterStep(), Δt)
    return nothing
end

Oceananigans.TimeSteppers.update_state!(model::EarthSystemModel, args...) = couple!(model, AfterStep(), model.clock.last_Δt)

# The initial coupling point: the couplings implicit in the time step are solved at equilibrium (`Δt = 0`), then the
# others.
function Oceananigans.TimeSteppers.reconcile_state!(model::EarthSystemModel)
    couple!(model, BeforeStep(), 0)
    update_state!(model)
    return nothing
end

Oceananigans.initialize!(model::EarthSystemModel) = nothing

"""
$(SIGNATURES)

The coupling point `stage` of `model`, for the components the couplings of `stage` involve (and, after the step, the
components no coupling involves): the boundaries computed into a component's own memory, from its partners, are computed
first; the values move onto the exchange grid; the couplings compute their fluxes; the other boundaries are computed;
all are applied. Everything is computed at `nothing`, which recomputes it whatever the clock's time: the points after a
step and before the next one share it.
"""
function couple!(model::EarthSystemModel, stage, Δt)
    stage_couplings = Tuple(name for name in keys(model.couplings) if coupling_stage(model.couplings[name].formulation) isa typeof(stage))
    partnered       = Tuple(component for coupling in model.couplings for role in coupling.partners for component in role)
    coupled         = Tuple(unique(component for name in stage_couplings for role in model.couplings[name].partners for component in role))
    uncoupled       = Tuple(name for name in keys(model.components) if !(name in partnered))
    involved        = stage isa AfterStep ? (coupled..., uncoupled...) : coupled

    for name in involved, side in model.boundaries[name], boundary in side
        boundary isa Field && compute_at!(boundary, nothing)
    end

    for name in involved, value in model.exchange.values[name]
        value isa AbstractField && compute_at!(value, nothing)
    end

    for name in stage_couplings
        compute_fluxes!(model.couplings[name], model.exchange.values, model.exchange.fluxes[name], model.clock, Δt)
    end

    for name in involved, side in model.boundaries[name], boundary in side
        boundary isa Field || compute_at!(boundary, nothing)
    end

    for name in involved
        apply_boundaries!(model.components[name], model.boundaries[name])
    end

    return nothing
end
