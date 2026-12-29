#####
##### Interfaces: the state of the model between its components, computed on their own grid
#####

"""
The interfaces of an Earth system model, `nothing` where a partner is absent.
"""
struct ComponentInterfaces{AO, AS, AL, SO}
    atmosphere_ocean   :: AO
    atmosphere_sea_ice :: AS
    atmosphere_land    :: AL
    sea_ice_ocean      :: SO
end

"""
$(SIGNATURES)

The interface between the components of `partners`, e.g. `(upper = (:atmosphere,), lower = (:ocean,))`, computed by
`formulation` on the `active_cells` of its `grid`, the `(i, j)` of the cells where the surface its lower partner lies
within is present, and on a component's grid of the ring of halo cells around them. `inputs` are its partners' values
on its grid, by role, and `clock` the model's. `state` holds a field for each output of the formulation. `area_fraction`
is the fraction of each piece of the grid the interface acts on, by which it multiplies its fluxes. `initialized` tells
whether its prognostic state was set, restored or kept through a reset.
"""
mutable struct ComponentInterface{G, F, P, A, R, I, S, C}
    grid          :: G
    formulation   :: F
    partners      :: P
    active_cells  :: A
    area_fraction :: R
    inputs        :: I
    state         :: S
    clock         :: C
    initialized   :: Bool
end

ComponentInterface(grid, formulation, partners, active_cells, area_fraction, inputs, state, clock) =
    ComponentInterface(grid, formulation, partners, active_cells, area_fraction, inputs, state, clock, false)

Oceananigans.Grids.grid(interface::ComponentInterface) = interface.grid

Base.summary(interface::ComponentInterface) = string("ComponentInterface of ", interface.partners, " on ", length(interface.active_cells),
                                                     " cells by ", summary(interface.formulation))

Base.show(io::IO, interface::ComponentInterface) = print(io, summary(interface))

"""
$(SIGNATURES)

The values on the exchange grid each role of `partners` gives `formulation`: the names `interface_inputs(formulation)`
lists for the role, as the components of the role present them. The components of a role present distinct names.
"""
function partner_values(partners, values, formulation)
    inputs      = interface_inputs(formulation)
    role_values = NamedTuple()
    for (role, components) in pairs(partners)
        role_inputs = NamedTuple()
        for component in components, name in get(inputs, role, ())
            if haskey(values[component], name)
                role_inputs = merge_distinct(role_inputs, (; name => values[component][name]))
            end
        end
        role_values = merge(role_values, (; role => role_inputs))
    end
    return role_values
end

"""
$(SIGNATURES)

Diagnose the `state` of `interface` from its `inputs` at the time of its clock, holding its prognostic state, at each
active cell: the formulation, localized to the cell, gives every output from the inputs, the previous state and the
cell's `point = (; λ, φ, t)`; a flux, computed per unit of the area the interface acts on, is stored times the area
fraction, so per unit area of the piece, a state as it is. At iteration 0, a prognostic state that was not set or
restored is first the solution of the massless interface. The formulation's `FieldTimeSeries` are brought to the
clock's time first.
"""
function Oceananigans.TimeSteppers.update_state!(interface::ComponentInterface)
    clock = interface.clock
    ftss  = extract_field_time_series(interface.formulation)

    foreach_element(ftss) do fts
        update_field_time_series!(fts, Time(clock.time))
    end

    prognostic = !isempty(prognostic_fields(interface.formulation, interface.state))
    if prognostic && !interface.initialized
        initialize_interface_state!(clock, interface)
    end

    compute_interface_state!(interface, interface.formulation, clock.time, nothing)

    return nothing
end

"""
$(SIGNATURES)

Advance the prognostic state of `interface` over `Δt`, and store every output at the stepped state: the step starts
from the similarity scales and transfer coefficients of the last diagnosis. The formulation's `FieldTimeSeries` are
first brought to hold the times from the start to the end of the step. A diagnostic interface has no state to advance.
"""
function Oceananigans.TimeSteppers.time_step!(interface::ComponentInterface, Δt)
    if !isempty(prognostic_fields(interface.formulation, interface.state))
        time = interface.clock.time
        foreach_element(extract_field_time_series(interface.formulation)) do fts
            update_field_time_series!(fts, Time(time), Time(time + Δt))
        end
        compute_interface_state!(interface, interface.formulation, time, Δt)
    end
    return nothing
end

"""
$(SIGNATURES)

Set the prognostic state of `interface`, e.g. `set!(model.interfaces.atmosphere_land; T = 288, q = 0.01)`, and diagnose
the rest from it. Every prognostic variable is given, by the names of `prognostic_fields` (`T` and `q` of a canopy-air
node, `Mᶜⁿᵖʸ` of a canopy water store, `T` of a skin with a heat capacity; one entry per tile of a
`TiledLandInterface`, as `vegetated = (; T, q), bare = (; T)`), each anything `Oceananigans.set!` accepts.
"""
function Oceananigans.Fields.set!(interface::ComponentInterface; values...)
    fields = prognostic_fields(interface.formulation, interface.state)
    set_prognostic_fields!(fields, NamedTuple(values))
    interface.initialized = true
    update_state!(interface)
    return nothing
end

function set_prognostic_fields!(fields, values)
    issetequal(keys(values), keys(fields)) ||
        throw(ArgumentError("the prognostic state is $(keys(fields)), found $(keys(values))"))
    for name in keys(fields)
        set_prognostic_fields!(fields[name], values[name])
    end
    return nothing
end

# The interface kernels run over the ring of halo cells too.
function set_prognostic_fields!(field::AbstractField, value)
    set!(field, value)
    fill_halo_regions!(field)
    return nothing
end

Oceananigans.prognostic_state(interface::ComponentInterface) = prognostic_state(prognostic_fields(interface.formulation, interface.state))

function Oceananigans.restore_prognostic_state!(interface::ComponentInterface, state::NamedTuple)
    restore_prognostic_state!(prognostic_fields(interface.formulation, interface.state), state)
    interface.initialized = true
    return interface
end

# A state that was not stepped is the solution of the massless interface.
function initialize_interface_state!(clock, interface)
    if clock.iteration == 0
        compute_interface_state!(interface, massless(interface.formulation), clock.time, nothing)
    end
    return nothing
end

function compute_interface_state!(interface, formulation, time, Δt)
    grid        = interface.grid
    flux_names  = interface_flux_names(formulation)
    state_names = ()
    for name in keys(interface.state)
        if !(name in flux_names)
            state_names = (state_names..., name)
        end
    end

    launch!(architecture(grid), grid, interface.active_cells, _compute_fluxes!,
            interface.state[flux_names],
            interface.state[state_names],
            formulation,
            interface.inputs,
            interface.area_fraction,
            grid,
            time,
            isnothing(Δt) ? nothing : convert(eltype(grid), Δt))

    return nothing
end

@kernel function _compute_fluxes!(fluxes, states, formulation, inputs, area_fraction, grid, time, Δt)
    i, j  = @index(Global, NTuple)

    point = (λ = ξnode(i, j, 1, grid, Center(), Center(), Center()), 
             φ = ηnode(i, j, 1, grid, Center(), Center(), Center()), 
             t = time)

    point_inputs = getvalue(inputs, i, j, 1, grid)
    previous     = getvalue(merge(fluxes, states), i, j, 1, grid)

    local_formulation = local_interface_formulation(formulation, i, j, grid, Time(time), Time(time + something(Δt, 0)))

    outputs = interface_fluxes(local_formulation, point_inputs, previous, point, Δt)
    ℵ       = getvalue(area_fraction, i, j, 1, grid)

    # A flux per unit area of the piece; `ntuple` writes one store per entry, at a constant position
    ntuple(Val(length(fluxes))) do n
        @inbounds fluxes[n][i, j, 1] = ℵ * outputs[keys(fluxes)[n]]
    end

    # A state as it is
    ntuple(Val(length(states))) do n
        @inbounds states[n][i, j, 1] = outputs[keys(states)[n]]
    end
end
