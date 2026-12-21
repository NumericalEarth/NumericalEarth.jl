#####
##### Interfaces: the state of the model between its components, computed on their own grid
#####

"""
$(SIGNATURES)

The interface between the components of `partners`, e.g. `(upper = (:atmosphere,), lower = (:ocean,))`, computed by
`formulation` on the `active_cells` of its `grid`, the `(i, j)` of the cells where the surface its lower partner lies
within is present, and on a component's grid of the ring of halo cells around them. `inputs` are its partners' values
on its grid, by role, and `clock` the model's. `state` holds a field for each output of the formulation. `area_fraction`
is the fraction of each piece of the grid the interface acts on, by which it multiplies its fluxes.
"""
struct ComponentInterface{G, F, P, A, R, I, S, C}
    grid          :: G
    formulation   :: F
    partners      :: P
    active_cells  :: A
    area_fraction :: R
    inputs        :: I
    state         :: S
    clock         :: C
end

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

Evaluate the formulation of `interface`, localized to each active cell, from its `inputs` and its previous `state`, at the
cell's `point = (; λ, φ, t)` and the time of its clock, and store the new `state`: a flux, computed per unit of the area
the interface acts on, times the interface's area fraction, so per unit area of the piece; a state as it is. The
formulation's `FieldTimeSeries` are brought to the clock's time first.
"""
function Oceananigans.TimeSteppers.update_state!(interface::ComponentInterface; Δt = interface.clock.last_Δt)
    grid  = interface.grid
    clock = interface.clock
    ftss  = extract_field_time_series(interface.formulation)

    foreach_element(ftss) do fts
        update_field_time_series!(fts, Time(clock.time))
    end

    flux_names  = interface_flux_names(interface.formulation)
    state_names = ()
    for name in keys(interface.state)
        if !(name in flux_names)
            state_names = (state_names..., name)
        end
    end

    launch!(architecture(grid), grid, interface.active_cells, _compute_fluxes!,
            interface.state[flux_names],
            interface.state[state_names],
            interface.formulation,
            interface.inputs,
            interface.area_fraction,
            grid,
            clock.time,
            convert(eltype(grid), Δt))

    return nothing
end

"""
    NoFluxes()

The formulation of an interface that computes nothing: its partners deliver their states only.
"""
struct NoFluxes end

InterfaceComputations.interface_inputs(::NoFluxes)  = NamedTuple()
InterfaceComputations.interface_outputs(::NoFluxes) = ()

Oceananigans.TimeSteppers.update_state!(::ComponentInterface{<:Any, <:NoFluxes}; Δt = nothing) = nothing

@kernel function _compute_fluxes!(fluxes, states, formulation, inputs, area_fraction, grid, time, Δt)
    i, j  = @index(Global, NTuple)

    point = (λ = ξnode(i, j, 1, grid, Center(), Center(), Center()), 
             φ = ηnode(i, j, 1, grid, Center(), Center(), Center()), 
             t = time)

    point_inputs = getvalue(inputs, i, j, 1, grid)
    previous     = getvalue(merge(fluxes, states), i, j, 1, grid)

    local_formulation = local_interface_formulation(formulation, i, j, grid, Time(time))
    
    outputs       = interface_fluxes(local_formulation, point_inputs, previous, point, Δt)
    flux_outputs  = outputs[keys(fluxes)]
    state_outputs = outputs[keys(states)]
    ℵ             = getvalue(area_fraction, i, j, 1, grid)

    # A flux per unit area of the piece; `ntuple` writes one store per entry, at a constant position
    ntuple(Val(length(fluxes))) do n
        @inbounds fluxes[n][i, j, 1] = ℵ * flux_outputs[n]
    end

    # A state as it is
    ntuple(Val(length(states))) do n
        @inbounds states[n][i, j, 1] = state_outputs[n]
    end
end
