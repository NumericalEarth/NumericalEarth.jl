#####
##### Couplings: the fluxes computed on the exchange grid between partners
#####

"""
$(SIGNATURES)

A coupling computed by `formulation` on the `active_cells` of the exchange grid, the `(i, j)` of the cells where the
surface its lower partner lies within is present, and on a component's grid of the ring of halo cells around them.
`partners` names the components of each role, e.g. `(upper = (:atmosphere,), lower = (:ocean,))`. `area_fraction` is
the fraction of each piece of the exchange grid the coupling acts on, by which it multiplies its fluxes.
"""
struct Coupling{F, P, A, R}
    formulation   :: F
    partners      :: P
    active_cells  :: A
    area_fraction :: R
end

Base.summary(coupling::Coupling) = string("Coupling of ", coupling.partners, " on ", length(coupling.active_cells), " cells by ", summary(coupling.formulation))

Base.show(io::IO, coupling::Coupling) = print(io, summary(coupling))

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

Evaluate the formulation of `coupling`, localized to each active cell, from its partners' `values` on the exchange grid
and its previous `fluxes`, at the cell's `point = (; λ, φ, t)`, and store the new `fluxes`: a flux, computed per unit
of the area the coupling acts on, times the coupling's area fraction, so per unit area of the piece; a state as it is.
The formulation's `FieldTimeSeries` are brought to the clock's time first.
"""
function compute_fluxes!(coupling::Coupling, values, fluxes, clock, Δt)
    grid = first(fluxes).grid
    ftss = extract_field_time_series(coupling.formulation)
    
    foreach_element(ftss) do fts
        update_field_time_series!(fts, Time(clock.time))
    end

    flux_names  = interface_flux_names(coupling.formulation)
    state_names = ()
    for name in keys(fluxes)
        if !(name in flux_names)
            state_names = (state_names..., name)
        end
    end

    inputs = partner_values(coupling.partners, values, coupling.formulation)
    launch!(architecture(grid), grid, coupling.active_cells, _compute_fluxes!, 
            fluxes[flux_names], 
            fluxes[state_names],
            coupling.formulation, 
            inputs,
            coupling.area_fraction,
            grid, 
            clock.time, 
            convert(eltype(grid), Δt))

    return nothing
end

"""
    NoFluxes()

The formulation of a coupling that computes nothing: its partners deliver their states only.
"""
struct NoFluxes end

InterfaceComputations.interface_inputs(::NoFluxes)  = NamedTuple()
InterfaceComputations.interface_outputs(::NoFluxes) = ()

compute_fluxes!(::Coupling{<:NoFluxes}, values, fluxes, clock, Δt) = nothing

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

    # A flux per unit area of the piece
    foreach_element(map(tuple, values(fluxes), values(flux_outputs))) do (field, flux)
        @inbounds field[i, j, 1] = ℵ * flux
    end

    # A state as it is
    foreach_element(map(tuple, values(states), values(state_outputs))) do (field, state)
        @inbounds field[i, j, 1] = state
    end
end
