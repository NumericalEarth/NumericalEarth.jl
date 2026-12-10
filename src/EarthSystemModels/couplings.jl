#####
##### Couplings: the fluxes computed on the exchange grid between partners
#####

"""
$(SIGNATURES)

A coupling computed by `formulation` on the `active_cells` of the exchange grid, the `(i, j)` of the cells where the
surface its lower partner lies within is present, and on a component's grid of the ring of halo cells around them.
`partners` names the components of each role, e.g. `(upper = (:atmosphere,), lower = (:ocean,))`.
"""
struct Coupling{F, P, A}
    formulation  :: F
    partners     :: P
    active_cells :: A
end

Base.summary(coupling::Coupling) = string("Coupling of ", coupling.partners, " on ", length(coupling.active_cells), " cells by ",
                                          summary(coupling.formulation))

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
and its previous `fluxes`, at the cell's `point = (; λ, φ, t)`, and store the new `fluxes`. The formulation's
`FieldTimeSeries` are brought to the clock's time first.
"""
function compute_fluxes!(coupling::Coupling, values, fluxes, clock, Δt)
    grid = first(fluxes).grid
    for fts in extract_field_time_series(coupling.formulation)
        update_field_time_series!(fts, Time(clock.time))
    end

    inputs = partner_values(coupling.partners, values, coupling.formulation)
    launch!(architecture(grid), grid, coupling.active_cells, _compute_fluxes!,
            fluxes, coupling.formulation, inputs, grid, clock.time, convert(eltype(grid), Δt))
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

@kernel function _compute_fluxes!(fluxes, formulation, inputs, grid, time, Δt)
    i, j  = @index(Global, NTuple)

    point = (λ = ξnode(i, j, 1, grid, Center(), Center(), Center()), 
             φ = ηnode(i, j, 1, grid, Center(), Center(), Center()), 
             t = time)

    point_inputs = getvalue(inputs, i, j, 1, grid)
    point_fluxes = getvalue(fluxes, i, j, 1, grid)

    local_formulation = local_interface_formulation(formulation, i, j, grid, Time(time))
    new_fluxes        = interface_fluxes(local_formulation, point_inputs, point_fluxes, point, Δt)
    store!.(Tuple(fluxes), i, j, Tuple(new_fluxes[keys(fluxes)]))
end
