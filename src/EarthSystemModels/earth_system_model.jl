#####
##### The Earth system model: its components, their exchange, the couplings between them and their boundaries
#####

mutable struct EarthSystemModel{A, C, P, X, K, B} <: AbstractModel{Nothing, A}
    architecture :: A
    clock        :: C
    components   :: P   # NamedTuple of components
    exchange     :: X   # (; grid, values, fluxes): the exchange grid, each component's values and each coupling's fluxes on it
    couplings    :: K   # NamedTuple of `Coupling`s
    boundaries   :: B   # per component, what it receives at its `top` and `bottom`
end

Base.summary(model::EarthSystemModel) = string("EarthSystemModel{", nameof(typeof(architecture(model))), "}",
                                               "(time = ", prettytime(model.clock.time), ", iteration = ", model.clock.iteration, ")")

function Base.show(io::IO, model::EarthSystemModel)
    print(io, summary(model))
    print_branches(io, (; components = map(component_model, model.components), exchange = model.exchange, couplings = model.couplings,
                          boundaries = model.boundaries), "")
    return nothing
end

# Each entry of `tree` on a branch of its own: a `NamedTuple` as the branches below it, a number as itself, anything else
# by its summary.
function print_branches(io, @nospecialize(tree::NamedTuple), indent)
    for (n, name) in enumerate(keys(tree))
        last   = n == length(tree)
        branch = tree[name]
        print(io, "\n", indent, last ? "└── " : "├── ", name)
        if branch isa NamedTuple && !isempty(branch)
            print_branches(io, branch, indent * (last ? "    " : "│   "))
        elseif branch isa NamedTuple
            print(io, ": (;)")
        elseif branch isa Number
            print(io, ": ", branch)
        else
            print(io, ": ", summary(branch))
        end
    end
    return nothing
end

Base.eltype(model::EarthSystemModel)                                       = eltype(model.exchange.grid)
Oceananigans.prognostic_fields(::EarthSystemModel)                         = nothing
Oceananigans.fields(::EarthSystemModel)                                    = NamedTuple()
Oceananigans.Architectures.architecture(model::EarthSystemModel)           = model.architecture
Oceananigans.Simulations.iteration(model::EarthSystemModel)                = model.clock.iteration
Oceananigans.Simulations.timestepper(::EarthSystemModel)                   = nothing
Oceananigans.OutputWriters.default_included_properties(::EarthSystemModel) = tuple()
Oceananigans.Utils.prettytime(model::EarthSystemModel)                     = prettytime(model.clock.time)

Oceananigans.Simulations.reset_clock!(component::Simulation) = reset_clock!(component.model)
Oceananigans.Simulations.reset_clock!(component)             = reset!(getproperty(component, :clock))

function Oceananigans.Simulations.reset_clock!(model::EarthSystemModel)
    reset!(model.clock)
    for component in model.components
        reset_clock!(component)
    end
    return nothing
end

Oceananigans.TimeSteppers.reset!(model::EarthSystemModel) = reset_clock!(model)

function remove_default_stop_callbacks!(component::Simulation)
    callbacks = component.callbacks
    if !isnothing(callbacks)
        pop!(callbacks, :stop_time_exceeded, nothing)
        pop!(callbacks, :stop_iteration_exceeded, nothing)
        pop!(callbacks, :wall_time_limit_exceeded, nothing)
        pop!(callbacks, :nan_checker, nothing)
    end
    return nothing
end

remove_default_stop_callbacks!(component) = nothing

default_earth_system_clock(components::NamedTuple) = default_earth_system_clock(get(components, :atmosphere, nothing))
default_earth_system_clock(atmosphere::Simulation) = zero(component_model(atmosphere).clock)
default_earth_system_clock(atmosphere)             = Clock{Float64}(time = 0)

#####
##### Construction
#####

"""
$(SIGNATURES)

An Earth system model of `components`, a `NamedTuple` such as `(; atmosphere, radiation, sea_ice, ocean)`. The
components couple where a formulation exists for them (`default_formulation`): every surface (a component presenting
an `area_fraction`) with the surface it lies on, and with the components spanning the cell together. `couplings` replaces
formulations by the coupling's name: a formulation replaces the default (`(; atmosphere_ocean =
AtmosphereSurfaceFluxes(...))`), a `NamedTuple` of its fields replaces those fields of the default (`(; sea_ice_ocean =
(; drag_reference_depth = 6))`).
"""
function EarthSystemModel(components::NamedTuple; couplings = NamedTuple(), clock = default_earth_system_clock(components))
    #####
    ##### The couplings between the components, what each presents and the grid it presents on
    #####

    for component in components
        remove_default_stop_callbacks!(component)
    end

    names      = keys(components)
    components = NamedTuple{names}(adopt_clock.(Tuple(components), Ref(clock)))
    presented  = map(surface_state, components)

    formulations, partners, parents = discover_couplings(components, presented, couplings)

    # A component presents its surface state and what the couplings acting on it derive from it.
    states = NamedTuple{names}(Tuple(merge_distinct(presented[name], requested_state(name, formulations, partners, components))
                                     for name in names))
    grids  = NamedTuple{names}(Tuple(first(value.grid for value in state
                                           if value isa AbstractField && !(value isa AbstractField{Nothing, Nothing, Nothing}))
                                     for state in states))

    for (surface, parent) in pairs(parents)
        grids[surface] == grids[parent] || throw(ArgumentError("$surface and the $parent it lies on must share a grid"))
    end

    #####
    ##### The exchange grid of the participants (the surfaces and the receivers), and every component's values on it
    #####

    declared         = map(boundaries, components)
    participants     = Tuple(name for name in names if is_surface(states[name]) || !isempty(declared[name]))
    grid, regridders = exchange_grid(Tuple(grids[name] for name in participants))
    regridders       = NamedTuple{participants}(regridders)

    values = NamedTuple()
    for name in names
        if name in participants
            onto = isnothing(regridders[name]) ? nothing : regridders[name].onto
        elseif grids[name] == grid
            onto = nothing
        else
            onto = conservative_regridder(grid, grids[name])
        end
        values = merge(values, (; name => onto_exchange_grid(states[name], grids[name], grid, onto, name in participants)))
    end

    values = capped_area_fractions(values, parents)
    for component_values in values, value in component_values
        value isa AbstractField && compute_at!(value, nothing)
    end

    #####
    ##### The couplings: active where the surface their lower partner lies within is present, with a field for each
    ##### output, and the area each acts on (a stacked coupling the whole surface, a spanning one the part no other
    ##### surface lies on)
    #####

    surfaces       = Tuple(name for name in names if is_surface(states[name]))
    whole_areas    = NamedTuple{surfaces}(Tuple(whole_area(surface, parents, values) for surface in surfaces))
    active_cells   = NamedTuple()
    fluxes         = NamedTuple()
    coupling_areas = NamedTuple()

    for name in keys(partners)
        formulation = formulations[name]
        roles       = partners[name]
        lower       = only(roles.lower)
        outputs     = interface_outputs(formulation)
        validate_formulation(formulation, partner_values(roles, values), grid)

        lying_fractions = Tuple(values[surface].area_fraction for surface in keys(parents) if parents[surface] === lower)
        if is_surface(states[first(roles.upper)]) || isempty(lying_fractions)
            acting_area = whole_areas[lower]
        else
            acting_area = (whole_areas[lower]..., 1 - reduce(+, lying_fractions))
        end

        active_cells   = merge(active_cells, (; name => surface_cells(grid, first(whole_areas[lower]))))
        fluxes         = merge(fluxes, (; name => NamedTuple{outputs}(Tuple(Field(cell_centers, grid) for output in outputs))))
        coupling_areas = merge(coupling_areas, (; name => acting_area))
    end

    exchange  = (; grid, values, fluxes)
    couplings = map(Coupling, formulations, partners, active_cells)

    #####
    ##### What each component receives at its top (from the surfaces lying on it and the spanning components) and at
    ##### its bottom (from the surface it lies on)
    #####

    spanning = Tuple(name for name in names if !is_surface(states[name]))
    received = NamedTuple()
    for receiver in names
        if is_surface(states[receiver])
            lying_surfaces = Tuple(surface for surface in keys(parents) if parents[surface] === receiver)
            adjacent       = (top = (lying_surfaces..., spanning...), bottom = haskey(parents, receiver) ? (parents[receiver],) : ())
            receiving_area = whole_areas[get(parents, receiver, receiver)]
        else
            adjacent       = (top = (), bottom = ())
            receiving_area = ()
        end
        back     = isempty(declared[receiver]) || isnothing(regridders[receiver]) ? nothing : regridders[receiver].back
        sides    = component_boundaries(receiver, declared[receiver], adjacent, receiving_area, back, grids, states, exchange, couplings,
                                        coupling_areas)
        received = merge(received, (; receiver => sides))
    end

    model = EarthSystemModel(architecture(grid), clock, components, exchange, couplings, received)
    reconcile_state!(model)

    return model
end

overridden(default, formulation)        = formulation
overridden(default, fields::NamedTuple) = setproperties(default, fields)

is_surface(state) = haskey(state, :area_fraction)

"""
$(SIGNATURES)

The couplings of `components`, from what they `presented`: by name, the formulation and the partners by role of each,
and for each surface lying on another, that surface. A surface couples with the surface it lies on
(`default_formulation(surface, other)`, as `upper` on `lower`) and with the components spanning the cell together
(`default_formulation(spanning, surface)`, the spanning components `upper`, the surface `lower`, what it lies on
`base`), in a coupling named after the first spanning component. Roles are tuples of component names. The formulations
of `overrides` replace the defaults by the coupling's name.
"""
function discover_couplings(components, presented, overrides)
    surfaces = Tuple(name for name in keys(components) if is_surface(presented[name]))
    spanning = Tuple(name for name in keys(components) if !is_surface(presented[name]))

    formulations = NamedTuple()
    partners     = NamedTuple()
    parents      = NamedTuple()

    for upper in surfaces, lower in surfaces
        formulation = upper === lower ? nothing : default_formulation(components[upper], components[lower])
        if !isnothing(formulation)
            haskey(parents, upper) && throw(ArgumentError("$upper lies on both $(parents[upper]) and $lower"))
            name         = Symbol(upper, :_, lower)
            formulations = merge(formulations, (; name => formulation))
            partners     = merge(partners, (; name => (upper = (upper,), lower = (lower,))))
            parents      = merge(parents, (; upper => lower))
        end
    end

    for surface in surfaces
        formulation = isempty(spanning) ? nothing : default_formulation(components[spanning], components[surface])
        if !isnothing(formulation)
            name         = Symbol(first(spanning), :_, surface)
            roles        = haskey(parents, surface) ? (upper = spanning, lower = (surface,), base = (parents[surface],)) :
                                                      (upper = spanning, lower = (surface,))
            formulations = merge(formulations, (; name => formulation))
            partners     = merge(partners, (; name => roles))
        end
    end

    for name in keys(overrides)
        haskey(partners, name) || throw(ArgumentError("the components make no coupling named $name, only $(keys(partners))"))
    end

    return merge(formulations, map(overridden, formulations[keys(overrides)], overrides)), partners, parents
end

# What the couplings acting on surface `name` derive from its state.
requested_state(name, formulations, partners, components) =
    merge_distinct((derived_state(formulations[coupling], components[name]) for coupling in keys(partners) if partners[coupling].lower === (name,))...)

function merge_distinct(first, rest...)
    for other in rest
        common = intersect(keys(first), keys(other))
        isempty(common) || throw(ArgumentError("$(Tuple(common)) is presented twice"))
        first = merge(first, other)
    end
    return first
end

merge_distinct() = NamedTuple()

#####
##### Area fractions on the exchange grid
#####

# Each surface on the cell takes at most what the surfaces before it leave, the surfaces others lie on first.
function capped_area_fractions(values, parents)
    on_cell = Tuple(name for name in keys(values) if is_surface(values[name]) && !haskey(parents, name))
    ordered = (Tuple(surface for surface in on_cell if surface in parents)..., Tuple(surface for surface in on_cell if !(surface in parents))...)
    isempty(ordered) && return values

    covered = values[first(ordered)].area_fraction
    for surface in ordered[2:end]
        fraction = min(values[surface].area_fraction, 1 - covered)
        covered  = covered + fraction
        values   = merge(values, (; surface => merge(values[surface], (; area_fraction = fraction))))
    end
    return values
end

# The fractions from the cell down to `surface`: of the cell, then of each surface on the way.
whole_area(surface, parents, values) = haskey(parents, surface) ? (whole_area(parents[surface], parents, values)..., values[surface].area_fraction) :
                                                                   (values[surface].area_fraction,)

# The cells of the exchange `grid` where `fraction` is positive, and on a component's grid the ring of halo cells around them.
function surface_cells(grid, fraction)
    ii, jj, _ = contiguousrange(horizontally_extended_interior_kernel_parameters(horizontal_cells(grid)))
    present   = Field(cell_centers, grid)
    launch!(architecture(grid), grid, KernelParameters(ii, jj, 1:1), _compute!, present.data, fraction)
    cells, _  = labeled_indices(grid, view(present.data, :, :, 1) .> 0, (true,))
    return cells
end

#####
##### Boundaries: what a component receives
#####

"""
$(SIGNATURES)

A flux per the area `source` as a flux per the area `destination`, each the fractions from the cell down to it: times
the fractions `source` has past `destination`, the value first so that a face value keeps its location.
"""
function weighted_flux(value, source, destination)
    fractions = source[length(destination)+1:end]
    isempty(fractions) && return value
    return value * interpolate_operation(instantiated_location(value), reduce(*, reverse(fractions)))
end

"""
$(SIGNATURES)

What `receiver` receives at each side it `declared`, by name: the fluxes of the `couplings` on that side (it is the
lower partner for its top, an upper partner for its bottom), weighted from the area each acts on to the receiver's
`area`, and the values of the components `adjacent` to it there. Terms on the receiver's grid are read in place;
terms on the exchange grid, when it is another grid, are summed there and moved `back`, vectors in geographic
directions. A name declared with a field is computed into that field.
"""
function component_boundaries(receiver, declared, adjacent, area, back, grids, states, exchange, couplings, coupling_areas)
    own_grid = grids[receiver]
    sides    = NamedTuple()

    for side in keys(declared)
        side_couplings = Tuple(name for name in keys(couplings)
                               if receiver in (side === :top ? couplings[name].partners.lower : couplings[name].partners.upper))
        targets = NamedTuple()
        for entry in declared[side]
            targets = merge(targets, entry isa Symbol ? (; entry => cell_centers) : (; first(entry) => last(entry)))
        end

        own_terms  = NamedTuple()
        moved_back = NamedTuple()
        for name in keys(targets)
            from_couplings  = Tuple(coupling for coupling in side_couplings if haskey(exchange.fluxes[coupling], name))
            from_components = Tuple(component for component in adjacent[side] if haskey(states[component], name))
            is_flux         = Tuple(name in interface_flux_names(couplings[coupling].formulation) for coupling in from_couplings)
            length(from_couplings) > 1 && !all(is_flux) &&
                throw(ArgumentError("$receiver receives $name, a state, from $(length(from_couplings)) couplings"))
            targets[name] isa AbstractField && !isempty(from_couplings) &&
                throw(ArgumentError("$receiver computes $name into its own field before the couplings, which cannot feed it"))

            outputs   = Tuple(flux ? weighted_flux(exchange.fluxes[coupling][name], coupling_areas[coupling], area) : exchange.fluxes[coupling][name]
                              for (coupling, flux) in zip(from_couplings, is_flux))
            same_grid = Tuple(states[component][name] for component in from_components if grids[component] == own_grid)
            elsewhere = Tuple(exchange.values[component][name] for component in from_components if grids[component] != own_grid)

            if isnothing(back)
                own_terms = merge(own_terms, (; name => (outputs..., same_grid..., elsewhere...)))
            else
                own_terms = merge(own_terms, (; name => same_grid))
                summed    = (outputs..., elsewhere...)
                if !isempty(summed)
                    total      = reduce(+, summed)
                    source     = total isa RegriddedOperation ? total.destination : Field(total)
                    moved_back = merge(moved_back, (; name => RegriddedOperation(Field(cell_centers, own_grid), back, source)))
                end
            end
        end

        for (x, y) in pairs(vector_pairs)
            if haskey(moved_back, x) && haskey(moved_back, y)
                grid_x, grid_y = turned(own_grid, intrinsic_vector, moved_back[x], moved_back[y])
                moved_back     = merge(moved_back, (; x => grid_x, y => grid_y))
            end
        end

        side_boundaries = NamedTuple()
        for (name, target) in pairs(targets)
            terms = haskey(moved_back, name) ? (moved_back[name], own_terms[name]...) : own_terms[name]
            if isempty(terms)
                boundary = ZeroField()
            else
                location   = target isa AbstractField ? instantiated_location(target) : target
                expression = reduce(+, (interpolate_operation(location, term) for term in terms))
                if target isa AbstractField
                    boundary = Field(interpolate_identity(location, expression); data = target.data,
                                     boundary_conditions = target.boundary_conditions)
                else
                    boundary = expression
                end
            end
            side_boundaries = merge(side_boundaries, (; name => boundary))
        end

        sides = merge(sides, (; side => side_boundaries))
    end

    return sides
end

#####
##### Checkpointing and checks
#####

Oceananigans.prognostic_state(model::EarthSystemModel) = (clock      = prognostic_state(model.clock),
                                                          components = prognostic_state(model.components),
                                                          fluxes     = prognostic_state(model.exchange.fluxes))

function Oceananigans.restore_prognostic_state!(model::EarthSystemModel, state)
    restore_prognostic_state!(model.clock, state.clock)
    restore_prognostic_state!(model.components, state.components)
    restore_prognostic_state!(model.exchange.fluxes, state.fluxes)
    update_state!(model)
    return model
end

Oceananigans.restore_prognostic_state!(model::EarthSystemModel, ::Nothing) = model

# NaNs show first in the couplings' fluxes.
Oceananigans.Diagnostics.default_nan_checker(model::EarthSystemModel) =
    isempty(model.exchange.fluxes) ? nothing : NaNChecker(map(first, model.exchange.fluxes))
