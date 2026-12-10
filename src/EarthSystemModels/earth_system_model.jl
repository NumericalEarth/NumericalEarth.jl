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

# Each entry of `tree` on a branch of its own: a `NamedTuple` or a tuple as the branches below it, a number as itself,
# anything else by its summary.
function print_branches(io, @nospecialize(tree::Union{NamedTuple, Tuple}), indent)
    for (n, name) in enumerate(keys(tree))
        branch = tree[name]
        if n == length(tree)
            print(io, "\n", indent, "└── ", name)
            branch_indent = indent * "    "
        else
            print(io, "\n", indent, "├── ", name)
            branch_indent = indent * "│   "
        end
        if branch isa Union{NamedTuple, Tuple} && !isempty(branch)
            print_branches(io, branch, branch_indent)
        elseif branch isa NamedTuple
            print(io, ": (;)")
        elseif branch isa Tuple
            print(io, ": ()")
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
Oceananigans.Simulations.reset_clock!(component)             = reset!(component.clock)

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

"""
$(TYPEDSIGNATURES)

The default clock of a model of `components`: in the time type of the clock of a `Simulation` atmosphere, which its grid
fixes (`Float64` otherwise, since `adopt_clock` coerces a prescribed component's clock), at the time of the first
`Simulation` among `components` (zero when there is none), since a `Simulation`'s state is at its clock's time. On
`ReactantState` the clock of a `Simulation` atmosphere is a device clock in every field, as `Clock(grid)` is, so a
compiled step can advance it.
"""
function default_earth_system_clock(components::NamedTuple)
    atmosphere = get(components, :atmosphere, nothing)
    if atmosphere isa Simulation
        clock = zero(component_model(atmosphere).clock)
    else
        clock = Clock{Float64}(time = 0)
    end

    for component in components
        if component isa Simulation
            # Assigned only on a difference, so that a device clock's time is not aliased to the simulation's.
            if component.model.clock.time != clock.time
                clock.time = component.model.clock.time
            end
            return clock
        end
    end

    return clock
end

#####
##### Construction
#####

"""
$(SIGNATURES)

An Earth system model of `components`, a `NamedTuple` whose keys are the roles of `earth_system_partners`, such as
`(; atmosphere, radiation, sea_ice, ocean)`; a component given as `nothing` is absent. The components couple as
`earth_system_partners` declares, each coupling by the `default_formulation` of its partners. `couplings` replaces
formulations by the coupling's name: a formulation replaces the default (`(; atmosphere_ocean = AtmosphereSurfaceFluxes(...))`),
a `NamedTuple` of its fields replaces those fields of the default (`(; sea_ice_ocean = (; drag_reference_depth = 6))`).
"""
function EarthSystemModel(components::NamedTuple; couplings = NamedTuple(), clock = default_earth_system_clock(components))
    
    #####
    ##### The couplings between the components, what each presents and the grid it presents on
    #####

    present_components = NamedTuple()
    for name in keys(components)
        if !isnothing(components[name])
            remove_default_stop_callbacks!(components[name])
            present_components = merge(present_components, (; name => adopt_clock(components[name], clock)))
        end
    end

    names     = keys(present_components)
    presented = map(surface_state, present_components)

    formulations, partners, parents = discover_couplings(present_components, couplings)

    # A component presents its surface state and what the couplings acting on it derive from it.
    states = NamedTuple()
    for name in names
        derived = ()
        for (coupling, roles) in pairs(partners)
            if roles.lower === (name,)
                derived = (derived..., derived_state(formulations[coupling], present_components[name]))
            end
        end
        states  = merge(states, (; name => merge_distinct(presented[name], derived...)))
    end

    # A component's grid is the grid of its first value with a location.
    grids = NamedTuple()
    for name in names
        for value in states[name]
            if value isa AbstractArray && !(value isa AbstractField{Nothing, Nothing, Nothing})
                grids = merge(grids, (; name => value.grid))
                break
            end
        end
    end

    surfaces = ()
    for roles in earth_system_partners
        surface = only(roles.lower)
        if haskey(present_components, surface) && !(surface in surfaces)
            haskey(states[surface], :area_fraction) || throw(ArgumentError("the $surface presents no area_fraction"))
            surfaces = (surfaces..., surface)
        end
    end

    for (surface, parent) in pairs(parents)
        grids[surface] == grids[parent] || throw(ArgumentError("$surface and the $parent it lies on must share a grid"))
    end

    #####
    ##### The exchange grid of the participants (the receivers, and the surfaces a coupling computes fluxes over), and
    ##### every component's values on it
    #####

    declared     = map(boundaries, present_components)
    computed_over = ()
    for (coupling, roles) in pairs(partners)
        if !isempty(interface_outputs(formulations[coupling]))
            computed_over = (computed_over..., only(roles.lower))
        end
    end

    participants = ()
    for name in names
        if name in computed_over || !isempty(declared[name])
            participants = (participants..., name)
        end
    end

    grid, regridders = exchange_grid(Tuple(grids[name] for name in participants))
    regridders       = NamedTuple{participants}(regridders)

    values = NamedTuple()
    for name in names
        sharing = nothing
        for participant in participants
            if grids[participant] == grids[name]
                sharing = participant
            end
        end

        if grids[name] == grid # A component on the exchange grid's own grid: its values are read in place
            interpolation_indices = nothing

        elseif !isnothing(sharing) # A component on a participant's grid: each piece takes the value of the participant's cell it lies in
            interpolation_indices = regridders[sharing].interpolation_indices

        else # A component on a grid no participant has: its values are interpolated bilinearly at each cell of the exchange grid
            interpolation_indices = fractional_indices(grid, grids[name])
        end

        values = merge(values, (; name => component_values(states[name], grids[name], grid, interpolation_indices)))
        interpolate_values!(values[name], grid)
    end

    fractions = NamedTuple()
    for surface in surfaces
        fractions = merge(fractions, (; surface => values[surface].area_fraction))
    end

    # The ocean's fraction is exact: the land covers what the ocean leaves.
    if haskey(fractions, :ocean) && haskey(fractions, :land)
        fractions = merge(fractions, (; land = min(fractions.land, 1 - fractions.ocean)))
    end

    # Where the atmosphere receives, the surfaces it exchanges fluxes with tile the cell.
    if haskey(declared, :atmosphere) && !isempty(declared.atmosphere)
        tiling = ()
        for (coupling, roles) in pairs(partners)
            surface          = only(roles.lower)
            under_atmosphere = :atmosphere in roles.upper
            lies_on_nothing  = !haskey(parents, surface)
            computes_fluxes  = !isempty(interface_outputs(formulations[coupling]))
            if under_atmosphere && lies_on_nothing && computes_fluxes
                tiling = (tiling..., fractions[surface])
            end
        end
        coverage = Field{Center, Center, Nothing}(grid)
        set!(coverage, reduce(+, tiling))
        covered = minimum(interior(coverage))
        covered > 1 - 1e-6 || throw(ArgumentError("the surfaces under the atmosphere cover only $covered of a cell"))
    end

    #####
    ##### The couplings: active where the surface their lower partner lies within is present, with a field for each
    ##### output, and the area each acts on (a coupling between two surfaces the whole lower surface, an atmosphere
    ##### coupling the part no other surface lies on)
    #####

    whole_areas    = NamedTuple{surfaces}(Tuple(whole_area(surface, parents, fractions) for surface in surfaces))
    active_cells   = NamedTuple()
    fluxes         = NamedTuple()
    coupling_areas = NamedTuple()

    for name in keys(partners)
        formulation = formulations[name]
        roles       = partners[name]
        lower       = only(roles.lower)
        outputs     = interface_outputs(formulation)
        validate_formulation(formulation, partner_values(roles, values, formulation), grid)

        lying_fractions = ()
        for (surface, parent) in pairs(parents)
            if parent === lower
                lying_fractions = (lying_fractions..., fractions[surface])
            end
        end
        if first(roles.upper) in surfaces || isempty(lying_fractions)
            acting_area = whole_areas[lower]
        else
            acting_area = (whole_areas[lower]..., 1 - reduce(+, lying_fractions))
        end

        is_present = Field{Center, Center, Nothing}(grid, Bool)
        launch!(architecture(grid), grid, surface_kernel_parameters(grid), _label_present_cells!, is_present, first(whole_areas[lower]), grid)
        cells, _   = labeled_indices(grid, view(is_present.data, :, :, 1), (true,))

        active_cells   = merge(active_cells, (; name => cells))
        fluxes         = merge(fluxes, (; name => NamedTuple{outputs}(Tuple(Field(cell_centers, grid) for output in outputs))))
        coupling_areas = merge(coupling_areas, (; name => acting_area))
    end

    exchange        = (; grid, values, fluxes)
    model_couplings = map(Coupling, formulations, partners, active_cells)

    #####
    ##### What each component receives at its top (from the upper partners of its couplings) and at its bottom (from
    ##### the surface it lies on)
    #####

    received = NamedTuple()
    for receiver in names
        if receiver in surfaces
            top = ()
            for roles in partners
                if roles.lower === (receiver,)
                    top = (top..., roles.upper...)
                end
            end
            bottom = ()
            if haskey(parents, receiver)
                bottom = (parents[receiver],)
            end
            adjacent = (; top, bottom)
            if haskey(parents, receiver)
                receiving_area = whole_areas[parents[receiver]]
            else
                receiving_area = whole_areas[receiver]
            end
        else
            adjacent       = (top = (), bottom = ())
            receiving_area = ()
        end
        if isempty(declared[receiver]) || isnothing(regridders[receiver])
            regridder = nothing
        else
            regridder = regridders[receiver].to_grid
        end
        component  = present_components[receiver]
        boundaries = component_boundaries(receiver, declared[receiver], boundary_sums(component), adjacent, receiving_area,
                                          regridder, grids, states, exchange, model_couplings, coupling_areas)
        received   = merge(received, (; receiver => boundaries))
    end

    model = EarthSystemModel(architecture(grid), clock, present_components, exchange, model_couplings, received)

    # The initial coupling point: no step taken yet, so Δt = 0.
    model.clock.last_Δt = 0
    update_state!(model)

    return model
end

@kernel function _label_present_cells!(is_present, fraction, grid)
    i, j = @index(Global, NTuple)
    @inbounds is_present[i, j, 1] = getvalue(fraction, i, j, 1, grid) > 0
end

"""
The couplings of an Earth system model, by name: the roles of their partners. A coupling exists when the roles its
name joins are present (its first upper partner and its lower one); its other upper partners join it when present.
"""
const earth_system_partners = (atmosphere_ocean   = (upper = (:atmosphere, :radiation), lower = (:ocean,)),
                               atmosphere_sea_ice = (upper = (:atmosphere, :radiation), lower = (:sea_ice,)),
                               atmosphere_land    = (upper = (:atmosphere, :radiation), lower = (:land,)),
                               sea_ice_ocean      = (upper = (:sea_ice,), lower = (:ocean,)),
                               land_ocean         = (upper = (:land,), lower = (:ocean,)))

"""
The surfaces that lie on another, with the surface each lies on.
"""
const earth_system_parents = (; sea_ice = :ocean)

"""
$(SIGNATURES)

The couplings of `components` that `earth_system_partners` declares: by name, the formulation and the partners by role
of each (the surface its lower partner lies on as `base`), and the surface each present surface lies on. A formulation
of `overrides` replaces the default by the coupling's name, a `NamedTuple` replaces fields of it.
"""
function discover_couplings(components, overrides)
    roles_of_the_table = ()
    for roles in earth_system_partners
        roles_of_the_table = (roles_of_the_table..., roles.upper..., roles.lower...)
    end
    for name in keys(components)
        name in roles_of_the_table || throw(ArgumentError("$name is not a role of an Earth system model"))
    end

    parents = NamedTuple()
    for (surface, parent) in pairs(earth_system_parents)
        if haskey(components, surface)
            haskey(components, parent) || throw(ArgumentError("the $surface lies on the $parent, which is absent"))
            parents = merge(parents, (; surface => parent))
        end
    end

    formulations = NamedTuple()
    partners     = NamedTuple()
    for (name, roles) in pairs(earth_system_partners)
        lower = only(roles.lower)
        if haskey(components, first(roles.upper)) && haskey(components, lower)
            upper_components = ()
            upper            = ()
            for role in roles.upper
                upper_components = (upper_components..., get(components, role, nothing))
                if haskey(components, role)
                    upper = (upper..., role)
                end
            end

            if haskey(overrides, name) && !(overrides[name] isa NamedTuple)
                formulation = overrides[name]
            else
                formulation = default_formulation(upper_components..., components[lower])
                if isnothing(formulation)
                    throw(ArgumentError("no `default_formulation` couples $(roles.upper) with the $lower, and `couplings` has no $name"))
                end
                if haskey(overrides, name)
                    formulation = setproperties(formulation, overrides[name])
                end
            end

            present = (upper = upper, lower = (lower,))
            if haskey(parents, lower)
                present = merge(present, (; base = (parents[lower],)))
            end
            formulations = merge(formulations, (; name => formulation))
            partners     = merge(partners, (; name => present))
        end
    end

    for name in keys(overrides)
        haskey(partners, name) || throw(ArgumentError("the components make no coupling named $name, only $(keys(partners))"))
    end

    coupled = ()
    for roles in partners
        coupled = (coupled..., roles.upper..., roles.lower...)
    end
    if length(components) > 1
        for name in keys(components)
            name in coupled || throw(ArgumentError("the $name couples with nothing"))
        end
    end

    return formulations, partners, parents
end

function merge_distinct(first_values, other_values...)
    merged = first_values
    for values in other_values
        common = intersect(keys(merged), keys(values))
        isempty(common) || throw(ArgumentError("$(Tuple(common)) is presented twice"))
        merged = merge(merged, values)
    end
    return merged
end

merge_distinct() = NamedTuple()

#####
##### Area fractions on the exchange grid
#####

# The fractions from the cell down to `surface`: of the cell, then of each surface on the way.
function whole_area(surface, parents, fractions)
    if haskey(parents, surface)
        return (whole_area(parents[surface], parents, fractions)..., fractions[surface])
    else
        return (fractions[surface],)
    end
end

#####
##### Boundaries: what a component receives
#####

"""
$(SIGNATURES)

What `receiver` receives at each side it `declared`, by name: the fluxes of the `couplings` on that side (it is the
lower partner for its top, an upper partner for its bottom), weighted from the area each acts on to the receiver's
`area`, and the values of the components `adjacent` to it there; a name in `sums` receives the sum of its names. The
terms of a name share one location: the cell centers of the exchange grid, or the location at which a component on the
receiver's grid presents the value read in place. When the exchange grid is another grid, the terms on it are summed
there and regridded by `regridder` into a field on the receiver's grid, kept with its terms and weights in
`regridding_state`; vectors are turned to the receiver's directions.
"""
function component_boundaries(receiver, declared, sums, adjacent, area, regridder, grids, states, exchange, couplings,
                              coupling_areas)
    own_grid         = grids[receiver]
    sides            = NamedTuple()
    regridding_state = NamedTuple()

    for side in keys(declared)
        side_couplings = ()
        for (name, coupling) in pairs(couplings)
            if side === :top
                receiving_role = coupling.partners.lower
            else
                receiving_role = coupling.partners.upper
            end
            if receiver in receiving_role
                side_couplings = (side_couplings..., name)
            end
        end

        side_boundaries = NamedTuple()
        regridded       = NamedTuple()
        for name in declared[side]
            fluxes    = ()
            weights   = ()
            same_grid = ()
            for member in get(sums, name, (name,))
                from_couplings = ()
                for coupling in side_couplings
                    if haskey(exchange.fluxes[coupling], member)
                        from_couplings = (from_couplings..., coupling)
                    end
                end

                is_flux = Tuple(member in interface_flux_names(couplings[coupling].formulation) for coupling in from_couplings)
                if length(from_couplings) > 1 && !all(is_flux)
                    throw(ArgumentError("$receiver receives $member, a state, from $(length(from_couplings)) couplings"))
                end

                for (coupling, flux) in zip(from_couplings, is_flux)
                    output    = exchange.fluxes[coupling][member]
                    fractions = coupling_areas[coupling][length(area)+1:end]
                    fluxes    = (fluxes..., output)
                    if flux && !isempty(fractions)
                        weights = (weights..., interpolate_operation(instantiated_location(output), prod(fractions)))
                    else
                        weights = (weights..., 1)
                    end
                end

                for component in adjacent[side]
                    if haskey(states[component], member) && grids[component] == own_grid
                        same_grid = (same_grid..., states[component][member])
                    elseif haskey(states[component], member)
                        fluxes  = (fluxes..., exchange.values[component][member])
                        weights = (weights..., 1)
                    end
                end
            end

            if isnothing(regridder) # The receiver is on the exchange grid: its terms are summed in place
                terms = ()
                for (flux, weight) in zip(fluxes, weights)
                    terms = (terms..., flux * weight)
                end
                terms = (terms..., same_grid...)

            elseif isempty(fluxes) # Every term is on the receiver's grid
                terms = same_grid

            else # The terms on the exchange grid are summed there and regridded into a field on the receiver's grid
                field     = Field(cell_centers, own_grid)
                regridded = merge(regridded, (; name => (field, fluxes, weights)))
                terms     = (field, same_grid...)
            end

            for term in terms
                if location(term) != location(first(terms))
                    throw(ArgumentError("$receiver receives the terms of $name at more than one location"))
                end
            end

            if isempty(terms)
                boundary = ZeroField()
            else
                boundary = reduce(+, terms)
            end
            side_boundaries = merge(side_boundaries, (; name => boundary))
        end

        for (name, entry) in pairs(regridded)
            if haskey(vector_pairs, name) # The x component of a vector, regridded with its y component
                x_field, x_fluxes, x_weights = entry
                y_field, y_fluxes, y_weights = regridded[vector_pairs[name]]
                vector           = ((x_field, y_field), (x_fluxes, y_fluxes), (x_weights, y_weights))
                regridding_state = merge(regridding_state, (; name => vector))

            elseif !(name in vector_pairs) # A scalar
                regridding_state = merge(regridding_state, (; name => entry))
            end
        end

        sides = merge(sides, (; side => side_boundaries))
    end

    if isnothing(regridder)
        flux_sum = nothing
    else
        flux_sum = Field(cell_centers, exchange.grid)
    end

    return merge(sides, (; regridder, regridding_state, flux_sum))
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
function Oceananigans.Diagnostics.default_nan_checker(model::EarthSystemModel)
    watched = NamedTuple()
    for (name, outputs) in pairs(model.exchange.fluxes)
        if !isempty(outputs)
            watched = merge(watched, (; name => first(outputs)))
        end
    end
    if isempty(watched)
        return nothing
    else
        return NaNChecker(watched)
    end
end
