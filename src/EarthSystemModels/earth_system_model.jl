#####
##### The Earth system model: its components, their exchange, the couplings between them and their boundaries
#####

mutable struct EarthSystemModel{A, C, P, X, K, B} <: AbstractModel{Nothing, A}
    architecture :: A
    clock        :: C
    components   :: P   # NamedTuple of components
    exchange     :: X   # (; grid, regridders, values, fluxes): the exchange grid, each component's regridder from it, each
                        # component's values and each coupling's outputs on it
    couplings    :: K   # NamedTuple of `Coupling`s
    boundaries   :: B   # per component, what it receives on its own grid, by origin like the exchange
    interface_state_is_set :: Bool # whether the prognostic interface state was set or restored
end

Base.summary(model::EarthSystemModel) = string("EarthSystemModel{", nameof(typeof(architecture(model))), "}",
                                               "(time = ", prettytime(model.clock.time), ", iteration = ", model.clock.iteration, ")")

function Base.show(io::IO, model::EarthSystemModel)
    values = NamedTuple()
    for (name, component_values) in pairs(model.exchange.values)
        names = ()
        for value_name in keys(component_values)
            if value_name !== :interpolation_indices && value_name !== :interpolation_state
                names = (names..., value_name)
            end
        end
        values = merge(values, (; name => join(names, ", ")))
    end

    fluxes = NamedTuple()
    for (name, outputs) in pairs(model.exchange.fluxes)
        fluxes = merge(fluxes, (; name => join(keys(outputs), ", ")))
    end

    regridders = NamedTuple()
    for (name, regridder) in pairs(model.exchange.regridders)
        if isnothing(regridder)
            regridders = merge(regridders, (; name => "nothing"))
        else
            regridders = merge(regridders, (; name => "from the exchange grid to its grid"))
        end
    end

    boundaries = NamedTuple()
    for (name, component_boundaries) in pairs(model.boundaries)
        listed_origins = NamedTuple()
        for (origin, fields) in pairs(component_boundaries)
            reached   = ()
            unreached = ()
            for (field_name, boundary) in pairs(fields)
                if boundary isa ZeroField
                    unreached = (unreached..., field_name)
                else
                    reached = (reached..., field_name)
                end
            end
            if isempty(reached) # Its coupling or component is absent
                listed = "nothing reaches"
            elseif isempty(unreached) # Everything it reads reaches it
                listed = join(reached, ", ")
            else # Some of its names reach it
                listed = string(join(reached, ", "), "; nothing reaches ", join(unreached, ", "))
            end
            listed_origins = merge(listed_origins, (; origin => listed))
        end
        boundaries = merge(boundaries, (; name => listed_origins))
    end

    print(io, summary(model))
    print_branches(io, (components = map(component_model, model.components),
                        exchange   = (grid = model.exchange.grid, regridders, values, fluxes),
                        couplings  = model.couplings,
                        boundaries), "")
    return nothing
end

# Each entry of `tree` on a branch of its own: a `NamedTuple` or a tuple as the branches below it, a number or a string as
# itself, anything else by its summary.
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
        elseif branch isa Union{Number, AbstractString}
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
    model.interface_state_is_set = false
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
`(; atmosphere, sea_ice, ocean)`; an absent component is left out. The components couple as
`earth_system_partners` declares, each coupling by the `default_formulation` of its partners. `couplings` replaces
formulations by the coupling's name: a formulation replaces the default (`(; atmosphere_ocean = AtmosphereSurfaceFluxes(...))`),
a `NamedTuple` of its fields replaces those fields of the default (`(; sea_ice_ocean = (; drag_reference_depth = 6))`),
and a field given as a `NamedTuple` replaces only the entries it names (`(; atmosphere_ocean = (; interface_state =
(; specific_humidity)))` keeps the default `temperature`).
"""
function EarthSystemModel(components::NamedTuple; couplings = NamedTuple(), clock = default_earth_system_clock(components))
    
    #####
    ##### The couplings between the components, what each presents and the grid it presents on
    #####

    adopted = NamedTuple()
    for (name, component) in pairs(components)
        remove_default_stop_callbacks!(component)
        adopted = merge(adopted, (; name => adopt_clock(component, clock)))
    end
    components = adopted

    names = keys(components)
    formulations, partners, parents = discover_couplings(components, couplings)
    states = map(surface_state, components) # All the values the coupler needs from the components 
    for (coupling, roles) in pairs(partners)
        lower   = only(roles.lower)
        derived = derived_state(formulations[coupling], components[lower])
        states  = merge(states, (; lower => merge_distinct(states[lower], derived)))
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
        if haskey(components, surface) && !(surface in surfaces)
            haskey(states[surface], :area_fraction) || throw(ArgumentError("the $surface presents no area_fraction"))
            surfaces = (surfaces..., surface)
        end
    end

    for (surface, parent) in pairs(parents)
        same_horizontal_cells(grids[surface], grids[parent]) ||
            throw(ArgumentError("$surface and the $parent it lies on must share their horizontal cells"))
    end

    #####
    ##### The exchange grid of the participants (the receivers, and the surfaces a coupling computes fluxes over), and
    ##### every component's values on it
    #####

    declared = map(boundaries, components)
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

    values               = NamedTuple()
    component_regridders = NamedTuple()
    for name in names
        sharing = nothing
        for participant in participants
            if same_horizontal_cells(grids[participant], grids[name])
                sharing = participant
            end
        end

        if same_horizontal_cells(grids[name], grid) # A component on the exchange grid's cells: its values are read in place
            interpolation_indices = nothing
            regridder             = nothing

        elseif !isnothing(sharing) # A component on a participant's grid: each piece takes the value of the participant's cell it lies in
            interpolation_indices = regridders[sharing].interpolation_indices
            regridder             = regridders[sharing].to_grid

        else # A component on a grid no participant has: its values are interpolated bilinearly at each cell of the exchange grid
            interpolation_indices = fractional_indices(grid, grids[name])
            regridder             = nothing
        end

        values               = merge(values, (; name => component_values(states[name], grids[name], grid, interpolation_indices)))
        component_regridders = merge(component_regridders, (; name => regridder))
        interpolate_values!(values[name], grid)
    end

    # Read on the exchange grid, the fractions of surfaces on different grids of the exchange grid's cells combine.
    fractions = NamedTuple()
    for surface in surfaces
        ℵ         = KernelFunctionOperation{Center, Center, Nothing}(exchange_fraction, grid, values[surface].area_fraction)
        fractions = merge(fractions, (; surface => ℵ))
    end

    # The ocean's fraction is exact: the land covers what the ocean leaves.
    if haskey(fractions, :ocean) && haskey(fractions, :land)
        fractions = merge(fractions, (; land = min(fractions.land, 1 - fractions.ocean)))
    end

    # Where the atmosphere receives, the surfaces it exchanges fluxes with tile the cell, and each radiates where it
    # receives their radiation.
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

            receives_radiation = haskey(declared.atmosphere, coupling) && :absorbed_longwave in declared.atmosphere[coupling]
            if receives_radiation && !radiates(formulations[coupling])
                throw(ArgumentError("the $surface has no radiative properties, which the atmosphere's radiation needs"))
            end
        end
        coverage = Field{Center, Center, Nothing}(grid)
        set!(coverage, reduce(+, tiling))
        covered = minimum(interior(coverage))
        covered > 1 - 1e-6 || throw(ArgumentError("the surfaces under the atmosphere cover only $covered of a cell"))
    end

    #####
    ##### The couplings: active where the surface their lower partner lies within is present, with a field for each
    ##### output, and the fraction of each piece they act on (a coupling between two surfaces the whole lower surface, an
    ##### atmosphere coupling the part no other surface lies on)
    #####

    active_cells   = NamedTuple()
    fluxes         = NamedTuple()
    area_fractions = NamedTuple()

    for name in keys(partners)
        formulation = formulations[name]
        roles       = partners[name]
        lower       = only(roles.lower)
        outputs     = interface_outputs(formulation)
        validate_formulation(formulation, partner_values(roles, values, formulation), grid)

        area_fraction = fractions[lower]
        if haskey(parents, lower)
            area_fraction = fractions[parents[lower]] * area_fraction
        end

        lying_fractions = ()
        for (surface, parent) in pairs(parents)
            if parent === lower
                lying_fractions = (lying_fractions..., fractions[surface])
            end
        end
        if !(first(roles.upper) in surfaces) && !isempty(lying_fractions)
            area_fraction = area_fraction * (1 - reduce(+, lying_fractions))
        end

        is_present = Field{Center, Center, Nothing}(grid, Bool)
        launch!(architecture(grid), grid, surface_kernel_parameters(grid), _label_present_cells!, is_present,
                fractions[get(parents, lower, lower)], grid)
        cells, _   = labeled_indices(grid, view(is_present.data, :, :, 1), (true,))

        active_cells   = merge(active_cells, (; name => cells))
        fluxes         = merge(fluxes, (; name => NamedTuple{outputs}(Tuple(Field(cell_centers, grid) for output in outputs))))
        area_fractions = merge(area_fractions, (; name => area_fraction))
    end

    exchange        = (; grid, regridders = component_regridders, values, fluxes)
    model_couplings = map(Coupling, formulations, partners, active_cells, area_fractions)

    #####
    ##### What each component receives, by origin like the exchange: the outputs of a coupling, the values of a component
    #####

    exchanged = merge(fluxes, values)
    received  = NamedTuple()
    for receiver in names
        receiver_boundaries = NamedTuple()
        for (origin, field_names) in pairs(declared[receiver])
            fields = NamedTuple()
            for field_name in field_names
                if !haskey(exchanged, origin) || !haskey(exchanged[origin], field_name) # Its coupling or component is absent
                    boundary = ZeroField()

                elseif haskey(grids, origin) && same_horizontal_cells(grids[origin], grids[receiver]) # A value of a component on the receiver's cells
                    boundary = states[origin][field_name]

                elseif isnothing(component_regridders[receiver]) # The receiver is on the exchange grid
                    boundary = exchanged[origin][field_name]

                else # Regridded from the exchange grid at every coupling point
                    boundary = Field(cell_centers, grids[receiver])
                end
                fields = merge(fields, (; field_name => boundary))
            end
            receiver_boundaries = merge(receiver_boundaries, (; origin => fields))
        end
        received = merge(received, (; receiver => receiver_boundaries))
    end

    model = EarthSystemModel(architecture(grid), clock, components, exchange, model_couplings, received, false)

    reconcile_state!(model)

    return model
end

@inline exchange_fraction(i, j, k, grid, ℵ) = getvalue(ℵ, i, j, k, grid)

@kernel function _label_present_cells!(is_present, fraction, grid)
    i, j = @index(Global, NTuple)
    @inbounds is_present[i, j, 1] = getvalue(fraction, i, j, 1, grid) > 0
end

"""
The couplings of an Earth system model, by name: the roles of their partners. A coupling exists when both its partners
are present.
"""
const earth_system_partners = (atmosphere_ocean   = (upper = (:atmosphere,), lower = (:ocean,)),
                               atmosphere_sea_ice = (upper = (:atmosphere,), lower = (:sea_ice,)),
                               atmosphere_land    = (upper = (:atmosphere,), lower = (:land,)),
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
of `overrides` replaces the default by the coupling's name, a `NamedTuple` replaces the fields it names, and a field
given as a `NamedTuple` keeps the entries of the default it does not name.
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
        upper = only(roles.upper)
        lower = only(roles.lower)
        if haskey(components, upper) && haskey(components, lower)
            if haskey(overrides, name) && !(overrides[name] isa NamedTuple)
                formulation = overrides[name]
            else
                formulation = default_formulation(Val(name), components[upper], components[lower])
                if isnothing(formulation)
                    throw(ArgumentError("no `default_formulation` couples the $upper with the $lower, and `couplings` has no $name"))
                end
                if haskey(overrides, name)
                    for (field, value) in pairs(overrides[name])
                        if value isa NamedTuple
                            value = setproperties(getproperty(formulation, field), value)
                        end
                        formulation = setproperties(formulation, (; field => value))
                    end
                end
            end

            present = (upper = roles.upper, lower = roles.lower)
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

function merge_distinct(first_values, second_values)
    common = intersect(keys(first_values), keys(second_values))
    isempty(common) || throw(ArgumentError("$(Tuple(common)) is presented twice"))
    return merge(first_values, second_values)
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
    model.interface_state_is_set = true

    # The coupling point of the restored fluxes, which are not computed again.
    foreach_name(model.components) do _, name
        compute_values!(model, name)
    end

    foreach_name(model.components) do _, name
        compute_boundaries!(model, name)
    end

    foreach_name(model.components) do _, name
        apply_boundaries!(model, name)
    end

    return model
end

Oceananigans.restore_prognostic_state!(model::EarthSystemModel, ::Nothing) = model

#####
##### Setting the prognostic interface state
#####

"""
$(SIGNATURES)

Set the prognostic interface state of the couplings that have one, by coupling name, e.g.
`set!(model; atmosphere_land = (; T = 288, q = 0.01))`: `T` and `q` (the canopy-air node) for a `CanopyInterface` with a
`canopy_air_depth`, `T` for an `EnergyBalanceTemperature` with a `heat_capacity`, and one entry per tile for a
`TiledLandInterface`, `(; vegetated = (; T, q), bare = (; T))`. Every prognostic variable of every such coupling is
given, and nothing else. Each value is anything `Oceananigans.set!` accepts. The set state replaces the massless initial
state, and the fluxes follow it at the next `update_state!`.
"""
function Oceananigans.set!(model::EarthSystemModel; interface_states...)
    prognostic = NamedTuple(name => prognostic_state_names(coupling.formulation)
                            for (name, coupling) in pairs(model.couplings)
                            if !isempty(prognostic_state_names(coupling.formulation)))

    issetequal(keys(interface_states), keys(prognostic)) ||
        throw(ArgumentError("the couplings with prognostic interface state are $(keys(prognostic)); got $(Tuple(keys(interface_states)))"))

    for name in keys(prognostic)
        set_interface_state!(model.exchange.fluxes[name], prognostic[name], interface_states[name])
    end

    model.interface_state_is_set = true

    return model
end

function set_interface_state!(fields, names::NamedTuple, values::NamedTuple)
    issetequal(keys(values), keys(names)) ||
        throw(ArgumentError("the prognostic interface state is $(keys(names)); got $(Tuple(keys(values)))"))

    for key in keys(names)
        set_interface_state!(fields, names[key], values[key])
    end

    return nothing
end

# The couplings compute on the halo ring of their active cells too.
function set_interface_state!(fields, name::Symbol, value)
    set!(fields[name], value)
    fill_halo_regions!(fields[name])
    return nothing
end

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
