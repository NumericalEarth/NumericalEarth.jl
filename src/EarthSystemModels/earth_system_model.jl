#####
##### The Earth system model: its components, the interfaces between them, and the exchanger that moves data between grids
#####

mutable struct EarthSystemModel{Arch, C, A, L, R, I, O, F, X} <: AbstractModel{Nothing, Arch}
    architecture :: Arch
    clock        :: C
    atmosphere   :: A
    land         :: L
    rivers       :: R
    sea_ice      :: I
    ocean        :: O
    interfaces   :: F   # `ComponentInterfaces`
    exchanger    :: X   # (; regridders, values, boundaries): per component, its regridder from the interfaces' grid, its
                        # values on that grid, and what it receives on its own grid, by origin (an interface or a component)
end

"""
$(SIGNATURES)

The components of `model` that are present, by role.
"""
components(model::EarthSystemModel) = filter(!isnothing, (; model.atmosphere, model.land, model.rivers, model.sea_ice, model.ocean))

"""
$(SIGNATURES)

The interfaces of `model` that are present, by name.
"""
interfaces(model::EarthSystemModel) = filter(!isnothing, (; model.interfaces.atmosphere_ocean, model.interfaces.atmosphere_sea_ice,
                                                            model.interfaces.atmosphere_land, model.interfaces.sea_ice_ocean))

Base.summary(model::EarthSystemModel) = string("EarthSystemModel{", nameof(typeof(architecture(model))), "}",
                                               "(time = ", prettytime(model.clock.time), ", iteration = ", model.clock.iteration, ")")

function Base.show(io::IO, model::EarthSystemModel)
    values = NamedTuple()
    for (name, component_values) in pairs(model.exchanger.values)
        names = ()
        for value_name in keys(component_values)
            if value_name !== :interpolation_indices && value_name !== :interpolation_state
                names = (names..., value_name)
            end
        end
        values = merge(values, (; name => join(names, ", ")))
    end

    interface_branches = NamedTuple()
    for (name, interface) in pairs(interfaces(model))
        branches           = (grid = interface.grid, formulation = interface.formulation, partners = string(interface.partners),
                              active_cells = length(interface.active_cells), state = join(keys(interface.state), ", "))
        interface_branches = merge(interface_branches, (; name => branches))
    end

    regridders = NamedTuple()
    for (name, regridder) in pairs(model.exchanger.regridders)
        if isnothing(regridder)
            regridders = merge(regridders, (; name => "nothing"))
        else
            regridders = merge(regridders, (; name => "from the interfaces' grid to its grid"))
        end
    end

    boundaries = NamedTuple()
    for (name, component_boundaries) in pairs(model.exchanger.boundaries)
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
            if isempty(reached) # Its interface or component is absent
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
    print_branches(io, (; map(component_model, components(model))...,
                        interfaces = interface_branches,
                        exchanger  = (; regridders, values, boundaries)), "")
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

# The float type of the interfaces' grid; a model without interfaces has one component, and computes on its grid.
Base.eltype(model::EarthSystemModel) = isempty(interfaces(model)) ? eltype(Oceananigans.Grids.grid(only(components(model)))) :
                                                                   eltype(first(interfaces(model)).grid)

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
    for component in components(model)
        reset_clock!(component)
    end

    # The prognostic state of the interfaces is kept, as the state of every component is.
    for interface in interfaces(model)
        interface.initialized = true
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

An Earth system model of the components `atmosphere`, `land`, `rivers`, `sea_ice` and `ocean`, each `nothing` when
absent, such as `EarthSystemModel(; atmosphere, sea_ice, ocean)`. The components meet at the interfaces
`earth_system_partners` declares, each computed by the `default_formulation` of its partners. `interfaces` replaces
formulations by the interface's name: a formulation replaces the default (`(; atmosphere_ocean = AtmosphereSurfaceFluxes(...))`),
a `NamedTuple` of its fields replaces those fields of the default (`(; sea_ice_ocean = (; drag_reference_depth = 6))`),
and a field given as a `NamedTuple` replaces only the entries it names (`(; atmosphere_ocean = (; interface_state =
(; specific_humidity)))` keeps the default `temperature`).
"""
function EarthSystemModel(; atmosphere = nothing, land = nothing, rivers = nothing, sea_ice = nothing, ocean = nothing,
                          interfaces = NamedTuple(),
                          clock = default_earth_system_clock((; atmosphere, land, rivers, sea_ice, ocean)))

    #####
    ##### The interfaces between the components, what each presents and the grid it presents on
    #####

    adopted = NamedTuple()
    for (name, component) in pairs(filter(!isnothing, (; atmosphere, land, rivers, sea_ice, ocean)))
        remove_default_stop_callbacks!(component)
        adopted = merge(adopted, (; name => adopt_clock(component, clock)))
    end
    components = adopted

    names = keys(components)
    formulations, partners, parents = discover_interfaces(components, interfaces)
    states = map(surface_state, components) # All the values the coupler needs from the components 
    for (interface, roles) in pairs(partners)
        lower   = only(roles.lower)
        derived = derived_state(formulations[interface], components[lower])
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
    ##### The exchange grid of the participants (the receivers, and the surfaces an interface computes fluxes over), and
    ##### every component's values on it
    #####

    declared = map(boundaries, components)
    computed_over = ()
    for (interface, roles) in pairs(partners)
        if !isempty(interface_outputs(formulations[interface]))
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
        interpolate_values!(values[name])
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
        for (interface, roles) in pairs(partners)
            surface          = only(roles.lower)
            under_atmosphere = :atmosphere in roles.upper
            lies_on_nothing  = !haskey(parents, surface)
            computes_fluxes  = !isempty(interface_outputs(formulations[interface]))
            if under_atmosphere && lies_on_nothing && computes_fluxes
                tiling = (tiling..., fractions[surface])
            end

            receives_radiation = haskey(declared.atmosphere, interface) && :absorbed_longwave in declared.atmosphere[interface]
            if receives_radiation && !radiates(formulations[interface])
                throw(ArgumentError("the $surface has no radiative properties, which the atmosphere's radiation needs"))
            end
        end
        coverage = Field{Center, Center, Nothing}(grid)
        set!(coverage, reduce(+, tiling))
        covered = minimum(interior(coverage))
        covered > 1 - 1e-6 || throw(ArgumentError("the surfaces under the atmosphere cover only $covered of a cell"))
    end

    #####
    ##### The interfaces: active where the surface their lower partner lies within is present, with a field for each
    ##### output, and the fraction of each piece they act on (an interface between two surfaces the whole lower surface,
    ##### an atmosphere interface the part no other surface lies on)
    #####

    model_interfaces = NamedTuple()

    for name in keys(partners)
        formulation = formulations[name]
        roles       = partners[name]
        lower       = only(roles.lower)
        outputs     = interface_outputs(formulation)
        inputs      = partner_values(roles, values, formulation)
        validate_formulation(formulation, inputs, grid)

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

        state     = NamedTuple{outputs}(Tuple(Field(cell_centers, grid) for output in outputs))
        interface = ComponentInterface(grid, formulation, roles, cells, area_fraction, inputs, state, clock)

        model_interfaces = merge(model_interfaces, (; name => interface))
    end

    #####
    ##### What each component receives, by origin: the outputs of an interface, the values of a component
    #####

    exchanged = values
    for (name, interface) in pairs(model_interfaces)
        exchanged = merge(exchanged, (; name => interface.state))
    end

    received  = NamedTuple()
    for receiver in names
        receiver_boundaries = NamedTuple()
        for (origin, field_names) in pairs(declared[receiver])
            fields = NamedTuple()
            for field_name in field_names
                if !haskey(exchanged, origin) || !haskey(exchanged[origin], field_name) # Its interface or component is absent
                    boundary = ZeroField(eltype(grid))

                elseif haskey(grids, origin) && same_horizontal_cells(grids[origin], grids[receiver]) # A value of a component on the receiver's cells
                    boundary = states[origin][field_name]

                elseif isnothing(component_regridders[receiver]) # The receiver is on the exchange grid
                    boundary = exchanged[origin][field_name]

                else # Regridded from the exchange grid at every coupling point
                    boundary = Field(cell_centers, grids[receiver], eltype(grid))
                end
                fields = merge(fields, (; field_name => boundary))
            end
            receiver_boundaries = merge(receiver_boundaries, (; origin => fields))
        end
        received = merge(received, (; receiver => receiver_boundaries))
    end

    present = ComponentInterfaces(get(model_interfaces, :atmosphere_ocean,   nothing), 
                                  get(model_interfaces, :atmosphere_sea_ice, nothing),
                                  get(model_interfaces, :atmosphere_land,    nothing), 
                                  get(model_interfaces, :sea_ice_ocean,      nothing))
    
    exchanger = (; regridders = component_regridders, values, boundaries = received)

    model = EarthSystemModel(architecture(grid), 
                             clock, 
                             get(components, :atmosphere, nothing), 
                             get(components, :land, nothing),
                             get(components, :rivers, nothing), 
                             get(components, :sea_ice, nothing), 
                             get(components, :ocean, nothing),
                             present, 
                             exchanger)

    reconcile_state!(model)

    return model
end

@inline exchange_fraction(i, j, k, grid, ℵ) = getvalue(ℵ, i, j, k, grid)

@kernel function _label_present_cells!(is_present, fraction, grid)
    i, j = @index(Global, NTuple)
    Nx, Ny, _ = size(grid)
    # Halo filling past a bounded edge writes the first halo cell across the edge, and not the corners
    in_x_extended_interior = (i ≥ 0) & (i ≤ Nx + 1) & (j ≥ 1) & (j ≤ Ny)
    in_y_extended_interior = (i ≥ 1) & (i ≤ Nx) & (j ≥ 0) & (j ≤ Ny + 1)
    in_extended_interior   = in_x_extended_interior | in_y_extended_interior
    @inbounds is_present[i, j, 1] = in_extended_interior & (getvalue(fraction, i, j, 1, grid) > 0)
end

"""
The interfaces of an Earth system model, by name: the roles of their partners. An interface exists when both its
partners are present.
"""
const earth_system_partners = (atmosphere_ocean   = (upper = (:atmosphere,), lower = (:ocean,)),
                               atmosphere_sea_ice = (upper = (:atmosphere,), lower = (:sea_ice,)),
                               atmosphere_land    = (upper = (:atmosphere,), lower = (:land,)),
                               sea_ice_ocean      = (upper = (:sea_ice,),    lower = (:ocean,)))

"""
The surfaces that lie on another, with the surface each lies on.
"""
const earth_system_parents = (; sea_ice = :ocean)

"""
$(SIGNATURES)

The interfaces of `components` that `earth_system_partners` declares: by name, the formulation and the partners by role
of each (the surface its lower partner lies on as `base`), and the surface each present surface lies on. A formulation
of `overrides` replaces the default by the interface's name, a `NamedTuple` replaces the fields it names, and a field
given as a `NamedTuple` keeps the entries of the default it does not name.
"""
function discover_interfaces(components, overrides)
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
                    throw(ArgumentError("no `default_formulation` couples the $upper with the $lower, and `interfaces` has no $name"))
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
        haskey(partners, name) || throw(ArgumentError("the components make no interface named $name, only $(keys(partners))"))
    end

    coupled = ()
    for roles in partners
        coupled = (coupled..., roles.upper..., roles.lower...)
    end
    for (name, component) in pairs(components)
        for origin in keys(boundaries(component))
            if haskey(components, origin)
                coupled = (coupled..., name, origin)
            end
        end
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
                                                          components = prognostic_state(components(model)),
                                                          interfaces = prognostic_state(interfaces(model)))

# The coupling point of the restored state.
function Oceananigans.restore_prognostic_state!(model::EarthSystemModel, state)
    restore_prognostic_state!(model.clock, state.clock)
    restore_prognostic_state!(components(model), state.components)
    restore_prognostic_state!(interfaces(model), state.interfaces)
    update_state!(model)
    return model
end

Oceananigans.restore_prognostic_state!(model::EarthSystemModel, ::Nothing) = model

# NaNs show first in the interfaces' state.
function Oceananigans.Diagnostics.default_nan_checker(model::EarthSystemModel)
    watched = NamedTuple()
    for (name, interface) in pairs(interfaces(model))
        if !isempty(interface.state)
            watched = merge(watched, (; name => first(interface.state)))
        end
    end
    if isempty(watched)
        return nothing
    else
        return NaNChecker(watched)
    end
end
