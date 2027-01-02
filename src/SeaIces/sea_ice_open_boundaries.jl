#####
##### Open lateral boundary conditions for the sea ice over a nested ocean, read from the parent's sea ice
#####

using Oceananigans.BoundaryConditions: NormalFlowBoundaryCondition, getbc
using Oceananigans.Fields: set!
using Oceananigans.Grids: AbstractGrid
using Oceananigans.ImmersedBoundaries: underlying_grid
using Oceananigans.Operators: intrinsic_vector
using Oceananigans.OutputReaders: Clamp, FieldTimeSeries
using Oceananigans.Units: Time
using Oceananigans.Utils: TYPEDSIGNATURES

using ..DataWrangling: Metadata, BoundingBox, bracketing_dates, default_download_directory, default_horizontal_padding
using ..Oceans: merge_boundary_conditions, 
                default_tracer_scheme, 
                BoundaryTimeSeries,
                boundary_dimension, 
                boundary_index, 
                boundary_indices, 
                boundary_locations, 
                horizontal_indices,
                normal_velocity_name

@inline zero_nan(x) = ifelse(isnan(x), zero(x), x)
@inline normal_component(::Val{Dim}, vector) where Dim = vector[Dim]

# The parent's sea ice on the boundary row or column of one open side, with open water as no ice
@inline parent_ice_value(s, k, grid, clock, fields, series) = zero_nan(getbc(series, s, 1, grid, clock))

@inline function boundary_ice_velocity(uᵢ, ℵ, uₒ, uᴵ, inward_direction)
    uᵉˣᵗ = ifelse(isnan(uᵢ) | iszero(uᵢ), uₒ, uᵢ)
    uᵒᵘᵗ = ifelse(inward_direction * uᴵ > 0, zero(uᴵ), uᴵ)
    # On inflow the faster of the parent ice and the interior, so that ice enters an ice-free boundary row
    uⁱⁿ  = ifelse(inward_direction * uᴵ > inward_direction * uᵉˣᵗ, uᴵ, uᵉˣᵗ)
    uᵇ   = ifelse(inward_direction * uᵉˣᵗ > 0, uⁱⁿ, uᵒᵘᵗ)
    return ifelse(isnan(ℵ) | iszero(ℵ), uᴵ, uᵇ)
end

# Halo fills without the model fields, as during `set!`, see no interior velocity
@inline interior_ice_velocity(dimension, fields, i, j, grid) = @inbounds normal_component(dimension, (fields.u, fields.v))[i, j, 1]
@inline interior_ice_velocity(dimension, ::Nothing, i, j, grid) = zero(grid)

# The boundary-normal ice velocity: the parent ice enters and the ice leaves through the side, but is not pulled in
@inline function parent_ice_normal_velocity(s, k, grid, clock, fields, p)
    uₑ = getbc(p.eastward_velocity, s, 1, grid, clock)
    vₑ = getbc(p.northward_velocity, s, 1, grid, clock)
    ℵ  = getbc(p.concentration, s, 1, grid, clock)
    uₒ = getbc(p.ocean_velocity, s, p.surface_index, grid, clock)

    i,  j  = boundary_indices(p.concentration, s)
    iᴵ, jᴵ = horizontal_indices(p.dimension, p.interior_face, s)

    uᴵ = interior_ice_velocity(p.dimension, fields, iᴵ, jᴵ, grid)
    uᵢ = normal_component(p.dimension, intrinsic_vector(i, j, 1, grid, uₑ, vₑ))

    return boundary_ice_velocity(uᵢ, ℵ, uₒ, uᴵ, p.inward_direction)
end

"""
$(TYPEDSIGNATURES)

Return the parent's sea ice thickness `h`, concentration `ℵ` and velocities `u` and `v` in `parent_dataset` (e.g.
`GLORYSDaily()`) over `dates`, as `FieldTimeSeries` on `grid` holding `time_indices_in_memory` samples. Time `0` is
the start of `first(dates)`.
"""
function parent_sea_ice(grid::AbstractGrid, parent_dataset; dates,
                        dir = default_download_directory(parent_dataset),
                        parent_padding = default_horizontal_padding(parent_dataset),
                        time_indices_in_memory = 2)

    region = BoundingBox(underlying_grid(grid); padding = parent_padding)

    function series(name)
        metadata = Metadata(name; dataset = parent_dataset, dates = bracketing_dates(parent_dataset, name, dates), region, dir)
        return FieldTimeSeries(metadata, grid; time_indices_in_memory, time_indexing = Clamp(), start_time = first(dates))
    end

    return (h = series(:sea_ice_thickness),
            ℵ = series(:sea_ice_concentration),
            u = series(:sea_ice_u_velocity),
            v = series(:sea_ice_v_velocity))
end

"""
$(TYPEDSIGNATURES)

Return the open lateral boundary conditions of the sea ice over the nested `ocean` (a `Simulation` of a
[`nested_ocean_model`](@ref NumericalEarth.Oceans.nested_ocean_model)) from the parent's sea ice `parent_ice` (see [`parent_sea_ice`](@ref)): `h` and `ℵ` relax
toward the parent with `tracer_scheme`, inflowing ice carries no snow, and the boundary-normal velocity brings the
parent ice in at the faster of its own and the interior velocity, and lets the ice leave but not be pulled inward.
"""
function nested_sea_ice_boundary_conditions(ocean::Simulation, parent_ice::NamedTuple;
                                            tracer_scheme = default_tracer_scheme())

    grid = component_model(ocean.model.child).grid
    bands = ocean.model.exchanger.bands

    h_bcs  = ()
    ℵ_bcs  = ()
    hs_bcs = ()
    u_bcs  = ()
    v_bcs  = ()

    for side in keys(bands)
        normal_name = normal_velocity_name(side)
        inward_direction = side ∈ (:west, :south) ? 1 : -1

        thickness     = BoundaryTimeSeries(parent_ice.h, grid, boundary_locations.T, side)
        concentration = BoundaryTimeSeries(parent_ice.ℵ, grid, boundary_locations.T, side)

        velocity_parameters = (dimension          = Val(boundary_dimension(side)),
                               eastward_velocity  = BoundaryTimeSeries(parent_ice.u, grid, boundary_locations.T, side),
                               northward_velocity = BoundaryTimeSeries(parent_ice.v, grid, boundary_locations.T, side),
                               concentration      = concentration,
                               ocean_velocity     = BoundaryTimeSeries(bands[side][normal_name], grid, boundary_locations[normal_name], side),
                               surface_index      = size(grid, 3),
                               interior_face      = boundary_index(grid, Face(), side) + inward_direction,
                               inward_direction   = inward_direction)

        normal_velocity = NormalFlowBoundaryCondition(parent_ice_normal_velocity; discrete_form = true, parameters = velocity_parameters)

        h_bcs  = (h_bcs...,  side => ValueBoundaryCondition(parent_ice_value; discrete_form = true, parameters = thickness, scheme = tracer_scheme))
        ℵ_bcs  = (ℵ_bcs...,  side => ValueBoundaryCondition(parent_ice_value; discrete_form = true, parameters = concentration, scheme = tracer_scheme))
        hs_bcs = (hs_bcs..., side => ValueBoundaryCondition(zero(eltype(grid)); scheme = tracer_scheme))

        if boundary_dimension(side) == 1
            # u crosses a west or east side
            u_bcs = (u_bcs..., side => normal_velocity)
        else
            # v crosses a south or north side
            v_bcs = (v_bcs..., side => normal_velocity)
        end
    end

    return (h  = FieldBoundaryConditions(grid, (Center(), Center(), nothing); h_bcs...),
            ℵ  = FieldBoundaryConditions(grid, (Center(), Center(), nothing); ℵ_bcs...),
            hs = FieldBoundaryConditions(grid, (Center(), Center(), nothing); hs_bcs...),
            u  = FieldBoundaryConditions(grid, (Face(),   Center(), nothing); u_bcs...),
            v  = FieldBoundaryConditions(grid, (Center(), Face(),   nothing); v_bcs...))
end

"""
$(TYPEDSIGNATURES)

Set the thickness and concentration of `sea_ice` (a `Simulation`) to the parent's `parent_ice` at its time, with open
water as no ice, `0 ≤ ℵ ≤ 1`, `h ≥ 0`, and either both or neither in each cell.
"""
function set_parent_sea_ice!(sea_ice::Simulation, parent_ice::NamedTuple)
    model = sea_ice.model
    t = Time(model.clock.time)
    set!(model, h = parent_ice.h[t], ℵ = parent_ice.ℵ[t])

    # `h` and `ℵ` are interpolated separately, so a cell can hold one without the other
    h = parent(model.ice_thickness)
    ℵ = parent(model.ice_concentration)
    ℵ .= clamp.(zero_nan.(ℵ), 0, 1)
    h .= ifelse.(ℵ .> 0, max.(zero_nan.(h), 0), 0)
    ℵ .= ifelse.(h .> 0, ℵ, 0)

    return sea_ice
end

"""
$(TYPEDSIGNATURES)

Return a sea ice `Simulation` over the nested `ocean`, the nested counterpart of [`sea_ice_simulation`](@ref), with the
parent's sea ice read from `parent_dataset` over `dates`. The remaining keyword arguments `kw` go to
`nested_sea_ice_simulation(ocean, parent_ice; kw...)`.
"""
function nested_sea_ice_simulation(ocean::Simulation, parent_dataset; dates,
                                   dir = default_download_directory(parent_dataset),
                                   parent_padding = default_horizontal_padding(parent_dataset),
                                   time_indices_in_memory = 2,
                                   kw...)

    grid = component_model(ocean.model.child).grid
    parent_ice = parent_sea_ice(grid, parent_dataset; dates, dir, parent_padding, time_indices_in_memory)

    return nested_sea_ice_simulation(ocean, parent_ice; kw...)
end

"""
$(TYPEDSIGNATURES)

Return a sea ice `Simulation` on the child grid of the nested `ocean`, crossing its open sides with
[`nested_sea_ice_boundary_conditions`](@ref) and starting from `parent_ice`. A caller's `boundary_conditions` are merged
with the nested ones, and the remaining keyword arguments `kw` go to [`sea_ice_simulation`](@ref).
"""
function nested_sea_ice_simulation(ocean::Simulation, parent_ice::NamedTuple;
                                   tracer_scheme = default_tracer_scheme(),
                                   boundary_conditions = NamedTuple(),
                                   kw...)

    grid = component_model(ocean.model.child).grid
    nested_bcs = nested_sea_ice_boundary_conditions(ocean, parent_ice; tracer_scheme)
    boundary_conditions = merge_boundary_conditions(NamedTuple(boundary_conditions), nested_bcs)

    sea_ice = sea_ice_simulation(grid, ocean; boundary_conditions, kw...)
    set_parent_sea_ice!(sea_ice, parent_ice)

    return sea_ice
end
