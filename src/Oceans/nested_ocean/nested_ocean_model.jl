#####
##### nested_ocean_model: a regional ocean nested in a parent ocean
#####

using Oceananigans: TendencyCallsite, TracerTendencyCallsite, UpdateStateCallsite
using Oceananigans.BoundaryConditions: GravityWaveRadiationBoundaryCondition, NormalFlowBoundaryCondition, ObliqueRadiation,
                                       TracerReservoir, ValueBoundaryCondition
using Oceananigans.Grids: LatitudeLongitudeGrid, Open, minimum_yspacing
using Oceananigans.Units: days, kilometers

using ..Bathymetry: regrid_bathymetry
using ..DataWrangling: BoundingBox, Metadatum, default_download_directory, default_horizontal_padding, matching_bathymetry,
                       sea_level_includes_inverse_barometer
using ..NestedModels: relax_boundary_strips!

default_velocity_scheme() = ObliqueRadiation(inflow_timescale = 9hours, outflow_timescale = 360days)
default_tracer_scheme()   = TracerReservoir(inflow_length_scale = 20kilometers, outflow_length_scale = 0)

# Sponge and blend widths of 8 and 4 cells at 1/12°, held fixed in degrees across resolutions
const default_relaxation_degrees = 8 / 12
const default_bathymetry_blend_degrees = 4 / 12

# The `Open` sides of `grid`, or of this rank of it
function open_boundary_sides(grid)
    TX, TY, _ = topology(grid)
    sides = ()
    if TX <: TwoSided{Open}
        sides = (sides..., :west)
    end
    if TX <: TwoSided{<:Any, Open}
        sides = (sides..., :east)
    end
    if TY <: TwoSided{Open}
        sides = (sides..., :south)
    end
    if TY <: TwoSided{<:Any, Open}
        sides = (sides..., :north)
    end
    return sides
end

# The number of cells of `grid` that span `degrees` of arc at its finest meridional spacing
function cells_spanning(grid, degrees)
    Δy = all_reduce(min, minimum_yspacing(grid), architecture(grid))
    Δφ = rad2deg(Δy / underlying_grid(grid).radius)
    return max(1, round(Int, degrees / Δφ))
end

function validate_band_width(grid, sides, width, name)
    fits = all(side -> width ≤ size(grid, boundary_dimension(side)), sides)
    misfits = all_reduce(+, Int(!fits), architecture(grid))
    if misfits > 0
        throw(ArgumentError("$name = $width is wider than the grid, or a rank of it, normal to an open side."))
    end
    return nothing
end

"""
$(TYPEDSIGNATURES)

Build a regional hydrostatic ocean on `grid` nested one-way in `parent`, wrapped in a [`NestedModel`](@ref). The parent
is a volumetric [`PrescribedOcean`](@ref), or a
[`BoundaryPrescribedComponent`](@ref NumericalEarth.EarthSystemModels.BoundaryPrescribedComponent) of them that knows the
parent only on strips along the boundaries. Each exchange brings the parent to the next exchange time, interpolates it on
bands along the open sides of `grid`, then steps the child, a `Simulation` of the regional ocean, to the same time.

The `Open` sides of `grid` get oblique radiation on the boundary-normal and tangential velocities
(`normal_velocity_scheme`, `tangential_velocity_scheme`; nudged toward the parent over 9 hours on inflow and 360 days on
outflow), tracer reservoirs on the tracers (`tracer_scheme`; relaxing toward the parent over 20 km on inflow), Flather on
the barotropic transport, and Chapman on the free surface. Each scheme may also be a `NamedTuple` keyed by side. Over the
outermost `relaxation_width` cells of each open side (default: 2/3°), `T`, `S` and the baroclinic parts of `u` and `v`
relax toward the parent at `relaxation_rate` (s⁻¹; default 1/6 hours), leaving the barotropic flow to Flather.
`relaxation_rate = nothing` disables the relaxation, and `relaxation_rate = (inflow = 1/6hours, outflow = 0)` relaxes `T`
and `S` only where the flow enters through the side. On a curvilinear `grid`, the parent's eastward and northward
velocities are rotated to the grid's own axes.

When the parent's seafloor `parent_bottom_height` (a bottom height `Field`) is known, the Flather exterior transport is
the parent's depth-mean velocity over its own column times the child's wet depth, and the child's bottom is blended
toward the parent's within `bathymetry_blend_width` cells of each open side (default: 1/3°, at least 2 cells; `0`
disables the blend), but no shallower than `minimum_depth`. Unless `parent_includes_inverse_barometer = true`, the parent's
sea level is taken to lack the inverse-barometer response to the atmospheric pressure, as in an ocean reanalysis, and
the Flather exterior sea level adds the child's own response to the pressure it is forced with. With
`atmospheric_pressure = false` the child feels no atmospheric pressure and that response is left out.

The child's clock starts at the parent's time. The child starts from `initial_state` (default: the parent, unless the
parent knows only the boundaries) interpolated on `grid`, and `nothing` leaves it as built. A caller's
`boundary_conditions` replace the nested ones side by side. The remaining keyword arguments `kw` go to
[`ocean_simulation`](@ref).
"""
function nested_ocean_model(parent::Union{PrescribedOcean, BoundaryPrescribedComponent}, grid::AbstractGrid;
                            normal_velocity_scheme = default_velocity_scheme(),
                            tangential_velocity_scheme = normal_velocity_scheme,
                            tracer_scheme = default_tracer_scheme(),
                            relaxation_rate = 1/6hours,
                            relaxation_width = cells_spanning(grid, default_relaxation_degrees),
                            bathymetry_blend_width = cells_spanning(grid, default_bathymetry_blend_degrees),
                            minimum_depth = 10,
                            parent_bottom_height = nothing,
                            parent_includes_inverse_barometer = false,
                            atmospheric_pressure = true,
                            initial_state = parent isa BoundaryPrescribedComponent ? nothing : parent,
                            boundary_conditions = NamedTuple(),
                            kw...)

    open_sides = open_boundary_sides(grid)
    if all_reduce(+, length(open_sides), architecture(grid)) == 0
        throw(ArgumentError("$(summary(grid)) has no open sides to nest through."))
    end

    time = parent.clock.time
    grid = blend_parent_bathymetry(grid, parent_bottom_height, open_sides; width = bathymetry_blend_width, minimum_depth)
    width = isnothing(relaxation_rate) ? 1 : relaxation_width
    validate_band_width(grid, open_sides, width, "relaxation_width")
    exchanger = OceanBoundaryExchanger(parent, grid, open_sides; width, time, parent_bottom_height)

    add_inverse_barometer = atmospheric_pressure && !parent_includes_inverse_barometer
    inverse_barometer_sea_level = add_inverse_barometer ? Field{Center, Center, Nothing}(grid) : ZeroField(eltype(grid))

    u_bcs = ()
    v_bcs = ()
    U_bcs = ()
    V_bcs = ()
    T_bcs = ()
    S_bcs = ()

    for side in open_sides
        band = exchanger.bands[side]

        x_velocity  = BoundaryTimeSeries(band.u, grid, boundary_locations.u, side)
        y_velocity  = BoundaryTimeSeries(band.v, grid, boundary_locations.v, side)
        temperature = BoundaryTimeSeries(band.T, grid, boundary_locations.T, side)
        salinity    = BoundaryTimeSeries(band.S, grid, boundary_locations.S, side)
        sea_level   = BoundaryTimeSeries(band.η, grid, boundary_locations.η, side)

        depth_mean = exchanger.depth_means[side]
        if !isnothing(depth_mean)
            depth_mean = BoundaryTimeSeries(depth_mean, grid, depth_mean_location(side), side)
        end

        normal_velocity = boundary_dimension(side) == 1 ? x_velocity : y_velocity

        flather_parameters = (velocity          = normal_velocity,
                              depth_mean        = depth_mean,
                              sea_level         = sea_level,
                              inverse_barometer = inverse_barometer_sea_level,
                              boundary_cell     = boundary_index(grid, Center(), side))

        normal_scheme     = side_scheme(normal_velocity_scheme, side)
        tangential_scheme = side_scheme(tangential_velocity_scheme, side)

        transport_condition = GravityWaveRadiationBoundaryCondition(flather_exterior;
                                                                    discrete_form = true,
                                                                    parameters = flather_parameters)

        normal_condition = NormalFlowBoundaryCondition(consistent_normal_velocity;
                                                       discrete_form = true,
                                                       parameters = flather_parameters,
                                                       scheme = normal_scheme)

        if boundary_dimension(side) == 1
            # u crosses a west or east side
            u_bcs = (u_bcs..., side => normal_condition)
            v_bcs = (v_bcs..., side => ValueBoundaryCondition(y_velocity; scheme = tangential_scheme))
            U_bcs = (U_bcs..., side => transport_condition)
        else
            # v crosses a south or north side
            u_bcs = (u_bcs..., side => ValueBoundaryCondition(x_velocity; scheme = tangential_scheme))
            v_bcs = (v_bcs..., side => normal_condition)
            V_bcs = (V_bcs..., side => transport_condition)
        end

        T_bcs = (T_bcs..., side => ValueBoundaryCondition(temperature; scheme = side_scheme(tracer_scheme, side)))
        S_bcs = (S_bcs..., side => ValueBoundaryCondition(salinity;    scheme = side_scheme(tracer_scheme, side)))
    end

    nested_bcs = (u = FieldBoundaryConditions(; u_bcs...),
                  v = FieldBoundaryConditions(; v_bcs...),
                  U = FieldBoundaryConditions(grid, (Face(), Center(), nothing); U_bcs...),
                  V = FieldBoundaryConditions(grid, (Center(), Face(), nothing); V_bcs...),
                  T = FieldBoundaryConditions(; T_bcs...),
                  S = FieldBoundaryConditions(; S_bcs...))

    child = ocean_simulation(grid;
                             Δt = Inf,
                             clock = Clock{Float64}(; time, kernel_time_type = eltype(grid)),
                             atmospheric_pressure,
                             boundary_conditions = merge_boundary_conditions(NamedTuple(boundary_conditions), nested_bcs),
                             kw...)

    # The parent interpolated on the whole child grid, so the interior starts consistent with the boundaries
    if !isnothing(initial_state)
        sources = parent_ocean_sources(initial_state)
        sample_parent!(child.model.velocities.u, boundary_locations.u, sources.u, time)
        sample_parent!(child.model.velocities.v, boundary_locations.v, sources.v, time)
        sample_parent!(child.model.tracers.T, boundary_locations.T, sources.T, time)
        sample_parent!(child.model.tracers.S, boundary_locations.S, sources.S, time)

        η = Field{Center, Center, Nothing}(child.model.grid)
        sample_parent!(η, boundary_locations.η, sources.η, time)
        set!(child.model; η = interior(η))
    end

    if !isnothing(relaxation_rate)
        FT = eltype(grid)
        masks = relaxation_masks(child.model.grid, open_sides, width)

        if relaxation_rate isa NamedTuple
            # flow-dependent tracers; the velocities relax at the inflow rate
            inflow_rate  = convert(FT, relaxation_rate.inflow)
            outflow_rate = convert(FT, relaxation_rate.outflow)
        else
            inflow_rate  = convert(FT, relaxation_rate)
            outflow_rate = convert(FT, relaxation_rate)
        end

        velocity_strips = ()
        tracer_strips = ()

        for side in open_sides
            band = exchanger.bands[side]
            tracer_rate = InflowOutflowRate{side}(; inflow_rate, outflow_rate)

            velocity_strips = (velocity_strips...,
                               boundary_relaxation_strip(child.model, :u, band.u, masks.u, velocity_relaxation_tendency, inflow_rate, side, width, open_sides),
                               boundary_relaxation_strip(child.model, :v, band.v, masks.v, velocity_relaxation_tendency, inflow_rate, side, width, open_sides))

            tracer_strips = (tracer_strips...,
                             boundary_relaxation_strip(child.model, :T, band.T, masks.T, tracer_relaxation_tendency, tracer_rate, side, width, open_sides),
                             boundary_relaxation_strip(child.model, :S, band.S, masks.S, tracer_relaxation_tendency, tracer_rate, side, width, open_sides))
        end

        add_callback!(child, relax_boundary_strips!; 
                      callsite = TendencyCallsite(), 
                      parameters = velocity_strips,
                      name = :boundary_velocity_relaxation)

        add_callback!(child, relax_boundary_strips!; 
                      callsite = TracerTendencyCallsite(), 
                      parameters = tracer_strips,
                      name = :boundary_tracer_relaxation)
    end

    if add_inverse_barometer
        inverse_barometer = InverseBarometer(child.model, inverse_barometer_sea_level)
        add_callback!(child, update_inverse_barometer!; 
                      callsite = UpdateStateCallsite(), 
                      parameters = inverse_barometer,
                      name = :inverse_barometer)
    end

    return NestedModel(parent, child, exchanger)
end

"""
$(TYPEDSIGNATURES)

Build a regional ocean on `grid` nested one-way in `parent_dataset` (e.g. `GLORYSDaily()`) over `dates`, a
`(start_date, end_date)` tuple; time `0` is the start of `first(dates)`. The parent is `parent_dataset` on its native
grid, on strips `relaxation_width` cells wide along the open sides padded by `parent_padding` degrees (default: the
dataset's `default_horizontal_padding`), streaming `parent_time_indices_in_memory` samples at a time. The child starts
from a snapshot of `parent_dataset` at `first(dates)`, and its bathymetry blends toward the dataset's own seafloor or,
for a dataset without one, the seafloor its temperature marks with missing values. Whether the parent's sea level
includes the inverse-barometer response comes from `sea_level_includes_inverse_barometer(parent_dataset)`. The remaining
keyword arguments `kw` go to `nested_ocean_model(parent, grid; kw...)`.
"""
function nested_ocean_model(grid::AbstractGrid, parent_dataset; dates,
                            dir = default_download_directory(parent_dataset),
                            parent_padding = default_horizontal_padding(parent_dataset),
                            parent_time_indices_in_memory = 2,
                            relaxation_width = cells_spanning(grid, default_relaxation_degrees),
                            parent_bottom_height = nothing,
                            parent_includes_inverse_barometer = sea_level_includes_inverse_barometer(parent_dataset),
                            kw...)

    if !(underlying_grid(grid) isa Union{LatitudeLongitudeGrid, OrthogonalSphericalShellGrid})
        throw(ArgumentError("a nested ocean requires a grid on the sphere; got $(summary(grid))."))
    end

    open_sides = open_boundary_sides(grid)
    region = BoundingBox(underlying_grid(grid); padding = parent_padding)

    # The seafloor the parent state was produced over: the dataset's own, or where its temperature is missing
    if isnothing(parent_bottom_height)
        metadatum = something(matching_bathymetry(parent_dataset; region, dir),
                              Metadatum(:temperature; dataset = parent_dataset, date = first(dates), region, dir))
        parent_bottom_height = regrid_bathymetry(underlying_grid(grid), metadatum; major_basins = Inf)
    end

    parent = BoundaryPrescribedComponent(PrescribedOcean, underlying_grid(grid), dates, parent_dataset;
                                         width = relaxation_width, padding = parent_padding, sides = open_sides,
                                         dir, time_indices_in_memory = parent_time_indices_in_memory)

    snapshot = PrescribedOcean(region, [first(dates)], parent_dataset; architecture = architecture(grid), dir)

    return nested_ocean_model(parent, grid; 
                              relaxation_width, 
                              parent_bottom_height, 
                              parent_includes_inverse_barometer,
                              initial_state = snapshot, kw...)
end

"""
$(TYPEDSIGNATURES)

Return a `Simulation` of [`nested_ocean_model`](@ref)`(grid, parent_dataset; dates, verbose, kw...)`, the nested
counterpart of [`ocean_simulation`](@ref), stepping with `Δt` (default: the maximum stable time step estimated
from `grid`) until `stop_time`. The ocean starts from the parent at `first(dates)`.
"""
function nested_ocean_simulation(grid::AbstractGrid, parent_dataset; dates,
                                 Δt = estimate_maximum_Δt(grid),
                                 stop_time = Inf,
                                 verbose = false,
                                 kw...)

    model = nested_ocean_model(grid, parent_dataset; dates, verbose, kw...)
    return Simulation(model; Δt, stop_time, verbose)
end
