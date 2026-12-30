using Oceananigans.BoundaryConditions: default_auxiliary_bc
using Oceananigans.DistributedComputations: DistributedGrid
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid

"""
$(SIGNATURES)

Create a FieldTimeSeries from a dataset that corresponds to `metadata`.

Arguments
=========

- `metadata`: `Metadata` containing information about the dataset.

- `arch_or_grid`: Either a grid to interpolate the data to, or an `arch`itecture
                  to use for the native grid. Default: CPU().

Keyword Arguments
=================

- `time_indices_in_memory`: The number of time indices to keep in memory. Default: 3.

- `time_indexing`: The time indexing scheme to use. Default: `Cyclical()`.

- `time_type`: The type of the time axis: a float type counting the seconds since the first
               sample, or `DateTime` for the sample dates themselves, which a calendar `Clock`
               indexes and which output writers decode to a CF time axis. Default: `Float64`,
               like the model clock; past 2^28 s a `Float32` axis rounds the nodes by up to 32 s.

- `inpainting`: The inpainting algorithm to use for the interpolation.
                The only option is `NearestNeighborInpainting(maxiter)`,
                where an average of the valid surrounding values is used `maxiter` times.

- `cache_inpainted_data`: If `true`, the data is cached to disk after inpainting for later retrieving.
                          Default: `true`.

- `start_time`: The date at time `0` of the series. Default: the first date of `metadata`.

- `prefetch`: If `true`, the next window is loaded on a background task, so that reloading it costs one copy.
              Doubles the memory the series holds and needs at least two Julia threads. On a distributed
              grid each rank loads its own windows. Default: `false`.
"""
function Oceananigans.OutputReaders.FieldTimeSeries(metadata::Metadata, arch::AbstractArchitecture=CPU(); kw...)
    Downloads.download(metadata)
    grid = native_grid(metadata, arch)
    return FieldTimeSeries(metadata, grid; kw...)
end

function Oceananigans.OutputReaders.FieldTimeSeries(metadata::Metadata, grid::AbstractGrid;
                                                    time_indices_in_memory = 3,
                                                    time_indexing = Cyclical(),
                                                    time_type = Float64,
                                                    inpainting = default_inpainting(metadata),
                                                    cache_inpainted_data = true,
                                                    start_time = first(metadata).dates,
                                                    prefetch = false)

    Downloads.download(metadata)

    grid = local_serial_grid(grid)

    # Float64 like the model clock: past 2^28 s a Float32 axis rounds the nodes by up to 32 s
    times = time_type === DateTime ? native_times(metadata, DateTime) : native_times(metadata, time_type; start_time)
    time_indexing = cyclical_time_indexing(metadata, time_indexing, time_type)
    validate_time_coverage(metadata, time_indexing)

    # Make sure we do not use more indices then the ones available!
    if length(times) < time_indices_in_memory
        time_indices_in_memory = length(times)
    end

    inpainting isa Int && (inpainting = NearestNeighborInpainting(inpainting))
    on_native_grid = same_grid(grid, native_grid(metadata, architecture(grid)))
    backend = DatasetBackend(time_indices_in_memory, metadata; on_native_grid, inpainting, cache_inpainted_data)

    loc = LX, LY, LZ = location(metadata)
    boundary_conditions = series_boundary_conditions(grid, instantiate.(loc))

    prefetch && (backend = PrefetchingBackend(FieldTimeSeries{LX, LY, LZ}(grid, times; backend, time_indexing, boundary_conditions)))

    fts = FieldTimeSeries{LX, LY, LZ}(grid, times; backend, time_indexing, boundary_conditions)
    set!(fts)

    return fts
end

# TODO: Move all this implementation to Oceananigans' DistributedComputations module
"""
$(TYPEDSIGNATURES)

Return the part of `grid` held by this rank, on the rank's own serial architecture. A dataset
series built on it loads without communication, so ranks may advance it on their own, eg
open-boundary data read only by the ranks that hold the boundary. The copy shares the arrays of
`grid`, so a mutable vertical coordinate follows the model's free surface, and keeps its
`Connected` sides, whose halos `interpolate_physical!` fills from the source data.
"""
local_serial_grid(grid) = grid
local_serial_grid(grid::DistributedGrid) = serial_copy(grid, child_architecture(grid))

# Grid constructors take the fields in order, after the architecture
grid_fields(grid) = Tuple(getfield(grid, property) for property in fieldnames(typeof(grid))[2:end])

function serial_copy(grid::LatitudeLongitudeGrid, arch)
    TX, TY, TZ = topology(grid)
    return LatitudeLongitudeGrid{TX, TY, TZ}(arch, grid_fields(grid)...)
end

function serial_copy(grid::RectilinearGrid, arch)
    TX, TY, TZ = topology(grid)
    return RectilinearGrid{TX, TY, TZ}(arch, grid_fields(grid)...)
end

function serial_copy(grid::OrthogonalSphericalShellGrid, arch)
    TX, TY, TZ = topology(grid)
    return OrthogonalSphericalShellGrid{eltype(grid), TX, TY, TZ}(arch, grid_fields(grid)...)
end

function serial_copy(grid::ImmersedBoundaryGrid, arch)
    TX, TY, TZ = topology(grid)
    underlying_grid = serial_copy(grid.underlying_grid, arch)
    return ImmersedBoundaryGrid{TX, TY, TZ}(underlying_grid, grid.immersed_boundary,
                                            grid.interior_active_cells, grid.active_z_columns)
end

# No halo fill on `Connected` sides: their halos are interpolated with the interior
function series_boundary_conditions(grid, loc)
    TX, TY, _ = topology(grid)
    west  = side_boundary_condition(left_side(TX),  default_auxiliary_bc(grid, Val(:west),  loc))
    east  = side_boundary_condition(right_side(TX), default_auxiliary_bc(grid, Val(:east),  loc))
    south = side_boundary_condition(left_side(TY),  default_auxiliary_bc(grid, Val(:south), loc))
    north = side_boundary_condition(right_side(TY), default_auxiliary_bc(grid, Val(:north), loc))
    return FieldBoundaryConditions(grid, loc; west, east, south, north)
end

side_boundary_condition(side, bc) = bc
side_boundary_condition(::CommunicatingSide, bc) = nothing

left_side(topology) = nothing
left_side(::Type{TwoSided{L, R}}) where {L, R} = L()

right_side(topology) = nothing
right_side(::Type{TwoSided{L, R}}) where {L, R} = R()

"""
$(TYPEDSIGNATURES)

`time_indexing` with the period of a `Cyclical()` series built from `metadata` on a `time_type`
axis filled in, where Oceananigans would infer it from the node spacing. A window-averaged series
repeats over the span its windows tile, not over the span of its nodes, which sit half a window
inside it at each end. On a calendar axis a whole seasonal climatology repeats by calendar year,
so that it reads the same calendar date every year whatever the leap days in between. Any other
scheme, or a period given, passes through.
"""
cyclical_time_indexing(metadata, time_indexing, time_type) = time_indexing

function cyclical_time_indexing(metadata, ::Cyclical{Nothing}, ::Type{FT}) where FT <: AbstractFloat
    period = window_span(metadata)
    return isnothing(period) ? Cyclical() : Cyclical(convert(FT, period))
end

function cyclical_time_indexing(metadata, ::Cyclical{Nothing}, ::Type{DateTime})
    spans_whole_cycle(metadata) && return Cyclical(Dates.Year(1))
    period = window_span(metadata)
    return isnothing(period) ? Cyclical() : Cyclical(Dates.Millisecond(round(Int, 1000period)))
end

"""
$(TYPEDSIGNATURES)

The `time_type` of a series that `clock` indexes: `DateTime` for a calendar clock, whose time
cannot find a node on an axis of seconds, and `FT` (`Float64` by default) for a numeric clock.
"""
clock_time_type(clock, FT = Float64) = clock.time isa Dates.AbstractTime ? DateTime : FT

"""
    validate_time_coverage(metadata, time_indexing)

Check that `time_indexing` is a valid operation outside the nodes of a window-averaged series.

Nodes sit at [`window_center`](@ref)s, so the first and last half window of the span the data
covers falls outside them — see [`uncovered_time_gaps`](@ref). `Clamp` holds the end values
there; `Cyclical` fills them from the far end of the record; `Linear` holds the first value
before the first node but extrapolates without bound past the last, so it can leave the range
of the data.

A single sample has no far end and nothing to interpolate between (it is constant in time)
so it is left alone whatever the scheme.
"""
validate_time_coverage(metadata, time_indexing) = nothing

# One warning per dataset per session, rather than one for whichever series is built first.
warning_id(metadata) = Symbol(:time_coverage_, nameof(typeof(metadata.dataset)))

function validate_time_coverage(metadata, time_indexing::Cyclical)
    length(metadata) == 1 && return nothing
    spans_whole_cycle(metadata) && return nothing
    head, tail = uncovered_time_gaps(metadata)
    head == 0 && tail == 0 && return nothing

    @warn string(summary(metadata.dataset), " holds window means, so this series interpolates only ",
                 "between ", window_center(first(metadata)), " and ", window_center(last(metadata)), ". ",
                 "`Cyclical()` fills the ", prettytime(head), " before that and the ", prettytime(tail),
                 " after it by wrapping around to the other end of the record, which is the cycle ",
                 "itself only if the dates span whole cycles. Extend the dates by one interval at ",
                 "each end to interpolate across the whole span.") maxlog=1 _id=warning_id(metadata)

    return nothing
end

function validate_time_coverage(metadata, time_indexing::LinearTimeIndexing)
    length(metadata) == 1 && return nothing
    head, tail = uncovered_time_gaps(metadata)
    head == 0 && tail == 0 && return nothing

    throw(ArgumentError(string(summary(metadata.dataset), " holds window means, so this series ",
                               "interpolates only between ", window_center(first(metadata)), " and ",
                               window_center(last(metadata)), ", and `Linear()` extrapolates outside ",
                               "it: it holds the first value for the ", prettytime(head), " before, ",
                               "and extrapolates without bound for the ", prettytime(tail), " after. ",
                               "Use `Clamp()` to hold the end values, `Cyclical()` to wrap around, or ",
                               "extend the dates by one interval at each end.")))
end

function Oceananigans.OutputReaders.FieldTimeSeries(variable_name::Symbol;
                         dataset, dir,
                         architecture = CPU(),
                         start_date = first_date(dataset, variable_name),
                         end_date = last_date(dataset, variable_name),
                         kw...)

    native_dates = all_dates(dataset, variable_name)
    dates = compute_native_date_range(native_dates, start_date, end_date)
    metadata = Metadata(variable_name; dataset, dates, dir)
    return FieldTimeSeries(metadata, architecture; kw...)
end
