#####
##### Conservative regridding between the columns of a Gaussian grid and a latitude-longitude grid
#####
##### The columns of `Breeze.spectral_column_grid` are the points of the rings of a Gaussian grid, listed ring
##### by ring. The cell of a column is the box of longitude and latitude around it: the ring is cut at the
##### latitudes where the sum of the Gaussian weights from the pole reaches the sine, which gives each
##### ring the area of its weight, and each ring is cut into equal intervals of longitude centered on its
##### points. The area of the box is the area the grid carries for the column.
#####
##### The cells of both grids are then boxes of longitude and latitude, whose intersections are boxes of area
##### `R² Δλ Δ(sin φ)`: exact, with no polygon clipping. A field is transferred as the average over each
##### destination cell of the field held constant in each source cell (first-order conservative remapping),
##### which keeps the global integral in the areas of the two grids and the bounds of the field.
#####

using Adapt: Adapt
using Oceananigans.Architectures: on_architecture, CPU
using Oceananigans.Grids: OrthogonalSphericalShellGrid, LatitudeLongitudeGrid, Flat, λnodes, φnodes
using Oceananigans.Fields: interior

const RingColumnGrid = OrthogonalSphericalShellGrid{<:Any, Flat, Flat}

# One direction of the transfer, in compressed sparse rows: the destination cell `n` averages the source cells
# `source[first[n] : first[n+1] - 1]` with `weight`, the shared area over the area of the destination cell.
struct OverlapTable{I, W}
    first :: I
    source :: I
    weight :: W
end

Adapt.adapt_structure(to, table::OverlapTable) =
    OverlapTable(Adapt.adapt(to, table.first), Adapt.adapt(to, table.source), Adapt.adapt(to, table.weight))

Oceananigans.Architectures.on_architecture(arch, table::OverlapTable) =
    OverlapTable(on_architecture(arch, table.first), on_architecture(arch, table.source), on_architecture(arch, table.weight))

# The unit vectors to the east and to the north at the cell centers of a grid, through the sines and cosines
# of its longitudes and latitudes: per column, or per longitude and per latitude
struct ColumnDirections{A}
    sinλ :: A
    cosλ :: A
    sinφ :: A
    cosφ :: A
end

Adapt.adapt_structure(to, d::ColumnDirections) =
    ColumnDirections(Adapt.adapt(to, d.sinλ), Adapt.adapt(to, d.cosλ), Adapt.adapt(to, d.sinφ), Adapt.adapt(to, d.cosφ))

Oceananigans.Architectures.on_architecture(arch, d::ColumnDirections) =
    ColumnDirections(on_architecture(arch, d.sinλ), on_architecture(arch, d.cosλ), on_architecture(arch, d.sinφ), on_architecture(arch, d.cosφ))

struct RingColumnRegridder{T, D}
    to_exchange :: T          # OverlapTable: columns → latitude-longitude cells i + (j - 1) Nx
    to_columns :: T           # OverlapTable: latitude-longitude cells → columns
    column_directions :: D    # ColumnDirections, indexed by column
    exchange_directions :: D  # ColumnDirections, sinλ and cosλ indexed by i, sinφ and cosφ by j
    exchange_Nx :: Int
end

Base.summary(regridder::RingColumnRegridder) =
    string("RingColumnRegridder(", length(regridder.to_columns.first) - 1, " columns ↔ ", regridder.exchange_Nx, " × ",
           (length(regridder.to_exchange.first) - 1) ÷ regridder.exchange_Nx, " latitude-longitude cells)")

# The rings of the column grid: the range of columns of each, and the sines of the latitudes that bound them.
# The sine falls (or rises) from one pole to the other by the area of each ring over 2π R².
function column_rings(φ, area)
    N = length(φ)
    starts = [1; [n for n in 2:N if φ[n] != φ[n-1]]]
    ranges = [starts[r] : (r == length(starts) ? N : starts[r+1] - 1) for r in eachindex(starts)]
    ring_area = [sum(area[range]) for range in ranges]
    direction = φ[1] > φ[end] ? -1 : 1
    bounds = -direction .+ direction .* 2 .* [0; cumsum(ring_area)] ./ sum(ring_area)
    bounds[end] = direction
    return ranges, bounds
end

# The part of the interval (a, b) of longitude that lies in each cell of the periodic faces `λᶠ` (degrees):
# calls `f(i, width)` for every cell `i` that shares a positive width with it
function for_longitude_overlaps(f, a, b, λᶠ)
    Nx = length(λᶠ) - 1
    period = λᶠ[end] - λᶠ[1]

    for shift in (-period, zero(period), period)
        a′ = max(a + shift, λᶠ[1])
        b′ = min(b + shift, λᶠ[end])
        b′ > a′ || continue
        for i in searchsortedlast(λᶠ, a′) : min(Nx, searchsortedlast(λᶠ, b′))
            width = min(b′, λᶠ[i+1]) - max(a′, λᶠ[i])
            width > 0 && f(i, width)
        end
    end

    return nothing
end

function overlap_table(FT, destinations, sources, areas, count)
    order = sortperm(destinations)
    destinations, sources, areas = destinations[order], sources[order], areas[order]
    first = searchsortedfirst.(Ref(destinations), 1:count+1)
    total = [sum(view(areas, first[n] : first[n+1] - 1)) for n in 1:count]
    weight = FT.(areas ./ total[destinations])
    return OverlapTable(Int32.(first), Int32.(sources), weight)
end

"""
$(TYPEDSIGNATURES)

Return the conservative regridder between `column_grid`, the columns of a Gaussian grid
(`Breeze.spectral_column_grid`), and `exchange_grid`, a global `LatitudeLongitudeGrid` on the same architecture.
"""
function RingColumnRegridder(column_grid::RingColumnGrid, exchange_grid::LatitudeLongitudeGrid)
    isapprox(column_grid.radius, exchange_grid.radius; rtol = 1e-6) ||
        throw(ArgumentError("The column grid (radius $(column_grid.radius) m) and the exchange grid " *
                            "(radius $(exchange_grid.radius) m) must be on the same sphere."))

    columns = on_architecture(CPU(), column_grid)
    exchange = on_architecture(CPU(), exchange_grid)
    N = size(columns, 1)
    Nx, Ny, _ = size(exchange)

    λ = Float64[columns.λᶜᶜᵃ[n, 1] for n in 1:N]
    φ = Float64[columns.φᶜᶜᵃ[n, 1] for n in 1:N]
    area = Float64[columns.Azᶜᶜᵃ[n, 1] for n in 1:N]
    ranges, ring_bounds = column_rings(φ, area)

    λᶠ = Float64.(λnodes(exchange, Face(), Center(), Center())[1:Nx])
    push!(λᶠ, λᶠ[1] + 360)
    sinφᶠ = sind.(Float64.(φnodes(exchange, Center(), Face(), Center())[1:Ny+1]))
    (sinφᶠ[1] == -1 && sinφᶠ[end] == 1) ||
        throw(ArgumentError("The exchange grid must extend from pole to pole."))

    column_index = Int[]
    exchange_index = Int[]
    shared_area = Float64[]

    for (ring, range) in enumerate(ranges)
        south, north = minmax(ring_bounds[ring], ring_bounds[ring+1])
        half_width = 180 / length(range)

        for j in 1:Ny
            Δsinφ = min(north, sinφᶠ[j+1]) - max(south, sinφᶠ[j])
            Δsinφ > 0 || continue

            for n in range
                for_longitude_overlaps(λ[n] - half_width, λ[n] + half_width, λᶠ) do i, width
                    push!(column_index, n)
                    push!(exchange_index, i + (j - 1) * Nx)
                    push!(shared_area, deg2rad(width) * Δsinφ)
                end
            end
        end
    end

    FT = eltype(exchange_grid)
    arch = architecture(exchange_grid)
    to_exchange = overlap_table(FT, exchange_index, column_index, shared_area, Nx * Ny)
    to_columns = overlap_table(FT, column_index, exchange_index, shared_area, N)

    λᶜ = Float64.(λnodes(exchange, Center(), Center(), Center())[1:Nx])
    φᶜ = Float64.(φnodes(exchange, Center(), Center(), Center())[1:Ny])
    column_directions = ColumnDirections(FT.(sind.(λ)), FT.(cosd.(λ)), FT.(sind.(φ)), FT.(cosd.(φ)))
    exchange_directions = ColumnDirections(FT.(sind.(λᶜ)), FT.(cosd.(λᶜ)), FT.(sind.(φᶜ)), FT.(cosd.(φᶜ)))

    return RingColumnRegridder(on_architecture(arch, to_exchange), on_architecture(arch, to_columns),
                               on_architecture(arch, column_directions), on_architecture(arch, exchange_directions), Nx)
end

#####
##### Scalars
#####

@inline function overlap_average(n, table, source_value, source)
    average = zero(eltype(table.weight))
    @inbounds for m in table.first[n] : table.first[n+1] - 1
        average += table.weight[m] * source_value(table.source[m], source)
    end
    return average
end

@inline column_value(n, field) = @inbounds field[n, 1, 1]
@inline exchange_value(m, (field, Nx)) = @inbounds field[(m - 1) % Nx + 1, (m - 1) ÷ Nx + 1, 1]

@kernel function _regrid_to_exchange!(destination, table, source, Nx)
    i, j = @index(Global, NTuple)
    @inbounds destination[i, j, 1] = overlap_average(i + (j - 1) * Nx, table, column_value, source)
end

@kernel function _regrid_to_columns!(destination, table, source, Nx)
    n, _ = @index(Global, NTuple)
    @inbounds destination[n, 1, 1] = overlap_average(n, table, exchange_value, (source, Nx))
end

"""
$(TYPEDSIGNATURES)

Set `destination`, a field at the cell centers of the latitude-longitude grid of `regridder`, to the
conservative average of `source`, a field on its columns, and fill its halos.
"""
function regrid_to_exchange!(destination, regridder::RingColumnRegridder, source)
    grid = destination.grid
    launch!(architecture(grid), grid, :xy, _regrid_to_exchange!, destination, regridder.to_exchange, source, regridder.exchange_Nx)
    Oceananigans.BoundaryConditions.fill_halo_regions!(destination)
    return nothing
end

"""
$(TYPEDSIGNATURES)

Set `destination`, a field on the columns of `regridder`, to the conservative average of `source`, a field at
the cell centers of its latitude-longitude grid.
"""
function regrid_to_columns!(destination, regridder::RingColumnRegridder, source)
    grid = destination.grid
    launch!(architecture(grid), grid, :xy, _regrid_to_columns!, destination, regridder.to_columns, source, regridder.exchange_Nx)
    return nothing
end

#####
##### Vectors: the eastward and northward components are averaged as Cartesian vectors
#####

# Cartesian components of the vector with the components (u, v) to the east and north
@inline cartesian(u, v, sinλ, cosλ, sinφ, cosφ) =
    (- u * sinλ - v * sinφ * cosλ, u * cosλ - v * sinφ * sinλ, v * cosφ)

@inline eastward(x, y, z, sinλ, cosλ, sinφ, cosφ) = - x * sinλ + y * cosλ
@inline northward(x, y, z, sinλ, cosλ, sinφ, cosφ) = - (x * cosλ + y * sinλ) * sinφ + z * cosφ

@inline function column_value(n, (u, v, d, component)::Tuple{Any, Any, ColumnDirections, Int})
    @inbounds return cartesian(u[n, 1, 1], v[n, 1, 1], d.sinλ[n], d.cosλ[n], d.sinφ[n], d.cosφ[n])[component]
end

@inline function exchange_value(m, (u, v, d, component, Nx)::Tuple{Any, Any, ColumnDirections, Int, Int})
    i = (m - 1) % Nx + 1
    j = (m - 1) ÷ Nx + 1
    @inbounds return cartesian(u[i, j, 1], v[i, j, 1], d.sinλ[i], d.cosλ[i], d.sinφ[j], d.cosφ[j])[component]
end

@kernel function _regrid_vector_to_exchange!(u, v, table, uᶜ, vᶜ, column_directions, d, Nx)
    i, j = @index(Global, NTuple)
    n = i + (j - 1) * Nx
    x = overlap_average(n, table, column_value, (uᶜ, vᶜ, column_directions, 1))
    y = overlap_average(n, table, column_value, (uᶜ, vᶜ, column_directions, 2))
    z = overlap_average(n, table, column_value, (uᶜ, vᶜ, column_directions, 3))
    @inbounds begin
        u[i, j, 1] = eastward(x, y, z, d.sinλ[i], d.cosλ[i], d.sinφ[j], d.cosφ[j])
        v[i, j, 1] = northward(x, y, z, d.sinλ[i], d.cosλ[i], d.sinφ[j], d.cosφ[j])
    end
end

@kernel function _regrid_vector_to_columns!(u, v, table, uᵉ, vᵉ, exchange_directions, d, Nx)
    n, _ = @index(Global, NTuple)
    x = overlap_average(n, table, exchange_value, (uᵉ, vᵉ, exchange_directions, 1, Nx))
    y = overlap_average(n, table, exchange_value, (uᵉ, vᵉ, exchange_directions, 2, Nx))
    z = overlap_average(n, table, exchange_value, (uᵉ, vᵉ, exchange_directions, 3, Nx))
    @inbounds begin
        u[n, 1, 1] = eastward(x, y, z, d.sinλ[n], d.cosλ[n], d.sinφ[n], d.cosφ[n])
        v[n, 1, 1] = northward(x, y, z, d.sinλ[n], d.cosλ[n], d.sinφ[n], d.cosφ[n])
    end
end

function regrid_to_exchange!((u, v)::Tuple, regridder::RingColumnRegridder, (uᶜ, vᶜ)::Tuple)
    grid = u.grid
    launch!(architecture(grid), grid, :xy, _regrid_vector_to_exchange!, u, v, regridder.to_exchange, uᶜ, vᶜ,
            regridder.column_directions, regridder.exchange_directions, regridder.exchange_Nx)
    Oceananigans.BoundaryConditions.fill_halo_regions!((u, v))
    return nothing
end

function regrid_to_columns!((u, v)::Tuple, regridder::RingColumnRegridder, (uᵉ, vᵉ)::Tuple)
    grid = u.grid
    launch!(architecture(grid), grid, :xy, _regrid_vector_to_columns!, u, v, regridder.to_columns, uᵉ, vᵉ,
            regridder.exchange_directions, regridder.column_directions, regridder.exchange_Nx)
    return nothing
end
