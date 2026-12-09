#####
##### The exchange grid: where every coupling computes
#####

"""
$(SIGNATURES)

The exchange grid of the participants' `grids` and, for each, its regridders onto the exchange grid and back,
`(; onto, back)`, or `nothing` for a grid that is the exchange grid. Participants on one grid (`==`, as Oceananigans'
operations require) share it, and its regridders. A single grid is its own exchange grid; several are overlaid by
ConservativeRegridding into an `UnstructuredSurfaceGrid` covering their union, the cells of their halos included.
"""
function exchange_grid(grids::Tuple)
    distinct = AbstractGrid[]
    shared   = Int[]
    for grid in grids
        k = findfirst(==(grid), distinct)
        if isnothing(k)
            push!(distinct, grid)
            k = length(distinct)
        end
        push!(shared, k)
    end
    length(distinct) == 1 && return first(distinct), Tuple(nothing for grid in grids)

    layouts                      = map(parent_cells, Tuple(distinct))
    exchange, parents, halo_grid = intersected_exchange_grid(Tuple(distinct), layouts)
    regridders = Tuple(exchange_regridders(layouts[k], exchange, parents[k], halo_grid, k) for k in eachindex(layouts))
    return exchange, Tuple(regridders[k] for k in shared)
end

"""
$(SIGNATURES)

The cells of the parent array of `grid`, halos included, in column-major order: `filled_from`, the interior cell each
holds a copy of after the halo filling (`0` for a cell the filling leaves alone or computes, as at a pole), and
`interior`, the parent index of each interior cell, numbered in the same order.
"""
function parent_cells(grid)
    index = Field{Center, Center, Nothing}(on_architecture(CPU(), grid), Float64)
    interior(index) .= reshape(1:length(interior(index)), size(interior(index)))
    interior_cells = findall(>(0), vec(parent(index)))
    fill_halo_regions!(index)
    filled_from = [isinteger(c) && 1 ≤ c ≤ length(interior_cells) ? Int(c) : 0 for c in vec(parent(index))]
    return (; filled_from, interior = interior_cells)
end

parent_cells(grid::UnstructuredSurfaceGrid) = (filled_from = collect(1:grid.Nx), interior = collect(1:grid.Nx))

# Onto the exchange grid an element takes the value of the interior cell it lies in, or of the one the halo cell it
# lies in is filled from (zero outside the grid); back, a cell takes the area mean of its elements, but for the copies
# made for the halos of the other grids.
function exchange_regridders(layout, exchange, cells, halo_grid, k)
    N        = length(cells)
    M        = length(layout.filled_from)
    areas    = Array(exchange.Az)
    inside   = findall(>(0), cells)
    elements = [n for n in inside if halo_grid[n] == 0 || halo_grid[n] == k]
    copied   = layout.interior[layout.filled_from[cells[inside]]]
    onto     = sparse(inside, copied, ones(length(inside)), N, M)
    back     = sparse(cells[elements], elements, areas[elements], M, N)
    covered  = vec(sum(back; dims = 2))
    return (onto = Regridder(onto, ones(N), covered, zeros(N), zeros(M)),
            back = Regridder(back, replace(covered, 0 => 1), areas, zeros(M), zeros(N)))
end

#####
##### Intersections and regridders, by ConservativeRegridding
#####

horizontal_cells(grid::ImmersedBoundaryGrid) = grid.underlying_grid
horizontal_cells(grid) = grid

# The cells of a grid on the CPU, as ConservativeRegridding reads them: an unstructured grid's polygons, otherwise the
# grid's vertices on the unit sphere in `Float64`, each cell a polygon of its own (the redundant half of a fold row too).
cpu_cells(grid::UnstructuredSurfaceGrid) = grid.polygons
cpu_cells(grid) = GeometryOps.UnitSphereFromGeographic().(convert.(Tuple{Float64, Float64},
                      oceananigans_extension().compute_cell_matrix(horizontal_cells(on_architecture(CPU(), grid)))))

# Normalized by the area of each target cell the source covers, the regridder gives the mean over the covered part; a
# halo cell of the target takes the row of the interior cell it is filled from, and none when it is filled from none.
function conservative_regridder(target, source)
    sphere    = GOCore.Spherical(; radius = Float64(horizontal_cells(source).radius))
    regridder = Regridder(sphere, cpu_cells(target), cpu_cells(source))
    covered   = vec(sum(regridder.intersections; dims = 2))
    coverage  = minimum(covered[c] / regridder.dst_areas[c] for c in eachindex(covered) if regridder.dst_areas[c] > 0)
    coverage > 1 - 1e-6 || throw(ArgumentError("a provider must cover the grid it is moved to, found a cell covered to $coverage"))

    filled_from = parent_cells(target).filled_from
    cells       = findall(>(0), filled_from)
    rows        = sparse(cells, filled_from[cells], ones(length(cells)), length(filled_from), length(covered))
    return Regridder(rows * regridder.intersections, replace(rows * covered, 0 => 1), regridder.src_areas,
                     zeros(length(filled_from)), regridder.src_temp)
end

# A column, its `x` and `y` a longitude and a latitude, takes the value of the cell of `source` containing it, the limit
# of the conservative mean as its area vanishes.
function conservative_regridder(target::AbstractGrid{<:Any, Flat, Flat}, source)
    cells   = horizontal_cells(on_architecture(CPU(), source))
    point   = (ξnode(1, 1, 1, target, Center(), Center(), Center()), ηnode(1, 1, 1, target, Center(), Center(), Center()), nothing)
    indices = FractionalIndices(point, cells, Face(), Face(), nothing)
    Nx, Ny  = size(cells, 1), size(cells, 2)
    cell    = floor(Int, indices.i) + (floor(Int, indices.j) - 1) * Nx
    return Regridder(sparse([1], [cell], [1.0], 1, Nx * Ny), [1.0], ones(Nx * Ny), zeros(1), zeros(Nx * Ny))
end

"""
$(SIGNATURES)

The pieces covering the union of `cells` (a grid's, or polygons with their `parents` in the grids before) and the cells
of `grid`: their intersections, then what each side leaves uncovered, as a piece of its own. Returns the pieces'
polygons, their areas, and for each grid the cell each piece lies in, `0` in a grid it is outside of.
"""
function overlay(manifold, cells, parents, grid)
    regridder = Regridder(manifold, cells, grid; intersection_operator = IntersectionGridOperator(manifold))
    rows, columns, pieces = findnz(regridder.intersections)
    areas = [GeometryOps.area(manifold, piece) for piece in pieces]

    uncovered_rows    = uncovered(rows, areas, regridder.dst_areas)
    uncovered_columns = uncovered(columns, areas, regridder.src_areas)
    rows_tree         = cells isa AbstractVector ? cells : Trees.treeify(manifold, cells)
    columns_tree      = Trees.treeify(manifold, grid)

    polygons = vcat(pieces,
                    [as_piece(cells isa AbstractVector ? cells[r] : Trees.getcell(rows_tree, r)) for (r, _) in uncovered_rows],
                    [as_piece(Trees.getcell(columns_tree, c)) for (c, _) in uncovered_columns])
    areas    = vcat(areas, last.(uncovered_rows), last.(uncovered_columns))
    parents  = isnothing(parents) ? [collect(eachindex(regridder.dst_areas))] : parents
    parents  = [[vcat(row_parents[rows], row_parents[first.(uncovered_rows)], zeros(Int, length(uncovered_columns))) for row_parents in parents]...,
                vcat(columns, zeros(Int, length(uncovered_rows)), first.(uncovered_columns))]
    return polygons, areas, parents
end

# A cell as a piece: a polygon whose ring is a `Vector` of points, as the intersections are.
as_piece(cell) = GI.Polygon([GI.LinearRing(collect(GI.getpoint(GI.getexterior(cell))))])

# The cells the pieces `indices` leave partly uncovered, with the area they leave.
function uncovered(indices, piece_areas, cell_areas)
    covered = zeros(eltype(cell_areas), length(cell_areas))
    for (piece, c) in enumerate(indices)
        covered[c] += piece_areas[piece]
    end
    return [(c, cell_areas[c] - covered[c]) for c in eachindex(cell_areas) if cell_areas[c] - covered[c] > 1e-10 * cell_areas[c]]
end

function center(polygon)
    points = collect(GI.getpoint(GI.getexterior(polygon)))
    x, y, z = sum(first(points) == last(points) ? points[1:end-1] : points)
    return atand(y, x), atand(z, hypot(x, y))
end

function intersected_exchange_grid(grids::Tuple, layouts)
    radii = Tuple(Float64(horizontal_cells(grid).radius) for grid in grids)
    all(==(first(radii)), radii) || throw(ArgumentError("the grids of an exchange grid must lie on one sphere, found radii $radii"))
    sphere = GOCore.Spherical(; radius = first(radii))
    cells  = map(cpu_cells, grids)

    polygons, areas, interior_parents = overlay(sphere, cells[1], nothing, cells[2])
    for grid_cells in cells[3:end]
        polygons, areas, interior_parents = overlay(sphere, polygons, interior_parents, grid_cells)
    end

    # An element in a cell its grid fills from another (the redundant half of a fold row) belongs to that grid's halos.
    parents   = [[c > 0 ? layouts[k].interior[c] : 0 for c in interior_parents[k]] for k in eachindex(grids)]
    halo_grid = zeros(Int, length(polygons))
    for (k, layout) in enumerate(layouts), n in eachindex(polygons)
        c = interior_parents[k][n]
        if c > 0 && layout.filled_from[layout.interior[c]] != c
            halo_grid[n] = k
        end
    end

    # Each cell of a grid's halos enters with copies of the elements in the interior cell it is filled from.
    originals = length(polygons)
    for (k, layout) in enumerate(layouts)
        in_interior = falses(length(layout.filled_from))
        in_interior[layout.interior] .= true
        halo_cells = [Int[] for c in layout.interior]
        for (cell, c) in enumerate(layout.filled_from)
            if c > 0 && !in_interior[cell]
                push!(halo_cells[c], cell)
            end
        end

        for n in 1:originals
            c = interior_parents[k][n]
            if c > 0 && (halo_grid[n] == 0 || halo_grid[n] == k)
                for cell in halo_cells[c]
                    push!(polygons, polygons[n])
                    push!(areas, areas[n])
                    push!(halo_grid, k)
                    for other in eachindex(parents)
                        push!(parents[other], other == k ? cell : parents[other][n])
                    end
                end
            end
        end
    end

    FT       = eltype(first(grids))
    centers  = map(center, polygons)
    exchange = UnstructuredSurfaceGrid(architecture(first(grids)), FT.(first.(centers)), FT.(last.(centers)), FT.(areas), polygons)
    return exchange, Tuple(parents), halo_grid
end
