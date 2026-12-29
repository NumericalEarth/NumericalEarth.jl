#####
##### The exchange grid: where every coupling computes
#####

"""
$(SIGNATURES)

The exchange grid of the participants' `grids` and, for each, `(; interpolation_indices, to_grid)`: the cell of the grid
each piece of the exchange grid lies in, and the regridder from the exchange grid to every cell of the grid, halos
included; `nothing` for a grid that is the exchange grid. Participants whose grids have the same horizontal cells
(`same_horizontal_cells`) share one. A single grid is its own exchange grid; several are overlaid by
ConservativeRegridding into an `UnstructuredSurfaceGrid` of pieces covering their union.
"""
function exchange_grid(grids::Tuple)
    distinct_grids = []
    for grid in grids
        if !any(same_horizontal_cells.(distinct_grids, Ref(grid)))
            push!(distinct_grids, grid)
        end
    end

    if length(distinct_grids) == 1
        return first(distinct_grids), Tuple(nothing for grid in grids)
    end

    exchange, distinct_regridders = intersected_exchange_grid(Tuple(distinct_grids))
    regridders = ()
    for grid in grids
        n          = findfirst(same_horizontal_cells.(distinct_grids, Ref(grid)))
        regridders = (regridders..., distinct_regridders[n])
    end
    return exchange, regridders
end

"""
$(SIGNATURES)

The cells of the parent array of `grid`, halos included, in column-major order: `filled_from`, the interior cell each
holds a copy of after the halo filling (`0` for a cell the filling leaves alone or computes, as at a pole),
`interior`, the parent index of each interior cell, numbered in the same order, and `interior_size`.
"""
function parent_cells(grid)
    square_roots = Field{Center, Center, Nothing}(on_architecture(CPU(), grid), Float64)
    N = length(interior(square_roots))
    # A halo the filling computes, as at a pole, combines interior values: integers can combine into a cell number,
    # square roots of different integers do not combine into the square root of one
    interior(square_roots) .= sqrt.(reshape(1:N, size(interior(square_roots))))
    square_roots_before_filling = copy(vec(parent(square_roots)))
    fill_halo_regions!(square_roots)
    square_roots_after_filling = vec(parent(square_roots))

    interior_cells = findall(>(0), square_roots_before_filling)
    filled_from    = zeros(Int, length(square_roots_after_filling))
    for (cell, square_root) in enumerate(square_roots_after_filling)
        number = round(Int, square_root^2)
        if 1 ≤ number ≤ N && sqrt(number) == square_root
            filled_from[cell] = number
        end
    end
    return (; filled_from, interior = interior_cells, interior_size = size(interior(square_roots))[1:2])
end

#####
##### Intersections and regridders, by ConservativeRegridding
#####

cpu_cells(grid) = grid
cpu_cells(grid::UnstructuredSurfaceGrid) = grid.polygons
function cpu_cells(grid::AbstractGrid)
    cpu_grid  = underlying_grid(on_architecture(CPU(), grid))
    # TODO: ConservativeRegridding's Oceananigans extension should make `compute_cell_matrix` public.
    extension = Base.get_extension(ConservativeRegridding, :ConservativeRegriddingOceananigansExt)
    vertices  = convert.(Tuple{Float64, Float64}, extension.compute_cell_matrix(cpu_grid))
    return GeometryOps.UnitSphereFromGeographic().(vertices)
end

#####
##### The pieces of the exchange grid
#####

function intersected_exchange_grid(grids::Tuple)
    oceananigans_grids = ()
    radii              = ()
    for grid in grids
        if grid isa AbstractGrid
            oceananigans_grids = (oceananigans_grids..., grid)
            radii              = (radii..., Float64(underlying_grid(grid).radius))
        end
    end
    all(==(first(radii)), radii) || throw(ArgumentError("the grids of an exchange grid must lie on one sphere, found radii $radii"))
    sphere  = GOCore.Spherical(; radius = first(radii))
    layouts = map(parent_cells, grids)

    first_grid_cells = [[c] for c in eachindex(first(layouts).interior)]
    pieces = overlay(sphere, cpu_cells(grids[1]), first_grid_cells, cpu_cells(grids[2]))
    for grid in grids[3:end]
        pieces = overlay(sphere, [piece.polygon for piece in pieces], [piece.interior_cells for piece in pieces], cpu_cells(grid))
    end

    # The second half of a fold row repeats the first half: its pieces are left out.
    kept_pieces = []
    for piece in pieces
        repeated = false
        for (c, layout) in zip(piece.interior_cells, layouts)
            if c > 0
                parent_cell = layout.interior[c]
                if layout.filled_from[parent_cell] != c
                    repeated = true
                end
            end
        end
        if !repeated
            push!(kept_pieces, piece)
        end
    end
    
    pieces = kept_pieces

    reference   = first(oceananigans_grids)
    FT          = eltype(reference)
    longitudes  = FT[]
    latitudes   = FT[]
    piece_areas = FT[]
    for piece in pieces
        longitude, latitude = center(piece.polygon)
        push!(longitudes,  longitude)
        push!(latitudes,   latitude)
        push!(piece_areas, piece.area)
    end
    polygons = [piece.polygon for piece in pieces]
    exchange = UnstructuredSurfaceGrid(architecture(reference), longitudes, latitudes, piece_areas, polygons; radius = sphere.radius)

    areas      = Array(exchange.Az)
    regridders = ()
    for k in eachindex(grids)
        regridders = (regridders..., exchange_regridders(pieces, areas, layouts[k], k, architecture(exchange)))
    end
    return exchange, regridders
end

"""
$(SIGNATURES)

The pieces covering the union of `cells` and `new_cells`: their intersections, then what each side leaves uncovered, as a
piece of its own. A piece is `(; polygon, area, interior_cells)`: `interior_cells` lists, for each grid so far, the
interior cell the piece lies in (`0` outside the grid); `interior_cells[r]` lists them for `cells[r]`.
"""
function overlay(sphere, cells, interior_cells, new_cells)
    regridder      = Regridder(sphere, cells, new_cells; intersection_operator = IntersectionGridOperator(sphere))
    cells_tree     = Trees.treeify(sphere, cells)
    new_cells_tree = Trees.treeify(sphere, new_cells)
    rows, columns, polygons = findnz(regridder.intersections)

    pieces            = []
    cells_covered     = zeros(length(regridder.dst_areas))
    new_cells_covered = zeros(length(regridder.src_areas))
    for i in eachindex(polygons)
        r    = rows[i]
        c    = columns[i]
        area = GeometryOps.area(sphere, polygons[i])
        push!(pieces, (polygon = polygons[i], area = area, interior_cells = vcat(interior_cells[r], c)))
        cells_covered[r]     += area
        new_cells_covered[c] += area
    end

    for r in eachindex(cells_covered)
        left = regridder.dst_areas[r] - cells_covered[r]
        if left > 1e-10 * regridder.dst_areas[r]
            ring = GI.LinearRing(collect(GI.getpoint(GI.getexterior(Trees.getcell(cells_tree, r)))))
            push!(pieces, (polygon = GI.Polygon([ring]), area = left, interior_cells = vcat(interior_cells[r], 0)))
        end
    end

    outside = zeros(Int, length(first(interior_cells)))
    for c in eachindex(new_cells_covered)
        left = regridder.src_areas[c] - new_cells_covered[c]
        if left > 1e-10 * regridder.src_areas[c]
            ring = GI.LinearRing(collect(GI.getpoint(GI.getexterior(Trees.getcell(new_cells_tree, c)))))
            push!(pieces, (polygon = GI.Polygon([ring]), area = left, interior_cells = vcat(outside, c)))
        end
    end

    return pieces
end

function center(polygon)
    points = collect(GI.getpoint(GI.getexterior(polygon)))
    if first(points) == last(points)
        corners = points[1:end-1]
    else
        corners = points
    end
    x, y, z = sum(corners)
    return atand(y, x), atand(z, hypot(x, y))
end

# `interpolation_indices[n]` is the `(i, j)` on the grid that piece `n` lies in, `(0, 0)` outside the grid. To the grid,
# every cell of the parent array, halos included, takes the area mean of the pieces in the interior cell it holds.
function exchange_regridders(pieces, areas, layout, k, architecture)
    N = length(pieces)
    M = length(layout.filled_from)

    interior_indices      = CartesianIndices(layout.interior_size)
    interpolation_indices = fill((0, 0), N)
    pieces_in_cell        = [Int[] for c in eachindex(layout.interior)]
    for (n, piece) in enumerate(pieces)
        c = piece.interior_cells[k]
        if c > 0
            interpolation_indices[n] = Tuple(interior_indices[c])
            push!(pieces_in_cell[c], n)
        end
    end

    rows, columns, intersections = Int[], Int[], eltype(areas)[]
    for cell in 1:M
        c = layout.filled_from[cell]
        if c > 0
            for n in pieces_in_cell[c]
                push!(rows, cell)
                push!(columns, n)
                push!(intersections, areas[n])
            end
        end
    end

    to_grid           = sparse(rows, columns, intersections, M, N)
    covered           = vec(sum(to_grid; dims = 2))
    destination_areas = replace(covered, 0 => 1)
    return (interpolation_indices = on_architecture(architecture, interpolation_indices),
            to_grid               = on_architecture(architecture, Regridder(to_grid, destination_areas, areas, zeros(M), zeros(N))))
end
