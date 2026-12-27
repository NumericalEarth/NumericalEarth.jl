#####
##### A river network: the mouth each piece of land drains to
#####

"""
    RiverNetwork

The mouths the water of the land drains to, gathered on the cells of a latitude-longitude `grid`: `fraction[c, m]` is
the fraction of the area of cell `c` (numbered column-major) that drains to mouth `m`, and `mouths` holds the longitude
`λ` and latitude `φ` of each mouth.
"""
struct RiverNetwork{G, F, M}
    grid     :: G
    fraction :: F
    mouths   :: M
end

"""
$(SIGNATURES)

The `RiverNetwork` of `drainage_direction`, a local drainage direction field in the PCRaster convention: the keypad code
(`1`–`9`) of the neighbor each cell drains to, `5` for a pit and `NaN` over the ocean. Each cell is followed downstream
to the end of its catchment, its mouth: a pit, or the last cell before the ocean. The mouths are gathered on a
latitude-longitude grid of `resolution` degrees, which must divide the field's grid into whole cells.
"""
function RiverNetwork(drainage_direction; resolution = 1/2)
    grid   = drainage_direction.grid
    arch   = architecture(grid)
    Nx, Ny = size(grid, 1), size(grid, 2)

    downstream = on_architecture(arch, zeros(Int, Nx, Ny))
    launch!(arch, grid, :xy, _downstream_cell!, downstream, drainage_direction, grid)

    # Each jump doubles the distance a cell points downstream, so log₂ of the number of cells reaches every mouth
    next = similar(downstream)
    for jump in 1:ceil(Int, log2(Nx * Ny))
        launch!(arch, grid, :xy, _jump_downstream!, next, downstream)
        downstream, next = next, downstream
    end

    cpu_grid = on_architecture(CPU(), grid)
    mouth    = Array(downstream)
    land     = .!isnan.(Array(interior(drainage_direction))[:, :, 1])
    λ        = λnodes(cpu_grid, Center())
    φ        = φnodes(cpu_grid, Center())

    n = round(Int, resolution / (λ[2] - λ[1]))
    if Nx % n != 0 || Ny % n != 0
        throw(ArgumentError("a resolution of $resolution degrees does not divide the $Nx × $Ny drainage directions into whole cells"))
    end
    Nxⁿ, Nyⁿ     = Nx ÷ n, Ny ÷ n
    longitude    = Float64.(Oceananigans.Grids.x_domain(cpu_grid))
    latitude     = Float64.(Oceananigans.Grids.y_domain(cpu_grid))
    network_grid = LatitudeLongitudeGrid(CPU(); size = (Nxⁿ, Nyⁿ), longitude, latitude,
                                         topology = (topology(grid, 1), Bounded, Flat))

    mouth_pixels         = unique(mouth[land])
    mouth_number         = zeros(Int32, Nx * Ny)
    mouth_number[mouth_pixels] .= 1:length(mouth_pixels)

    cells     = Int[]
    numbers   = Int[]
    areas     = Float64[]
    cell_area = zeros(Nxⁿ * Nyⁿ)
    for j in 1:Ny, i in 1:Nx
        c = (i - 1) ÷ n + 1 + (j - 1) ÷ n * Nxⁿ
        A = Azᶜᶜᶜ(i, j, 1, cpu_grid)
        cell_area[c] += A
        if land[i, j]
            push!(cells, c)
            push!(numbers, mouth_number[mouth[i, j]])
            push!(areas, A)
        end
    end
    fraction = sparse(cells, numbers, areas ./ cell_area[cells], Nxⁿ * Nyⁿ, length(mouth_pixels))

    mouth_indices = CartesianIndices((Nx, Ny))[mouth_pixels]
    mouths = (λ = [Float64(λ[I[1]]) for I in mouth_indices],
              φ = [Float64(φ[I[2]]) for I in mouth_indices])

    return RiverNetwork(network_grid, fraction, mouths)
end

@kernel function _downstream_cell!(downstream, drainage_direction, grid)
    i, j = @index(Global, NTuple)
    Nx, Ny = size(grid, 1), size(grid, 2)

    @inbounds begin
        d = drainage_direction[i, j, 1]
        n = unsafe_trunc(Int, ifelse(isnan(d), 5, d))

        # The keypad: 1, 4, 7 point west and 3, 6, 9 east; 1, 2, 3 point south and 7, 8, 9 north
        i′ = i + (n - 1) % 3 - 1
        i′ = ifelse(topology(grid, 1) === Periodic, mod1(i′, Nx), clamp(i′, 1, Nx))
        j′ = clamp(j + (n - 1) ÷ 3 - 1, 1, Ny)

        # A cell that drains into the ocean ends its catchment, as a pit does
        ends = isnan(drainage_direction[i′, j′, 1])
        downstream[i, j] = ifelse(ends, i + (j - 1) * Nx, i′ + (j′ - 1) * Nx)
    end
end

@kernel function _jump_downstream!(next, downstream)
    i, j = @index(Global, NTuple)
    @inbounds next[i, j] = downstream[downstream[i, j]]
end

"""
$(SIGNATURES)

The `RiverNetwork` the water of `land` drains through: GloFAS's, built from its drainage directions. A land with a
network of its own extends this function.
"""
river_network(land) = RiverNetwork(Field(Metadatum(:drainage_direction; dataset = GloFASStaticMaps())))

Base.summary(network::RiverNetwork) = string("RiverNetwork with ", length(network.mouths.λ), " mouths on ", summary(network.grid))
