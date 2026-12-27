#####
##### Rivers that carry the runoff of a land to the ocean
#####

"""
    RoutedRivers

Rivers that carry the `runoff` of a land to the ocean on `grid`: computed each time it is read, from the runoff the land
shed over its last step, in kg m⁻² s⁻¹ of the ocean's cells.
"""
struct RoutedRivers{G, C, R}
    grid   :: G
    clock  :: C
    runoff :: R
end

"""
$(SIGNATURES)

`RoutedRivers` from `land` to `ocean`. The land sheds its runoff per unit of the land area the coupler gives it,
`min(ℵˡᵃ, 1 − ℵᵒᶜ)` of its cell, with `ℵᵒᶜ` the ocean's fraction of the cell, measured once from the overlay of the two
grids. Each cell of the land drains through `network` to the mouths of the catchments it overlaps, by the area of each
it covers, or, where the network has no land, from its own center; cells the ocean covers whole are left out. A mouth
lands on the nearest wet cell of the ocean and spreads over the wet cells within `spread_radius` degrees of it, at most
`maximum_spread_cells`, each taking a share proportional to its water column, capped at `maximum_weighting_depth` (m).
The land's cells are measured on the sphere, as the exchange grid measures them, and the ocean's by their `Az`: the
water the land sheds, `runoff min(ℵˡᵃ, 1 − ℵᵒᶜ) A` summed over its cells, reaches the ocean whole. The routing is
instantaneous, and endorheic basins drain to the ocean nearest to their end.
"""
function RoutedRivers(land, ocean;
                      network = river_network(land),
                      spread_radius = 1.2,
                      maximum_spread_cells = nothing,
                      maximum_weighting_depth = 50)

    R          = runoff(land)
    ℵˡᵃ        = surface_state(land).area_fraction
    ℵᵒᶜ        = surface_state(ocean).area_fraction
    land_grid  = R.grid
    ocean_grid = ℵᵒᶜ.grid
    arch       = architecture(ocean_grid)
    sphere     = GOCore.Spherical(; radius = Float64(underlying_grid(ocean_grid).radius))
    Nx, Ny     = size(ocean_grid, 1), size(ocean_grid, 2)

    # The second half of a fold row repeats the first half
    wet, area, depth = wet_area_and_depth(ocean_grid)
    ocean_fraction   = Array(interior(compute!(Field(ℵᵒᶜ))))[:, :, 1]
    layout = parent_cells(ocean_grid)
    for (c, parent_cell) in enumerate(layout.interior)
        if layout.filled_from[parent_cell] != c
            wet[c] = false
            ocean_fraction[c] = 0
        end
    end

    # The area of each land cell, the ocean's fraction of it, and the cells the ocean leaves some land in
    land_cells    = cpu_cells(land_grid)
    land_ocean    = Regridder(sphere, land_cells, cpu_cells(ocean_grid))
    land_area     = land_ocean.dst_areas
    wet_fraction  = (land_ocean.intersections * vec(ocean_fraction)) ./ land_area
    # a cell the ocean covers whole, but for round-off
    draining      = wet_fraction .< 1 - sqrt(eps())

    # The share of the water of each draining land cell that reaches each mouth
    overlap  = Regridder(sphere, land_cells, cpu_cells(network.grid))
    drainage = overlap.intersections * network.fraction
    drained  = vec(sum(drainage; dims = 2))
    cells, mouth_numbers, shares = findnz(drainage)
    kept          = draining[cells]
    cells         = cells[kept]
    mouth_numbers = mouth_numbers[kept]
    shares        = shares[kept] ./ drained[cells]

    mouth_λ    = copy(network.mouths.λ)
    mouth_φ    = copy(network.mouths.φ)
    land_tree  = Trees.treeify(sphere, land_cells)
    for cell in findall(draining .& iszero.(drained))
        λ, φ = center(Trees.getcell(land_tree, cell))
        push!(mouth_λ, λ)
        push!(mouth_φ, φ)
        push!(cells, cell)
        push!(mouth_numbers, length(mouth_λ))
        push!(shares, 1)
    end
    land_to_mouth = sparse(cells, mouth_numbers, shares, length(drained), length(mouth_λ))

    # The share of the water of each mouth that reaches each ocean cell
    ocean_cells = wet_cells(wet, on_architecture(CPU(), underlying_grid(ocean_grid)))
    cell_size   = (360 / Nx + 180 / Ny) / 2

    mouths, targets, target_shares = Int[], Int[], Float64[]
    for m in unique(mouth_numbers)
        λ, φ    = mouth_λ[m], mouth_φ[m]
        reach   = cell_size
        nearest = nearest_wet_cell(ocean_cells, λ, φ, reach)
        while last(nearest) ≥ reach^2
            reach  *= 2
            nearest = nearest_wet_cell(ocean_cells, λ, φ, reach)
        end

        footprint = spread_target_cells(ocean_cells, λ, φ, reach + spread_radius, spread_radius, maximum_spread_cells, nearest)
        depths    = [min(depth[i, j], maximum_weighting_depth) for (i, j) in footprint]
        for ((i, j), depth_share) in zip(footprint, depths)
            push!(mouths, m)
            push!(targets, i + (j - 1) * Nx)
            push!(target_shares, depth_share / sum(depths))
        end
    end
    mouth_to_ocean = sparse(mouths, targets, target_shares, length(mouth_λ), Nx * Ny)

    # Grouped by ocean cell, the land cells each takes water from and the weight that turns their runoff into its own
    land_indices = CartesianIndices(parent_cells(land_grid).interior_size)
    cells, targets, shares = findnz(land_to_mouth * mouth_to_ocean)
    routing = sparse(cells, targets, shares .* land_area[cells] ./ area[targets], length(land_indices), Nx * Ny)

    FT      = eltype(ocean_grid)
    land_i  = on_architecture(arch, [land_indices[cell][1] for cell in routing.rowval])
    land_j  = on_architecture(arch, [land_indices[cell][2] for cell in routing.rowval])
    contribution_wet_fraction = on_architecture(arch, convert.(FT, wet_fraction[routing.rowval]))
    offsets = on_architecture(arch, routing.colptr)
    weights = on_architecture(arch, convert.(FT, routing.nzval))

    operation = KernelFunctionOperation{Center, Center, Nothing}(routed_runoff, ocean_grid, R, ℵˡᵃ, offsets, land_i, land_j,
                                                                 contribution_wet_fraction, weights)
    return RoutedRivers(ocean_grid, Clock(ocean_grid), Field(operation))
end

@inline function routed_runoff(i, j, k, grid, R, ℵˡᵃ, offsets, land_i, land_j, ℵᵒᶜ, weights)
    c = i + (j - 1) * size(grid, 1)
    J = zero(grid)
    @inbounds for n in offsets[c]:(offsets[c + 1] - 1)
        iˡ = land_i[n]
        jˡ = land_j[n]
        J += weights[n] * R[iˡ, jˡ, 1] * min(ℵˡᵃ[iˡ, jˡ, 1], 1 - ℵᵒᶜ[n])
    end
    return J
end

EarthSystemModels.surface_state(rivers::RoutedRivers) = (; runoff = rivers.runoff)
EarthSystemModels.adopt_clock(rivers::RoutedRivers, clock) = EarthSystemModels.reclock(rivers, clock)

Oceananigans.TimeSteppers.time_step!(rivers::RoutedRivers, Δt) = tick!(rivers.clock, Δt)

Oceananigans.prognostic_state(rivers::RoutedRivers) = (; clock = prognostic_state(rivers.clock))
function Oceananigans.restore_prognostic_state!(rivers::RoutedRivers, state)
    restore_prognostic_state!(rivers.clock, state.clock)
    return rivers
end

Oceananigans.restore_prognostic_state!(rivers::RoutedRivers, ::Nothing) = rivers

Base.summary(rivers::RoutedRivers) = string("RoutedRivers on ", summary(rivers.grid))
Base.show(io::IO, rivers::RoutedRivers) = print(io, summary(rivers), '\n', "└── runoff: ", summary(rivers.runoff))
