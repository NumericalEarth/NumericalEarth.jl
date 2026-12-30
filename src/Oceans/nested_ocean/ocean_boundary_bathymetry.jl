#####
##### Blending a nested ocean's bathymetry toward its parent's along the open sides
#####

using Oceananigans: instantiated_location
using Oceananigans.Fields: interpolate!
using Oceananigans.Grids: OrthogonalSphericalShellGrid
using Oceananigans.ImmersedBoundaries: AGFBIBG, GridFittedBottom, PartialCellBottom, bottom_height_field, has_active_cells_map,
                                       has_active_z_columns, underlying_grid

interpolate_bottom_height!(field, bottom_height, grid) = interpolate!(field, bottom_height)

# A seafloor on a curvilinear grid is taken to be on the grid of `field`, and is averaged to its points
function interpolate_bottom_height!(field, bottom_height, ::OrthogonalSphericalShellGrid)
    ℓx, ℓy, _ = instantiated_location(field)
    launch!(architecture(field), field.grid, size(field)[1:2], _interpolate_bottom_height!, field, field.grid, bottom_height, ℓx, ℓy)
    return field
end

@kernel function _interpolate_bottom_height!(field, grid, bottom_height, ℓx, ℓy)
    i, j = @index(Global, NTuple)
    if ℓx isa Face
        @inbounds field[i, j, 1] = ℑxᶠᵃᵃ(i, j, 1, grid, bottom_height)
    elseif ℓy isa Face
        @inbounds field[i, j, 1] = ℑyᵃᶠᵃ(i, j, 1, grid, bottom_height)
    else
        @inbounds field[i, j, 1] = bottom_height[i, j, 1]
    end
end

blend_parent_bathymetry(grid, parent_bottom_height, sides; kw...) = grid
blend_parent_bathymetry(grid::AGFBIBG, ::Nothing,   sides; kw...) = grid

# The child's bottom blended toward the parent's with a raised cosine within `width` cells (at least 2) of `sides`
function blend_parent_bathymetry(grid::AGFBIBG, parent_bottom_height, sides; width, minimum_depth)
    width > 0 || return grid
    width = max(width, 2)
    validate_band_width(grid, sides, width, "bathymetry_blend_width")

    bottom_height = Field{Center, Center, Nothing}(underlying_grid(grid))
    set!(bottom_height, bottom_height_field(grid))

    parent_height = Field{Center, Center, Nothing}(underlying_grid(grid))
    interpolate_bottom_height!(parent_height, parent_bottom_height, parent_bottom_height.grid)

    Nx, Ny, _ = size(grid)
    west  = :west  ∈ sides
    east  = :east  ∈ sides
    south = :south ∈ sides
    north = :north ∈ sides
    arch  = architecture(grid)

    launch!(arch, underlying_grid(grid), :xy, _blend_parent_bathymetry!, bottom_height, parent_height, width, Nx, Ny,
            west, east, south, north, convert(eltype(grid), minimum_depth))

    # South and north first, so that the corners end up level with both of their neighbors
    launch!(arch, underlying_grid(grid), :xy, _level_boundary_cells!, bottom_height, Val(2), Ny, south, north)
    launch!(arch, underlying_grid(grid), :xy, _level_boundary_cells!, bottom_height, Val(1), Nx, west, east)

    immersed_boundary = with_bottom_height(grid.immersed_boundary, bottom_height)

    return ImmersedBoundaryGrid(underlying_grid(grid), immersed_boundary;
                                active_cells_map = has_active_cells_map(grid),
                                active_z_columns = has_active_z_columns(grid))
end

with_bottom_height(ib::GridFittedBottom, bottom_height) = GridFittedBottom(bottom_height, ib.immersed_condition)
with_bottom_height(ib::PartialCellBottom, bottom_height) = PartialCellBottom(bottom_height, ib.minimum_fractional_cell_height)

@kernel function _blend_parent_bathymetry!(bottom_height, parent_bottom_height, width, Nx, Ny, west, east, south, north, minimum_depth)
    i, j = @index(Global, NTuple)

    # Distance in cells from the nearest open side; `width` (zero weight) away from them
    d = min(ifelse(west,   i - 1, width), 
            ifelse(east,  Nx - i, width),
            ifelse(south,  j - 1, width), 
            ifelse(north, Ny - j, width), width)

    FT = eltype(bottom_height)
    w = (1 + cospi(convert(FT, max(d - 1, 0)) / (width - 1))) / 2

    @inbounds begin
        h = bottom_height[i, j, 1]
        hᵦ = parent_bottom_height[i, j, 1]
        wet = (h < 0) & (hᵦ < 0)
        bottom_height[i, j, 1] = ifelse(wet & (d < width), min(-minimum_depth, (1 - w) * h + w * hᵦ), h)
    end
end

# Level the boundary cells of the sides normal to `dimension`, `N` cells apart, with their inward neighbors
@kernel function _level_boundary_cells!(bottom_height, dimension, N, left_open, right_open)
    i, j = @index(Global, NTuple)
    n, s = horizontal_indices(dimension, i, j) # swapping (i, j) is its own inverse

    @inbounds begin
        n′ = ifelse(n == 1, 2, N - 1)
        boundary_cell = (left_open & (n == 1)) | (right_open & (n == N))
        h = bottom_height[i, j, 1]
        h′ = bottom_height[horizontal_indices(dimension, n′, s)..., 1]
        bottom_height[i, j, 1] = ifelse(boundary_cell & (h < 0) & (h′ < 0), h′, h)
    end
end
