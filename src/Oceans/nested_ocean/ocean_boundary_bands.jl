#####
##### Boundary bands: the parent ocean interpolated to the child grid along each open side
#####

using Oceananigans.Grids: AbstractGrid, CommunicatingSide, TwoSided, λnode, φnode, ξnode, ηnode
using Oceananigans.Utils: KernelParameters

using ..NestedModels: query_source

boundary_dimension(side) = side ∈ (:west, :east) ? 1 : 2

# The (i, j) of the point `n` across and `s` along a side normal to dimension `Dim`
@inline horizontal_indices(::Val{Dim}, n, s) where Dim = Dim == 1 ? (n, s) : (s, n)

# The boundary face for a boundary-normal velocity, the first interior cell otherwise
function boundary_index(grid, ℓ, side)
    dimension = boundary_dimension(side)
    return side ∈ (:west, :south) ? 1 : length(ℓ, topology(grid, dimension)(), size(grid, dimension))
end

# The indices along one direction at which a field samples the parent: its interior, extended into the halo across a rank seam
function sampled_index_bounds(ℓ, T, N, axis)
    first_index = T <: TwoSided{<:CommunicatingSide}        ? first(axis) : 1
    last_index  = T <: TwoSided{<:Any, <:CommunicatingSide} ? last(axis)  : length(ℓ, T(), N)
    return (first_index, last_index)
end

function sampled_index_bounds(field, loc) 
    N = size(field.grid)
    T = topology(field.grid)
    return map(sampled_index_bounds, loc, T, N, axes(field.data)[1:length(loc)])
end

function band_range(grid, ℓ, side, width)
    N = boundary_index(grid, ℓ, side)
    return side ∈ (:west, :south) ? (1:width) : (N - width + 1:N)
end

# The parent at two times on one band of the child grid; without boundary conditions, since only some ranks build it
function boundary_band(grid, loc, side, width, time)
    dimension = boundary_dimension(side)
    normal_range = band_range(grid, loc[dimension], side, width)
    indices = dimension == 1 ? (normal_range, Colon(), Colon()) : (Colon(), normal_range, Colon())
    return FieldTimeSeries(loc, grid, [time - 1, time]; indices, boundary_conditions = nothing)
end

#####
##### Sampling the parent
#####

# A z★ child samples the parent at its reference depth `rnode`, since its `znode` rises with η above the parent's top
@inline parent_node(i, j, k, grid, ℓx, ℓy, ℓz) = (ξnode(i, j, k, grid, ℓx, ℓy, ℓz), 
                                                  ηnode(i, j, k, grid, ℓx, ℓy, ℓz),
                                                  rnode(i, j, k, grid, ℓx, ℓy, ℓz))

@inline parent_node(i, j, k, grid, ℓx, ℓy, ℓz::Nothing) = (ξnode(i, j, k, grid, ℓx, ℓy, ℓz), 
                                                           ηnode(i, j, k, grid, ℓx, ℓy, ℓz))

# Halo points beyond a wall take the nearest interior point's value; across a rank seam they are sampled in place
function sample_parent!(field, loc, source, time)
    grid = field.grid
    ranges = axes(field.data)[1:3]
    kernel_parameters = KernelParameters(length.(ranges), first.(ranges) .- 1)
    bounds = sampled_index_bounds(field, loc)
    launch!(architecture(field), grid, kernel_parameters, _sample_parent!, field, grid, loc, bounds, source, source.grid, time)
    return field
end

@kernel function _sample_parent!(field, grid, loc, bounds, source, source_grid, time)
    i, j, k = @index(Global, NTuple)
    i′ = clamp(i, bounds[1]...)
    j′ = clamp(j, bounds[2]...)
    k′ = clamp(k, bounds[3]...)
    X = parent_node(i′, j′, k′, grid, loc...)
    @inbounds field[i, j, k] = query_source(source, source_grid, X, loc, time, i′, j′, k′, grid)
end

# The parent's mean over its own levels above its seafloor `bottom_height`, zero where it is dry
function sample_parent_depth_mean!(field, loc, source, bottom_height, time)
    grid = field.grid
    ranges = axes(field.data)[1:2]
    kernel_parameters = KernelParameters(length.(ranges), first.(ranges) .- 1)
    bounds = sampled_index_bounds(field, loc[1:2])
    launch!(architecture(field), grid, kernel_parameters, _sample_parent_depth_mean!, field, grid, loc, bounds, source,
            source.grid, bottom_height, time)
    return field
end

@kernel function _sample_parent_depth_mean!(field, grid, loc, bounds, source, source_grid, bottom_height, time)
    i, j = @index(Global, NTuple)
    i′ = clamp(i, bounds[1]...)
    j′ = clamp(j, bounds[2]...)
    λ = λnode(i′, j′, 1, grid, loc[1], loc[2], Center())
    φ = φnode(i′, j′, 1, grid, loc[1], loc[2], Center())
    zᵇ = @inbounds bottom_height[i′, j′, 1]

    U = zero(grid)
    H = zero(grid)
    for k in 1:size(source_grid, 3)
        z = rnode(1, 1, k, source_grid, Center(), Center(), Center())
        Δ = Δz(1, 1, k, source_grid, Center(), Center(), Center())
        u = query_source(source, source_grid, (λ, φ, z), loc, time, i′, j′, 1, grid)
        wet = z > zᵇ
        U += ifelse(wet, u * Δ, zero(U))
        H += ifelse(wet, Δ, zero(H))
    end

    @inbounds field[i, j, 1] = U / max(H, eps(H))
end
