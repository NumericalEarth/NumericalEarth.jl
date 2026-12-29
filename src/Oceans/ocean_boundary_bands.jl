#####
##### Boundary bands: the parent ocean sampled onto the child grid along each open side
#####

using Oceananigans.Architectures: CPU, on_architecture
using Oceananigans.Fields: Field, interpolate, location
using Oceananigans.Grids: AbstractGrid, Center, Closed, Connected, Face, Open, OrthogonalSphericalShellGrid, TwoSided, halo_size,
                          inactive_cell, new_data, topology, validate_indices, λnode, φnode, rnode, ξnode, ηnode
using Oceananigans.Operators: Δz, rotation_angle
using Oceananigans.OutputReaders: FlavorOfFTS
using Oceananigans.Utils: KernelParameters, launch!
using KernelAbstractions: @kernel, @index

const lateral_sides = (:west, :east, :south, :north)

boundary_dimension(side) = side ∈ (:west, :east) ? 1 : 2

# The (i, j) of the point at index `normal` across and `along` along a side normal to dimension `Dim`
@inline horizontal_indices(::Val{1}, normal, along) = (normal, along)
@inline horizontal_indices(::Val{2}, normal, along) = (along, normal)

# The times of the two parent states the bands hold, mutable so that the boundary conditions follow them
mutable struct ParentTimes{FT}
    previous :: FT
    current  :: FT
end

time_bounds(times::ParentTimes) = (times.previous, times.current)
time_bounds(times::Tuple) = times

# The parent at two times on one band of the child grid
struct BoundaryBand{F, T}
    previous :: F
    current  :: F
    times    :: T
end

# Kernels see the times as they are at launch.
Adapt.adapt_structure(to, band::BoundaryBand) =
    BoundaryBand(adapt(to, band.previous), adapt(to, band.current), time_bounds(band.times))

Oceananigans.Architectures.on_architecture(to, band::BoundaryBand) =
    BoundaryBand(on_architecture(to, band.previous), on_architecture(to, band.current), band.times)

# Linear in time between the band's two states, holding the nearer one outside them
@inline function band_value(band::BoundaryBand, i, j, k, time)
    t₀, t₁ = time_bounds(band.times)
    Δt = t₁ - t₀
    w = clamp((time.time - t₀) / Δt, zero(Δt), one(Δt))
    w = ifelse(Δt > 0, w, one(w))
    ψ₀ = @inbounds band.previous[i, j, k]
    ψ₁ = @inbounds band.current[i, j, k]
    return ψ₀ + w * (ψ₁ - ψ₀)
end

# The boundary face for a boundary-normal velocity, the first interior cell otherwise
last_index(::Face, N)   = N + 1
last_index(::Center, N) = N

boundary_index(ℓ, side, N) = side ∈ (:west, :south) ? 1 : last_index(ℓ, N)

# Whether the left and right ends of a direction with topology `T` are seams with a neighboring rank.
rank_seams(::Type{TwoSided{L, R}}) where {L, R} = (L === Connected, R === Connected)
rank_seams(T) = (false, false)

# The interior points along a direction, extended into the halo across a rank seam
function parent_index_bounds(ℓ, T, N, axis)
    left_seam, right_seam = rank_seams(T)
    return (left_seam ? first(axis) : 1, right_seam ? last(axis) : last_index(ℓ, N))
end

parent_index_bounds(::Nothing, T, N, axis) = (1, 1)

parent_index_bounds(field, loc) =
    map(parent_index_bounds, loc, topology(field.grid), size(field.grid), axes(field.data)[1:length(loc)])

function band_range(ℓ, side, N, width)
    n = last_index(ℓ, N)
    return side ∈ (:west, :south) ? (1:width) : (n - width + 1:n)
end

function band_indices(grid, loc, side, width)
    dim = boundary_dimension(side)
    range = band_range(loc[dim], side, size(grid, dim), width)
    return dim == 1 ? (range, Colon(), Colon()) : (Colon(), range, Colon())
end

function BoundaryBand(grid, loc, side, width, times)
    indices = validate_indices(band_indices(grid, loc, side, width), loc, grid)
    previous = band_field(grid, loc, indices)
    current  = band_field(grid, loc, indices)
    return BoundaryBand(previous, current, times)
end

# Without boundary conditions, so bands built only on some ranks draw no distributed halo-communication tag
function band_field(grid, loc, indices)
    LX, LY, LZ = typeof.(loc)
    data = new_data(eltype(grid), grid, loc, indices)
    return Field{LX, LY, LZ}(grid, data, nothing, indices, nothing, nothing, nothing)
end

#####
##### Sampling the parent
#####

# The component `C` (`:u` or `:v`) along the axes of a curvilinear child of the parent's eastward and northward velocity
struct ParentVelocity{C, U, V}
    eastward  :: U
    northward :: V
end

ParentVelocity{C}(eastward::U, northward::V) where {C, U, V} = ParentVelocity{C, U, V}(eastward, northward)

Adapt.adapt_structure(to, v::ParentVelocity{C}) where C = ParentVelocity{C}(adapt(to, v.eastward), adapt(to, v.northward))

parent_grid(source) = source.grid
parent_grid(source::ParentVelocity) = (source.eastward.grid, source.northward.grid)

parent_location(source) = Tuple(L() for L in location(source))
parent_location(source::ParentVelocity) = (parent_location(source.eastward), parent_location(source.northward))

@inline parent_levels_grid(grid) = grid
@inline parent_levels_grid(grids::Tuple) = first(grids)

child_frame_sources(grid, sources) = sources
child_frame_sources(grid::ImmersedBoundaryGrid, sources) = child_frame_sources(grid.underlying_grid, sources)

child_frame_sources(::OrthogonalSphericalShellGrid, sources) =
    merge(sources, (u = ParentVelocity{:u}(sources.u, sources.v), v = ParentVelocity{:v}(sources.u, sources.v)))

@inline parent_value(source::FlavorOfFTS, X, source_loc, source_grid, time, i, j, grid, ℓx, ℓy) =
    interpolate(X, time, source, source_loc, source_grid)

@inline function parent_value(source::ParentVelocity{C}, X, source_loc, source_grid, time, i, j, grid, ℓx, ℓy) where C
    uₑ = interpolate(X, time, source.eastward,  source_loc[1], source_grid[1])
    vₑ = interpolate(X, time, source.northward, source_loc[2], source_grid[2])
    sinθ, cosθ = face_sincos(i, j, grid, ℓx, ℓy)
    return ifelse(C === :u, uₑ * cosθ - vₑ * sinθ, uₑ * sinθ + vₑ * cosθ)
end

# `rotation_angle` is at cell centers, so a velocity face takes the mean direction of the two centers it separates
@inline function face_sincos(i, j, grid, ℓx, ℓy)
    Hx, Hy, _ = halo_size(grid)
    θ₁ = rotation_angle(max(i - (ℓx isa Face), 1 - Hx), max(j - (ℓy isa Face), 1 - Hy), grid, Center(), Center())
    θ₂ = rotation_angle(i, j, grid, Center(), Center())
    s = sin(θ₁) + sin(θ₂)
    c = cos(θ₁) + cos(θ₂)
    r = hypot(s, c)
    return s / r, c / r
end

# A z★ child samples the parent at its reference depth `rnode`, since its `znode` rises with η above the parent's top
@inline parent_node(i, j, k, grid, ℓx, ℓy, ℓz) = (ξnode(i, j, k, grid, ℓx, ℓy, ℓz), ηnode(i, j, k, grid, ℓx, ℓy, ℓz),
                                                  rnode(i, j, k, grid, ℓx, ℓy, ℓz))
@inline parent_node(i, j, k, grid, ℓx, ℓy, ℓz::Nothing) = (ξnode(i, j, k, grid, ℓx, ℓy, ℓz), ηnode(i, j, k, grid, ℓx, ℓy, ℓz))

# Beyond its deepest or top level the parent takes that level's value, since only its first halo level is filled
@inline within_parent_levels(X::NTuple{2}, source_grid) = X

@inline function within_parent_levels((ξ, η, z)::NTuple{3}, source_grid)
    levels_grid = parent_levels_grid(source_grid)
    z_bottom = rnode(1, 1, 1, levels_grid, Center(), Center(), Center())
    z_top = rnode(1, 1, size(levels_grid, 3), levels_grid, Center(), Center(), Center())
    return (ξ, η, clamp(z, z_bottom, z_top))
end

# Halo points beyond a wall take the nearest interior point's value; across a rank seam they are sampled in place
function sample_parent!(field, loc, source, time)
    grid = field.grid
    ranges = axes(field.data)[1:3]
    params = KernelParameters(length.(ranges), first.(ranges) .- 1)
    bounds = parent_index_bounds(field, loc)
    launch!(architecture(field), grid, params, _sample_parent!,
            field, grid, loc, bounds, source, parent_grid(source), parent_location(source), Time(time))
    return field
end

@kernel function _sample_parent!(field, grid, loc, bounds, source, source_grid, source_loc, time)
    i, j, k = @index(Global, NTuple)
    i′ = clamp(i, bounds[1]...)
    j′ = clamp(j, bounds[2]...)
    k′ = clamp(k, bounds[3]...)
    X = within_parent_levels(parent_node(i′, j′, k′, grid, loc...), source_grid)
    @inbounds field[i, j, k] = parent_value(source, X, source_loc, source_grid, time, i′, j′, grid, loc[1], loc[2])
end

# The parent's mean over its own levels above its seafloor `floor`, zero where it is dry
function sample_parent_depth_mean!(field, loc, source, floor, time)
    grid = field.grid
    ranges = axes(field.data)[1:2]
    params = KernelParameters(length.(ranges), first.(ranges) .- 1)
    bounds = parent_index_bounds(field, loc[1:2])
    launch!(architecture(field), grid, params, _sample_parent_depth_mean!,
            field, grid, loc, bounds, source, parent_grid(source), parent_location(source), floor, Time(time))
    return field
end

@kernel function _sample_parent_depth_mean!(field, grid, loc, bounds, source, source_grid, source_loc, floor, time)
    i, j = @index(Global, NTuple)
    i′ = clamp(i, bounds[1]...)
    j′ = clamp(j, bounds[2]...)
    λ = λnode(i′, j′, 1, grid, loc[1], loc[2], Center())
    φ = φnode(i′, j′, 1, grid, loc[1], loc[2], Center())
    zᵇ = @inbounds floor[i′, j′, 1]

    U = zero(grid)
    H = zero(grid)
    levels_grid = parent_levels_grid(source_grid)
    for k in 1:size(levels_grid, 3)
        z = rnode(1, 1, k, levels_grid, Center(), Center(), Center())
        Δzᵏ = Δz(1, 1, k, levels_grid, Center(), Center(), Center())
        u = parent_value(source, (λ, φ, z), source_loc, source_grid, time, i′, j′, grid, loc[1], loc[2])
        wet = z > zᵇ
        U += ifelse(wet, u * Δzᵏ, zero(U))
        H += ifelse(wet, Δzᵏ, zero(H))
    end

    @inbounds field[i, j, 1] = ifelse(H > 0, U / max(H, eps(H)), zero(U))
end

# Whether `side` is `Closed` or `Open`, a wall of the whole domain rather than a seam with another rank
domain_wall(::Type{TwoSided{L, R}}, side) where {L, R} = (side ∈ (:west, :south) ? L : R) <: Union{Closed, Open}
domain_wall(T, side) = false

function domain_boundary_sides(grid, sides)
    TX, TY, _ = topology(grid)
    side_topology(side) = boundary_dimension(side) == 1 ? TX : TY
    return Tuple(side for side in sides if domain_wall(side_topology(side), side))
end

@kernel function _compute_wet_surface_cells!(wet, grid, Nz)
    i, j = @index(Global, NTuple)
    @inbounds wet[i, j, 1] = !inactive_cell(i, j, Nz, grid)
end

# Computed on the grid's own architecture, since moving a rank's immersed grid to the CPU fails
function compute_wet_surface_cells(grid)
    Nz = size(grid, 3)
    wet = Field{Center, Center, Nothing}(grid)
    launch!(architecture(grid), grid, :xy, _compute_wet_surface_cells!, wet, grid, Nz)
    return on_architecture(CPU(), interior(wet, :, :, 1)) .> 0
end

# The walls of the domain next to a wet surface cell anywhere along them
function open_boundary_sides(grid)
    Nx, Ny, _ = size(grid)
    wet = compute_wet_surface_cells(grid)
    sides = domain_boundary_sides(grid, lateral_sides)

    touches_water = (west  = any(wet[1,  :]),
                     east  = any(wet[Nx, :]),
                     south = any(wet[:,  1]),
                     north = any(wet[:, Ny]))

    local_sides = Tuple(side for side in sides if touches_water[side])

    return domain_boundary_sides(grid, global_sides(grid, local_sides))
end

# The sides any rank of a distributed grid holds in `sides`; every rank takes part.
function global_sides(grid, sides)
    arch = architecture(grid)
    return Tuple(side for side in lateral_sides if all_reduce(+, Int(side ∈ sides), arch) > 0)
end
