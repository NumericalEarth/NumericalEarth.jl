#####
##### Open lateral boundary conditions for a regional ocean, read from its boundary bands
#####

using Oceananigans.BoundaryConditions: BoundaryConditions
using Oceananigans.Grids: inactive_cell
using Oceananigans.Operators: Δzᶠᶜᶜ, Δzᶜᶠᶜ

const boundary_locations = (u = (Face(),   Center(), Center()),
                            v = (Center(), Face(),   Center()),
                            η = (Center(), Center(), nothing),
                            T = (Center(), Center(), Center()),
                            S = (Center(), Center(), Center()))

# A band's boundary row or column at `normal_index`, read at an index along the side clamped to `tangential_bounds`,
# so that halo fills reaching past the band take its last value
struct BoundaryTimeSeries{Dim, S}
    series            :: S
    normal_index      :: Int
    tangential_bounds :: NTuple{2, Int}
end

BoundaryTimeSeries{Dim}(series::S, normal_index, tangential_bounds) where {Dim, S} = BoundaryTimeSeries{Dim, S}(series, normal_index, tangential_bounds)

function BoundaryTimeSeries(series, grid, loc, side)
    dimension = boundary_dimension(side)
    normal_index = boundary_index(grid, loc[dimension], side)
    # The indices along `side` at which the band samples the parent
    t = 3 - dimension
    tangential_bounds = sampled_index_bounds(loc[t], topology(grid, t), size(grid, t), axes(series.data, t))
    return BoundaryTimeSeries{dimension}(series, normal_index, tangential_bounds)
end

Adapt.adapt_structure(to, b::BoundaryTimeSeries{Dim}) where Dim = BoundaryTimeSeries{Dim}(adapt(to, b.series), b.normal_index, b.tangential_bounds)
Oceananigans.Architectures.on_architecture(to, b::BoundaryTimeSeries{Dim}) where Dim = BoundaryTimeSeries{Dim}(on_architecture(to, b.series), b.normal_index, b.tangential_bounds)

# Halo fills without a clock (e.g. during `set!`) evaluate the boundary at t = 0.
@inline boundary_time(clock) = Time(clock.time)
@inline boundary_time(::Nothing) = Time(0)

# The (i, j) of `b`'s boundary row or column at index `s` along the side, with `s` clamped to the band
@inline boundary_indices(b::BoundaryTimeSeries{Dim}, s) where Dim = horizontal_indices(Val(Dim), b.normal_index, clamp(s, b.tangential_bounds...))

@inline function BoundaryConditions.getbc(b::BoundaryTimeSeries, s::Integer, k::Integer, grid::AbstractGrid, clock=nothing, args...)
    i, j = boundary_indices(b, s)
    t = boundary_time(clock)
    return @inbounds b.series[i, j, k, t]
end

# The child's wet depth H at boundary column `s` of the normal velocity `u`, and the transport U = Σₖ uₖ Δzₖ over it
@inline function wet_column_integral(u::BoundaryTimeSeries{Dim}, boundary_cell, s, grid, clock) where Dim
    iᶠ, jᶠ = horizontal_indices(Val(Dim), u.normal_index, s)
    iᶜ, jᶜ = horizontal_indices(Val(Dim), boundary_cell, s)
    H = zero(grid)
    U = zero(grid)
    for k in 1:size(grid, 3)
        Δ = Dim == 1 ? Δzᶠᶜᶜ(iᶠ, jᶠ, k, grid) : Δzᶜᶠᶜ(iᶠ, jᶠ, k, grid)
        wet = !inactive_cell(iᶜ, jᶜ, k, grid)
        uₖ = getbc(u, s, k, grid, clock)
        H += ifelse(wet, Δ, zero(grid))
        U += ifelse(wet, Δ * uₖ, zero(grid))
    end
    return U, H
end

# The parent's depth-mean velocity `ū` times the child's wet depth H, or the band's own transport U without a parent seafloor
@inline exterior_transport(::Nothing, U, H, s, grid, clock) = U
@inline exterior_transport(ū::BoundaryTimeSeries, U, H, s, grid, clock) = getbc(ū, s, 1, grid, clock) * H

# Flather's exterior transport and sea level, the parent's plus the child's inverse-barometer response
@inline function flather_exterior(s, k, grid, clock, fields, p)
    U, H = wet_column_integral(p.velocity, p.boundary_cell, s, grid, clock)
    Uᵉˣᵗ = exterior_transport(p.depth_mean, U, H, s, grid, clock)
    i, j = boundary_indices(p.sea_level, s)
    ηᵉˣᵗ = getbc(p.sea_level, s, 1, grid, clock) + @inbounds p.inverse_barometer[i, j, 1]
    return Uᵉˣᵗ, ηᵉˣᵗ
end

# The parent's normal velocity, shifted uniformly over the child's wet column so that it carries the exterior transport
@inline function consistent_normal_velocity(s, k, grid, clock, fields, p)
    U, H = wet_column_integral(p.velocity, p.boundary_cell, s, grid, clock)
    Uᵉˣᵗ = exterior_transport(p.depth_mean, U, H, s, grid, clock)
    u = getbc(p.velocity, s, k, grid, clock)
    return u + (Uᵉˣᵗ - U) / max(H, eps(H))
end

side_scheme(scheme, side) = scheme
side_scheme(schemes::NamedTuple, side) = schemes[side]
