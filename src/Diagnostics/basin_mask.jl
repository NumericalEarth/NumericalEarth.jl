# Rough outlines of the major ocean basins, as (longitude, latitude) vertices in degrees.
# The outlines cut across land wherever possible, so that the land mask of the grid
# defines the coastlines. Both basins are bounded to the south at 34ᵒS, and the
# Mediterranean and Black Seas are excluded.

const atlantic_outline = [(-65, -34), (20, -34), (20, 10), (-6, 30), (-6, 43), (5, 62), (20, 70),
                          (20, 80), (-75, 80), (-100, 60), (-98, 20), (-90, 16), (-84, 10.5),
                          (-80, 8.5), (-76, 7), (-75, 0), (-68, -20)]

const indo_pacific_outline = [(20, -34), (295, -34), (292, -20), (285, 0), (284, 7), (280, 8.5),
                              (276, 10.5), (270, 16), (262, 20), (245, 50), (200, 66), (190, 66),
                              (140, 65), (60, 50), (45, 42), (32, 30), (30, 10)]

basin_outline(basin::Symbol) = basin_outline(Val(basin))
basin_outline(::Val{:atlantic}) = atlantic_outline
basin_outline(::Val{:indo_pacific}) = indo_pacific_outline
basin_outline(::Val{B}) where B = throw(ArgumentError("Unknown basin :$B. Choose :atlantic or :indo_pacific, " *
                                                      "or provide a vector of (longitude, latitude) vertices."))
basin_outline(vertices) = vertices

"""
$(SIGNATURES)

Return an `Nx × Ny` `Bool` array, on the architecture of `grid`, that is `true` for the water
columns whose cell centers lie inside `basin`. Pass the result to [`zonal_average`](@ref) with
the `mask` keyword to average over a single basin.

`basin` is either one of the built-in rough outlines, `:atlantic` or `:indo_pacific`, both bounded
to the south at 34ᵒS and excluding the Mediterranean Sea, or a vector of `(longitude, latitude)`
vertices, in degrees, of a polygon that spans less than 360ᵒ of longitude. Polygons are tested in
longitude–latitude space with a ray-casting test, so the land mask of the grid defines the coastlines.

```jldoctest
using Oceananigans
using NumericalEarth

grid = LatitudeLongitudeGrid(size = (36, 18, 1), longitude = (0, 360), latitude = (-90, 90), z = (-100, 0))
mask = basin_mask(grid, [(-30, -10), (10, -10), (10, 10), (-30, 10)])
count(mask)

# output
8
```
"""
function basin_mask(grid, basin)
    arch = architecture(grid)
    vertices = basin_outline(basin)
    FT = eltype(grid)

    λv = on_architecture(arch, FT[first(v) for v in vertices])
    φv = on_architecture(arch, FT[last(v) for v in vertices])
    λ₀ = minimum(first, vertices)

    mask = on_architecture(arch, zeros(Bool, grid.Nx, grid.Ny))
    launch!(arch, grid, (grid.Nx, grid.Ny), _basin_mask!, mask, grid, λv, φv, λ₀)

    return mask
end

@kernel function _basin_mask!(mask, grid, λv, φv, λ₀)
    i, j = @index(Global, NTuple)
    λ = λnode(i, j, 1, grid, Center(), Center(), Center())
    φ = φnode(i, j, 1, grid, Center(), Center(), Center())
    λ = mod(λ - λ₀, 360) + λ₀ # bring λ into the longitude range of the polygon
    @inbounds mask[i, j] = point_in_polygon(λ, φ, λv, φv)
end

@inline function point_in_polygon(λ, φ, λv, φv)
    Nv = length(λv)
    inside = false

    for n in 1:Nv
        m = ifelse(n == Nv, 1, n + 1)
        @inbounds λ₁, φ₁, λ₂, φ₂ = λv[n], φv[n], λv[m], φv[m]
        crosses = (φ₁ > φ) != (φ₂ > φ)
        Δφ = ifelse(φ₂ == φ₁, one(φ), φ₂ - φ₁)
        λ★ = λ₁ + (φ - φ₁) * (λ₂ - λ₁) / Δφ
        inside = ifelse(crosses & (λ < λ★), !inside, inside)
    end

    return inside
end
