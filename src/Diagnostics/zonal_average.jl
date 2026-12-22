using Oceananigans: instantiated_location
using Oceananigans.Architectures: architecture, on_architecture
using Oceananigans.Fields: Field, interior
using Oceananigans.Grids: Center, Face, Flat, Bounded, LatitudeLongitudeGrid,
                          λnode, φnode, rnodes, inactive_node
using Oceananigans.Operators: volume
using Oceananigans.Utils: launch!
using KernelAbstractions: @kernel, @index

"""
    ZonalAverageWeights(grid; latitude_bins = -90:1:90, invalid_polygon = :extent)

Precompute horizontal cell fractions using polygon clipping in cylindrical
 equal-area coordinates `(longitude, sin(latitude))`. Geometry is evaluated
on the CPU in Float64; the bin-indexed sparse weights are transferred to the
architecture of `grid`. Reuse these weights for fields on the same grid.

`invalid_polygon = :extent` uses latitude-extent weighting for degenerate or
unsupported polygons and reports the number of fallbacks. Use `:error` to
reject such polygons instead. `fallback_cells` contains their (i, j) indices.
Nonfinite/invalid center coordinates are rejected rather than silently dropped.

The edges are straight segments in equal-area coordinates, not exact curves
on the sphere. Fractions refer to the model's native volume, not the projected
polygon's absolute area. Native fold/immersed-cell metric conventions are
preserved. Only full-domain, horizontally centered fields on a single CPU or
GPU are supported. Geometry must remain static while weights are reused.
"""
struct ZonalAverageWeights{G, O, I, F}
    grid :: G
    latitude_bins :: Vector{Float64}
    offsets :: O
    indices :: I
    fractions :: F
    fallback_cells :: Vector{Tuple{Int, Int}}
end

const _ZonalPoint = NTuple{2, Float64}

@inline _zonal_polygon_wrap(λ) = mod(λ + π, 2π) - π
@inline _zonal_polygon_y(φ) = sinpi(φ / 180)
@inline _zonal_polygon_valid_lat(φ) = isfinite(φ) && -90 ≤ φ ≤ 90
@inline _zonal_polygon_pole(φ) = abs(φ) == 90

# Sample corners in cyclic order: SW, SE, NE, NW, then the center.
# Use a kernel to avoid scalar indexing of GPU-resident coordinates.
@kernel function _zonal_polygon_coordinates!(lon, lat, grid)
    i, j = @index(Global, NTuple)
    @inbounds begin
        lon[i, j, 1] = λnode(i,     j,     1, grid, Face(), Face(), Center())
        lon[i, j, 2] = λnode(i + 1, j,     1, grid, Face(), Face(), Center())
        lon[i, j, 3] = λnode(i + 1, j + 1, 1, grid, Face(), Face(), Center())
        lon[i, j, 4] = λnode(i,     j + 1, 1, grid, Face(), Face(), Center())
        lat[i, j, 1] = φnode(i,     j,     1, grid, Face(), Face(), Center())
        lat[i, j, 2] = φnode(i + 1, j,     1, grid, Face(), Face(), Center())
        lat[i, j, 3] = φnode(i + 1, j + 1, 1, grid, Face(), Face(), Center())
        lat[i, j, 4] = φnode(i,     j + 1, 1, grid, Face(), Face(), Center())
        lat[i, j, 5] = φnode(i, j, 1, grid, Center(), Center(), Center())
    end
end

# Unwrap consecutive vertices instead of unwrapping around a fixed meridian.
# At a geographic pole, longitude is undefined: use the incoming and outgoing
# meridians to represent the two ends of the projected polar boundary.
# A cell winding around a geographic pole is closed through y = ±1.
# Return nothing for unsupported or invalid geometry.
function _zonal_project_polygon(lons, lats, center_lat)
    all(_zonal_polygon_valid_lat, lats) || return nothing
    nonpolar = findall(φ -> !_zonal_polygon_pole(φ), lats)
    isempty(nonpolar) && return nothing
    all(q -> isfinite(lons[q]), nonpolar) || return nothing

    p = _ZonalPoint[]
    start = first(nonpolar)
    x = 0.0 # translate longitude origin to first nonpolar vertex
    y0 = _zonal_polygon_y(lats[start])
    push!(p, (x, y0))
    previous = start
    poles = Float64[]

    for step in 1:4
        q = mod1(start + step, 4)
        if _zonal_polygon_pole(lats[q])
            push!(poles, sign(lats[q]))
            continue
        end

        δ = _zonal_polygon_wrap(deg2rad(lons[q] - lons[previous]))
        # An exactly half-world edge is ambiguous without further edge data.
        abs(abs(δ) - π) < 1e-12 && return nothing
        next_x = x + δ

        if !isempty(poles)
            all(==(first(poles)), poles) || return nothing
            push!(p, (x, first(poles)), (next_x, first(poles)))
            empty!(poles)
        end

        if q != start
            push!(p, (next_x, _zonal_polygon_y(lats[q])))
        else
            # A winding of ±2π indicates a cell containing a pole. The
            # center hemisphere identifies the local cap for small cells.
            if abs(next_x) > 1e-10
                abs(abs(next_x) - 2π) < 1e-8 || return nothing
                center_lat != 0 || return nothing
                pole = sign(center_lat)
                push!(p, (next_x, y0), (next_x, pole), (0.0, pole))
            end
        end
        previous = q
        x = next_x
    end
    return p
end

# Translation before the shoelace sum reduces cancellation for small cells.
function _zonal_polygon_area(p)
    length(p) < 3 && return 0.0
    x0, y0 = first(p)
    a = 0.0
    for q in 2:(length(p)-1)
        x1, y1 = p[q]
        x2, y2 = p[q+1]
        a += (x1-x0)*(y2-y0) - (x2-x0)*(y1-y0)
    end
    return abs(a) / 2
end

@inline _zonal_cross(a, b, c) = (b[1]-a[1])*(c[2]-a[2]) - (b[2]-a[2])*(c[1]-a[1])

# Detect proper self-crossings (e.g., bow-tie quadrilaterals). Degenerate
# zero-area polygons are checked separately. Touching edges are allowed.
function _zonal_polygon_crosses(p)
    n = length(p)
    for i in 1:n, j in (i+1):n
        i2, j2 = mod1(i+1, n), mod1(j+1, n)
        (i2 == j || j2 == i) && continue
        a, b, c, d = p[i], p[i2], p[j], p[j2]
        u, v = _zonal_cross(a,b,c), _zonal_cross(a,b,d)
        s, t = _zonal_cross(c,d,a), _zonal_cross(c,d,b)
        if ((u > 0 && v < 0) || (u < 0 && v > 0)) &&
           ((s > 0 && t < 0) || (s < 0 && t > 0))
            return true
        end
    end
    return false
end

# Sutherland-Hodgman clipping against one horizontal half-plane.
function _zonal_clip_latitude(p, y, keep_above)
    out = _ZonalPoint[]
    isempty(p) && return out
    a = last(p)
    a_inside = keep_above ? a[2] ≥ y : a[2] ≤ y
    for b in p
        b_inside = keep_above ? b[2] ≥ y : b[2] ≤ y
        if a_inside != b_inside
            t = (y - a[2]) / (b[2] - a[2])
            push!(out, (a[1] + t*(b[1]-a[1]), y))
        end
        b_inside && push!(out, b)
        a, a_inside = b, b_inside
    end
    return out
end

# Returns pairs (bin, fractional area) or nothing for unsupported geometry.
function _zonal_polygon_fractions(p, edges)
    isnothing(p) && return nothing
    _zonal_polygon_crosses(p) && return nothing
    area = _zonal_polygon_area(p)
    isfinite(area) && area > 0 || return nothing
    ymin, ymax = extrema(last, p)
    result = Tuple{Int, Float64}[]
    Nb = length(edges)-1
    bfirst = max(1, searchsortedlast(edges, ymin))
    blast = min(Nb, searchsortedfirst(edges, ymax)-1)

    for b in bfirst:blast
        clipped = _zonal_clip_latitude(p, edges[b], true)
        clipped = _zonal_clip_latitude(clipped, edges[b+1], false)
        f = _zonal_polygon_area(clipped) / area
        f > 0 && push!(result, (b, f))
    end

    # Check against clipping to the entire requested interval. This also
    # catches some pathological polygons. Normalize only roundoff, not the
    # physical area outside a restricted latitude range.
    clipped = _zonal_clip_latitude(p, first(edges), true)
    clipped = _zonal_clip_latitude(clipped, last(edges), false)
    target = _zonal_polygon_area(clipped) / area
    total = sum(last, result; init=0.0)
    isfinite(target) && target ≤ 1 + 1e-8 || return nothing
    isapprox(total, target; rtol=1e-8, atol=1e-12) || return nothing
    fully_covered = first(edges) ≤ ymin && ymax ≤ last(edges)
    expected = fully_covered ? 1.0 : min(target, 1.0)
    if total > 0
        result = [(b, f * (expected/total)) for (b, f) in result]
    elseif expected > 1e-12
        return nothing
    end
    return result
end

# Explicit fallback for degenerate corner geometry. The same area measure
# as the previous latitude-extent implementation; preserve partial coverage.
function _zonal_extent_fractions(lats, center_lat, edges)
    ys = [_zonal_polygon_y(φ) for φ in lats if _zonal_polygon_valid_lat(φ)]
    yc = _zonal_polygon_y(center_lat)
    push!(ys, yc)
    lo, hi = extrema(ys)
    Nb = length(edges)-1
    result = Tuple{Int, Float64}[]
    if hi == lo
        if first(edges) ≤ yc ≤ last(edges)
            push!(result, (min(searchsortedlast(edges, yc), Nb), 1.0))
        end
    else
        for b in max(1, searchsortedlast(edges, lo)):min(Nb, searchsortedfirst(edges, hi)-1)
            f = (min(hi, edges[b+1]) - max(lo, edges[b])) / (hi-lo)
            f > 0 && push!(result, (b, f))
        end
    end
    return result
end

function _zonal_polygon_bins(latitude_bins)
    bins = collect(Float64, latitude_bins)
    length(bins) ≥ 2 || throw(ArgumentError("At least two latitude edges are required."))
    all(_zonal_polygon_valid_lat, bins) ||
        throw(ArgumentError("Latitude edges must be finite and within [-90, 90]."))
    all(>(0), diff(bins)) || throw(ArgumentError("Latitude edges must increase strictly."))
    all(>(0), diff(_zonal_polygon_y.(bins))) ||
        throw(ArgumentError("Latitude edges are indistinguishable in equal-area coordinates."))
    return bins
end

function ZonalAverageWeights(grid; latitude_bins = -90:1:90, invalid_polygon = :extent)
    invalid_polygon in (:extent, :error) ||
        throw(ArgumentError("invalid_polygon must be :extent or :error."))
    bins = _zonal_polygon_bins(latitude_bins)
    edges = _zonal_polygon_y.(bins)
    Nb = length(bins)-1
    Nx, Ny = grid.Nx, grid.Ny
    arch = architecture(grid)

    lon = on_architecture(arch, zeros(Float64, Nx, Ny, 4))
    lat = on_architecture(arch, zeros(Float64, Nx, Ny, 5))
    launch!(arch, grid, (Nx, Ny), _zonal_polygon_coordinates!, lon, lat, grid)
    # Device-to-host copy synchronizes coordinate extraction on standard GPU architectures.
    lon, lat = Array(lon), Array(lat)

    indices_by_bin = [Int[] for b in 1:Nb]
    fractions_by_bin = [Float64[] for b in 1:Nb]
    fallback_cells = Tuple{Int, Int}[]

    for j in 1:Ny, i in 1:Nx
        lons = @view lon[i, j, :]
        lats = @view lat[i, j, 1:4]
        center_lat = lat[i, j, 5]
        _zonal_polygon_valid_lat(center_lat) ||
            throw(ArgumentError("Invalid center latitude at ($i, $j): $center_lat"))

        p = _zonal_project_polygon(lons, lats, center_lat)
        entries = _zonal_polygon_fractions(p, edges)
        if isnothing(entries)
            invalid_polygon == :error &&
                throw(ArgumentError("Invalid/unsupported polygon at ($i, $j)."))
            push!(fallback_cells, (i, j))
            entries = _zonal_extent_fractions(lats, center_lat, edges)
        end

        # Julia column-major horizontal linear index.
        idx = i + (j-1)*Nx
        for (b, f) in entries
            push!(indices_by_bin[b], idx)
            push!(fractions_by_bin[b], f)
        end
    end

    if !isempty(fallback_cells)
        @warn "Zonal polygon clipping: using latitude-extent fallback for $(length(fallback_cells)) cells. Inspect weights.fallback_cells."
    end

    offsets = Vector{Int}(undef, Nb+1)
    offsets[1] = 1
    for b in 1:Nb
        offsets[b+1] = offsets[b] + length(indices_by_bin[b])
    end
    indices = reduce(vcat, indices_by_bin)
    fractions = reduce(vcat, fractions_by_bin)

    return ZonalAverageWeights(grid, bins,
                              on_architecture(arch, offsets),
                              on_architecture(arch, indices),
                              on_architecture(arch, fractions),
                              fallback_cells)
end

@inline _zonal_polygon_in_mask(i, j, ::Nothing) = true
@inline _zonal_polygon_in_mask(i, j, mask) = @inbounds mask[i, j] > 0

# One work item per (latitude bin, depth), no atomic accumulation.
# Iterate over only the horizontal cells contributing to this bin.
@kernel function _zonal_polygon_average!(average, wet_volume, grid, field,
                                         ℓx, ℓy, ℓz, offsets, indices,
                                         fractions, mask, Nx)
    b, k = @index(Global, NTuple)
    FT = eltype(average)
    # Accumulate in Float64 even for Float32 fields; cast on output.
    W = 0.0
    Q = 0.0
    first_index = @inbounds offsets[b]
    last_index = @inbounds offsets[b+1] - 1
    for q in first_index:last_index
        idx = @inbounds indices[q]
        i = mod(idx-1, Nx) + 1
        j = div(idx-1, Nx) + 1
        _zonal_polygon_in_mask(i, j, mask) || continue
        inactive_node(i, j, k, grid, ℓx, ℓy, ℓz) && continue
        V = volume(i, j, k, grid, ℓx, ℓy, ℓz)
        V > 0 || continue
        f = @inbounds fractions[q]
        Vb = f * V
        C = @inbounds field[i, j, k]
        W += Vb
        Q += Vb * C
    end
    @inbounds wet_volume[b, k] = W
    @inbounds average[1, b, k] = W > 0 ? FT(Q / W) : FT(NaN)
end

"""
    zonal_average(field; latitude_bins = nothing, mask = nothing,
                  weights = nothing, return_weights = false,
                  invalid_polygon = :extent)

Volume-weighted latitude-depth average using equal-area polygon fractions.
The default latitude bins are `-90:1:90`. When precomputed `weights` are
supplied, their latitude bins are used unless matching bins are specified.

`mask` is an optional one-based Nx × Ny array (positive = include).
Inactive nodes are excluded. Empty bins contain NaN. For `return_weights=true`
return `(; average, weights)` with original binned wet volumes in `weights`.
These wet volumes are not the reusable horizontal polygon weights object.

Examples:

    c̄ = zonal_average(c)
    w = ZonalAverageWeights(c.grid; latitude_bins = -90:1:90)
    c̄, V = zonal_average(c; weights=w, return_weights=true)
    c̄_atl = zonal_average(c; weights=w, mask=atlantic_mask)

The polygon weights assume static horizontal geometry. Native volumes are
recomputed every call. A supplied basin mask is not geometrically clipped.
"""
function zonal_average(field; latitude_bins = nothing, mask = nothing,
                       weights = nothing, return_weights = false,
                       invalid_polygon = :extent)
    grid = field.grid
    arch = architecture(grid)
    FT = eltype(field)
    ℓx, ℓy, ℓz = instantiated_location(field)
    Nx, Ny, Nz = size(field)

    ℓx isa Center && ℓy isa Center ||
        throw(ArgumentError("Horizontally centered fields are required."))
    ℓz isa Union{Center, Face} ||
        throw(ArgumentError("A three-dimensional field is required."))
    (Nx, Ny) == (grid.Nx, grid.Ny) ||
        throw(ArgumentError("A full-domain field is required."))
    FT <: AbstractFloat || throw(ArgumentError("A floating-point field is required."))
    if !isnothing(mask)
        size(mask) == (Nx, Ny) || throw(ArgumentError("Mask must have size ($Nx, $Ny)."))
        axes(mask) == (Base.OneTo(Nx), Base.OneTo(Ny)) ||
            throw(ArgumentError("Mask must use one-based interior indices."))
    end

    if isnothing(weights)
        bins = isnothing(latitude_bins) ? (-90:1:90) : latitude_bins
        weights = ZonalAverageWeights(grid; latitude_bins=bins, invalid_polygon)
    else
        weights isa ZonalAverageWeights || throw(ArgumentError("Expected ZonalAverageWeights."))
        weights.grid === grid || throw(ArgumentError("Polygon weights must refer to the same grid."))
        if !isnothing(latitude_bins)
            _zonal_polygon_bins(latitude_bins) == weights.latitude_bins ||
                throw(ArgumentError("Latitude bins do not match the supplied polygon weights."))
        end
    end

    bins = collect(FT, weights.latitude_bins)
    all(>(zero(FT)), diff(bins)) ||
        throw(ArgumentError("Latitude edges collapse in the field's floating-point precision."))
    Nb = length(bins)-1
    z_faces = Array(rnodes(grid, Center(), Center(), Face()))
    average_grid = LatitudeLongitudeGrid(arch, FT;
                                         size = (Nb, grid.Nz),
                                         latitude = bins,
                                         z = z_faces,
                                         halo = (1, 1),
                                         topology = (Flat, Bounded, Bounded))
    average = Field{Center, Center, typeof(ℓz)}(average_grid)
    size(average) == (1, Nb, Nz) ||
        throw(ArgumentError("Field and output vertical dimensions do not match."))

    wet_volume = on_architecture(arch, zeros(Float64, Nb, Nz))
    mask = isnothing(mask) ? nothing : on_architecture(arch, mask)
    launch!(arch, grid, (Nb, Nz), _zonal_polygon_average!,
            interior(average), wet_volume, grid, field, ℓx, ℓy, ℓz,
            weights.offsets, weights.indices, weights.fractions, mask, Nx)

    return return_weights ? (; average, weights=wet_volume) : average
end
