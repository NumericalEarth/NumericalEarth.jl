#####
##### Reductions into scratch that the regridder holds
#####
##### `sum!` and `mapreduce(...; dims)` of a GPU array allocate their partial results from the memory pool in
##### every call. The sums and the bounds that the corrections need are therefore reduced by two kernels
##### that write into arrays allocated when the regridder is built: each work item of the first sums or
##### bounds a strided share of the cells, and the second combines the shares of one result. A kernel
##### launch allocates nothing, so a coupling step does not either (and may be captured in a CUDA graph).
#####
##### Sums add up in groups of `sum_group` terms, so that the error of a sum of 1e6 terms stays near that of
##### a pairwise sum, not that of a sequential one. The order of the sum differs from that of CUDA's
##### `sum!`, of Base's pairwise sum (used on the CPU) and between the sizes of the grids: the last digits of
##### an integral do.
#####

const sum_blocks = 1024       # partial sums of each level
const sum_group = 32          # terms added to one another before they enter the total
const bounds_blocks = 512     # partial bounds of each field
const bounds_capacity = 8     # fields that one reduction of bounds takes
const grouped_integral_capacity = 3   # fields whose source and destination integrals share the levels of a geometry (6 or 12)

# The sums over the cells of the levels `levels` of `workspace`, in the same levels of `integrals`: on the CPU
# each is Base's pairwise sum, and on a GPU one reduction, which allocates its partial results.
function sum_levels!(integrals::AbstractArray, workspace, levels)
    for n in levels
        @inbounds integrals[1, 1, n] = sum(view(workspace, :, :, n))
    end
    return nothing
end

sum_levels!(integrals::AbstractGPUArray, workspace, levels) =
    (sum!(identity, view(integrals, :, :, levels), view(workspace, :, :, levels)); nothing)

# The same into the scratch `partial`, `(sum_blocks, count)`, which a GPU reduction uses and allocates nothing
sum_levels!(integrals::AbstractArray, workspace, levels, partial) = sum_levels!(integrals, workspace, levels)
sum_levels!(integrals::AbstractGPUArray, workspace, levels, partial) = scratch_sum_levels!(integrals, workspace, levels, partial)

@kernel function _partial_sums!(partial, workspace, first_level, cells)
    b, n = @index(Global, NTuple)
    blocks = size(partial, 1)
    offset = (first_level + n - 2) * cells
    terms = max(0, fld(cells - b, blocks) + 1)

    total = zero(eltype(partial))
    first_term = 0
    while first_term < terms
        subtotal = zero(eltype(partial))
        for term in first_term:min(first_term + sum_group, terms) - 1
            @inbounds subtotal += workspace[offset + b + term * blocks]
        end
        total += subtotal
        first_term += sum_group
    end

    @inbounds partial[b, n] = total
end

@kernel function _finish_sums!(integrals, partial, first_level)
    n = @index(Global)
    blocks = size(partial, 1)

    total = zero(eltype(integrals))
    for first_block in 1:sum_group:blocks
        subtotal = zero(eltype(integrals))
        for b in first_block:min(first_block + sum_group - 1, blocks)
            @inbounds subtotal += partial[b, n]
        end
        total += subtotal
    end

    @inbounds integrals[1, 1, first_level + n - 1] = total
end

function scratch_sum_levels!(integrals, workspace, levels, partial)
    count = length(levels)
    backend = get_backend(integrals)
    cells = size(workspace, 1) * size(workspace, 2)
    _partial_sums!(backend, (128, 1), (size(partial, 1), count))(partial, workspace, first(levels), cells)
    _finish_sums!(backend, count, count)(integrals, partial, first(levels))
    return nothing
end

#####
##### Bounds
#####

# The lowest and highest values, converted to the float type of `lo` and `hi`, of the cells `b, b + blocks, ...` of the
# interiors of one field on each of its regions
@inline extrema_over_regions(::Tuple{}, b, blocks, dims, lo, hi) = (lo, hi)

@inline function extrema_over_regions(regions::Tuple, b, blocks, dims, lo, hi)
    Nx, Ny, Nz = dims
    array = first(regions)

    for m in b:blocks:Nx * Ny * Nz
        i = (m - 1) % Nx + 1
        j = ((m - 1) ÷ Nx) % Ny + 1
        k = (m - 1) ÷ (Nx * Ny) + 1
        @inbounds value = convert(typeof(lo), array[i, j, k])
        lo = min(lo, value)
        hi = max(hi, value)
    end

    return extrema_over_regions(Base.tail(regions), b, blocks, dims, lo, hi)
end

@inline partial_bounds!(partial, ::Tuple{}, b, dims, f) = nothing

@inline function partial_bounds!(partial, fields::Tuple, b, dims, f)
    T = eltype(partial)
    lo, hi = extrema_over_regions(first(fields), b, size(partial, 1), dims, typemax(T), typemin(T))
    @inbounds partial[b, 2f - 1] = lo
    @inbounds partial[b, 2f] = hi
    return partial_bounds!(partial, Base.tail(fields), b, dims, f + 1)
end

# `fields` holds, for each field, the data of the field on each region
@kernel function _partial_bounds!(partial, fields, dims)
    b = @index(Global)
    partial_bounds!(partial, fields, b, dims, 1)
end

# Result `q` is the lowest value of field `(q + 1) ÷ 2` for odd `q`, and its highest value for even `q`.
# `min` and `max` are exact and independent of the order, and propagate NaN, as `minimum` and `maximum` do.
@kernel function _finish_bounds!(bounds, partial)
    q = @index(Global)
    blocks = size(partial, 1)

    @inbounds value = partial[1, q]
    for b in 2:blocks
        @inbounds other = partial[b, q]
        value = ifelse(isodd(q), min(value, other), max(value, other))
    end

    @inbounds bounds[q] = value
end

"""
    interior_bounds(fields, regridder)

The lowest and highest values of the interior of each of `fields`, which share a grid, over its regions: the
elements `2f - 1` and `2f` of a one-by-one array `(1, 1, 2 bounds_capacity)` on the architecture of the fields, which the
regridder holds and the next call overwrites. A reduction that is stream-ordered, with the results left on
the device and no allocation. Minima and maxima do not depend on the order of the reduction, so the
bounds are those of `minimum` and `maximum` of each field on each region.
"""
function interior_bounds(fields::Tuple, regridder)
    length(fields) ≤ bounds_capacity ||
        throw(ArgumentError("The bounds of at most $bounds_capacity fields are reduced at once; got $(length(fields))."))

    regions = Val(length(region_geometries(regridder, first(fields))))
    data = map(field -> ntuple(r -> getregion(field.data, r), regions), fields)
    dims = size(interior(getregion(first(fields), 1)))

    scratch = regridder.corrections
    backend = get_backend(scratch.bounds)
    count = 2 * length(fields)
    _partial_bounds!(backend, 128, bounds_blocks)(scratch.bounds_partial, data, dims)
    _finish_bounds!(backend, count, count)(scratch.bounds, scratch.bounds_partial)

    return scratch.bounds
end
