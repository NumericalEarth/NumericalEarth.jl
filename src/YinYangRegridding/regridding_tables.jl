#####
##### Sparse regridding tables in compressed-row form: destination cell `n = i + (j - 1) Nx` of a region
##### is Σₚ weight[p] * source[source_i[p], source_j[p], 1] over p = first_entry[n] : first_entry[n+1] - 1.
##### Tables are built once on the CPU and applied by a kernel, so they need no sparse-matrix package
##### and run on any architecture.
#####

struct RegriddingTable{P, I, W}
    first_entry :: P # first entry of each destination cell, of length (cells + 1)
    source_i :: I    # x-index of each entry's source cell
    source_j :: I    # y-index of each entry's source cell
    weight :: W      # weight of each entry
end

Adapt.adapt_structure(to, table::RegriddingTable) =
    RegriddingTable(adapt(to, table.first_entry), adapt(to, table.source_i),
                    adapt(to, table.source_j), adapt(to, table.weight))

move_to_architecture(arch, table::RegriddingTable) =
    RegriddingTable(on_architecture(arch, table.first_entry), on_architecture(arch, table.source_i),
                    on_architecture(arch, table.source_j), on_architecture(arch, table.weight))

Base.summary(table::RegriddingTable) =
    string("RegriddingTable with ", length(table.weight), " entries for ", length(table.first_entry) - 1, " cells")

Base.show(io::IO, table::RegriddingTable) = print(io, summary(table))

"""
$(SIGNATURES)

Return the `RegriddingTable` with entries `(destinations[p], sources[p], weights[p])`, where destinations
and sources are linear indices into regions with `destination_cells` cells and `source_Nx` cells in x.
Entries with zero weight are dropped.
"""
function RegriddingTable(FT, destination_cells, source_Nx, destinations, sources, weights)
    kept = findall(!iszero, weights)
    order = kept[sortperm(view(destinations, kept))]

    first_entry = ones(Int, destination_cells + 1)
    for p in order
        first_entry[destinations[p] + 1] += 1
    end
    for n in 1:destination_cells
        first_entry[n + 1] += first_entry[n] - 1
    end

    source_i = Int32[mod1(sources[p], source_Nx) for p in order]
    source_j = Int32[(sources[p] - 1) ÷ source_Nx + 1 for p in order]

    return RegriddingTable(first_entry, source_i, source_j, FT[weights[p] for p in order])
end

# Σₚ weight[p] * source[...] over the entries of destination cell `n`, in the float type `T` of the destination
@inline function table_value(T, source, table, n)
    value = zero(T)
    @inbounds for p in table.first_entry[n]:table.first_entry[n + 1] - 1
        value += table.weight[p] * source[table.source_i[p], table.source_j[p], 1]
    end
    return value
end

# The lowest level of each of `destinations`, on one region, from those of the fields `yin` and `yang` at the
# same position, with the table of each panel
@kernel function _regrid_from_panels!(destinations, yin, yang, tables, Nx)
    i, j = @index(Global, NTuple)
    regrid_from_panels!(destinations, yin, yang, tables, i, j, i + (j - 1) * Nx)
end

@inline regrid_from_panels!(::Tuple{}, ::Tuple{}, ::Tuple{}, tables, i, j, n) = nothing

@inline function regrid_from_panels!(destinations::Tuple, yin::Tuple, yang::Tuple, tables, i, j, n)
    destination = first(destinations)
    T = eltype(destination)
    @inbounds destination[i, j, 1] = table_value(T, first(yin), tables[1], n) + table_value(T, first(yang), tables[2], n)
    return regrid_from_panels!(Base.tail(destinations), Base.tail(yin), Base.tail(yang), tables, i, j, n)
end

# The lowest level of each of the fields `yin` and `yang` from that of the field of `sources`, on one region,
# at the same position, with the table of each panel
@kernel function _regrid_to_panels!(yin, yang, sources, tables, Nx)
    i, j = @index(Global, NTuple)
    regrid_to_panels!(yin, yang, sources, tables, i, j, i + (j - 1) * Nx)
end

@inline regrid_to_panels!(::Tuple{}, ::Tuple{}, ::Tuple{}, tables, i, j, n) = nothing

@inline function regrid_to_panels!(yin::Tuple, yang::Tuple, sources::Tuple, tables, i, j, n)
    c¹, c², source = first(yin), first(yang), first(sources)
    @inbounds begin
        c¹[i, j, 1] = table_value(eltype(c¹), source, tables[1], n)
        c²[i, j, 1] = table_value(eltype(c²), source, tables[2], n)
    end
    return regrid_to_panels!(Base.tail(yin), Base.tail(yang), Base.tail(sources), tables, i, j, n)
end
