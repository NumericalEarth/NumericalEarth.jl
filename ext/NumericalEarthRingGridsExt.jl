module NumericalEarthRingGridsExt

using KernelAbstractions: @kernel, @index
using Oceananigans: Oceananigans
using Oceananigans.Architectures: architecture, device, on_architecture
using Oceananigans.Fields: Field, interpolate, location
using NumericalEarth.DataWrangling: Metadatum
using NumericalEarth.EarthSystemModels: EarthSystemModels
using RingGrids: RingGrids

# Upstream: a RingGrids field is already a field of its own, and a new field on a RingGrid is a RingGrids field.
Oceananigans.Fields.Field(field::RingGrids.AbstractField) = field
Oceananigans.Fields.Field(::Tuple, grid::RingGrids.AbstractGrid) = zeros(grid)
Oceananigans.Fields.Field(::Tuple, grid::RingGrids.AbstractGrid, FT::DataType) = zeros(FT, grid)

# Upstream: a RingGrids grid's directions are geographic.
@inline Oceananigans.Operators.extrinsic_vector(i, j, k, ::RingGrids.AbstractGrid, u, v) = (@inbounds(u[i, j, k]), @inbounds(v[i, j, k]))

function EarthSystemModels.parent_cells(grid::RingGrids.AbstractGrid)
    cells = collect(1:RingGrids.get_npoints(grid))
    return (filled_from = cells, interior = copy(cells), interior_size = (length(cells), 1))
end

# The data of `metadatum` on its native grid, interpolated at each point of the rings of `field`.
function Oceananigans.Fields.set!(field::RingGrids.AbstractField, metadatum::Metadatum)
    arch                  = architecture(field.data)
    source                = Field(metadatum, arch)
    from_location         = Tuple(L() for L in location(source))
    longitudes, latitudes = RingGrids.get_londlatds(field.grid)
    kernel!               = _interpolate_at_ring_points!(device(arch), 256)
    kernel!(field.data, on_architecture(arch, longitudes), on_architecture(arch, latitudes), source, from_location, source.grid;
            ndrange = length(field.data))
    return field
end

@kernel function _interpolate_at_ring_points!(data, λ, φ, from_field, from_location, from_grid)
    ij = @index(Global, Linear)
    @inbounds data[ij] = interpolate((λ[ij], φ[ij], zero(eltype(λ))), from_field, from_location, from_grid)
end

end # module NumericalEarthRingGridsExt
