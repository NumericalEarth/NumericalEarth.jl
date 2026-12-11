#####
##### Oceananigans with RingGrids fields
#####

# Upstream: a RingGrids field is already a field of its own, and a new field on a RingGrid is a RingGrids field.
Oceananigans.Fields.Field(field::RingGrids.AbstractField) = field
Oceananigans.Fields.Field(::Tuple, grid::RingGrids.AbstractGrid) = zeros(grid)

# Upstream: a RingGrids grid's directions are geographic.
@inline Oceananigans.Operators.extrinsic_vector(i, j, k, ::RingGrids.AbstractGrid, u, v) = (@inbounds(u[i, j, k]), @inbounds(v[i, j, k]))
