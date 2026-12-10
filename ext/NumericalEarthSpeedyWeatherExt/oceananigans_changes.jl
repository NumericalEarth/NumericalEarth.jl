#####
##### Oceananigans with RingGrids fields
#####

# Upstream: a RingGrids field is already a field of its own, and a new field on a RingGrid is a RingGrids field.
Oceananigans.Fields.Field(field::RingGrids.AbstractField) = field
Oceananigans.Fields.Field(::Tuple, grid::RingGrids.AbstractGrid) = zeros(grid)
