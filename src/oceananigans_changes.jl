#####
##### Definitions that belong in Oceananigans
#####

using Adapt: Adapt
using GPUArraysCore: @allowscalar
using KernelAbstractions: @kernel, @index
using Oceananigans: instantiated_location
using Oceananigans.Architectures: Architectures, ReactantState, architecture, on_architecture
using Oceananigans.BoundaryConditions: FieldBoundaryConditions, fill_halo_regions!
using Oceananigans.Grids: Grids, AbstractGrid, Bounded, Face, Flat, OrthogonalSphericalShellGrid, LatitudeLongitudeGrid, _node, halo_size, nodes, topology
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Models: Models
using Oceananigans.Models.HydrostaticFreeSurfaceModels: HydrostaticFreeSurfaceModels, SplitExplicitFreeSurface, SingleColumnGrid
using Oceananigans.OrthogonalSphericalShellGrids: TripolarGridOfSomeKind, north_fold_boundary_condition
using Oceananigans.Utils: SIGNATURES
using Oceananigans.AbstractOperations: AbstractOperations
using Oceananigans.Fields: Fields, AbstractField, Field, FractionalIndices, ZeroField, interpolate, location
using Oceananigans.Utils: KernelParameters, _interpolate, getvalue, interpolator, launch!, StaticStridesOffsetArray, unparameterized_type
using Oceananigans.TimeSteppers: Clock
using Oceananigans.OutputReaders: FlavorOfFTS, TimeSeriesInterpolation, interpolating_getindex
using Oceananigans.Units: Time

"""
$(SIGNATURES)

Boundary conditions for one component of a horizontal vector located at `location` on `grid`. The north fold of a
tripolar grid reverses the sign of a vector component.
"""
vector_component_boundary_conditions(grid, location)                         = FieldBoundaryConditions(grid, location)
vector_component_boundary_conditions(grid::TripolarGridOfSomeKind, location) = FieldBoundaryConditions(grid, location; north = north_fold_boundary_condition(grid, -1))

# A field without a location (`ZeroField`, `ConstantField`) has the same value at every location.
AbstractOperations.interpolate_operation(L, x::AbstractField{Nothing, Nothing, Nothing}) = x

# TODO: upstream to Oceananigans. A `ZeroField` has no grid, so it broadcasts as the zero it holds everywhere.
Base.Broadcast.broadcastable(field::ZeroField) = zero(eltype(field))

# TODO: upstream to Oceananigans. A single column keeps its split-explicit free surface, as any other grid does.
Models.materialize_free_surface(free_surface::SplitExplicitFreeSurface, velocities::NamedTuple, grid::SingleColumnGrid, boundary_conditions) =
    invoke(Models.materialize_free_surface, Tuple{SplitExplicitFreeSurface, Any, Any, Any}, free_surface, velocities, grid, boundary_conditions)

HydrostaticFreeSurfaceModels.free_surface_names(::SplitExplicitFreeSurface, ::Nothing, ::SingleColumnGrid) = (:η, :U, :V)

AbstractOperations.@binary Base.min

"""
$(SIGNATURES)

Whether the directions of `grid` are its extrinsic ones (east and north, or `x` and `y`), so that `intrinsic_vector`
and `extrinsic_vector` are the identity on it.
"""
intrinsic_frame_is_extrinsic(grid)                           = true
intrinsic_frame_is_extrinsic(::OrthogonalSphericalShellGrid) = false
intrinsic_frame_is_extrinsic(grid::ImmersedBoundaryGrid)     = intrinsic_frame_is_extrinsic(grid.underlying_grid)

"""
$(SIGNATURES)

A surface grid of `length(λ)` cells without neighbors or halos, stored in one row, on a sphere of `radius`: cell `i` is
the polygon `polygons[i]`, centered at longitude `λ[i]` and latitude `φ[i]`, with the area `Az[i]`. It carries fields and
pointwise kernels; it has no horizontal operators.
"""
struct UnstructuredSurfaceGrid{FT, Arch, V, P} <: AbstractGrid{FT, Bounded, Bounded, Flat, Arch, Nothing}
    architecture :: Arch
    Nx :: Int
    Ny :: Int
    Nz :: Int
    Hx :: Int
    Hy :: Int
    Hz :: Int
    λ  :: V
    φ  :: V
    Az :: V
    radius :: FT
    polygons :: P
end

function UnstructuredSurfaceGrid(architecture, λ, φ, Az, polygons; radius)
    λ    = on_architecture(architecture, λ)
    φ    = on_architecture(architecture, φ)
    Az   = on_architecture(architecture, Az)
    FT   = eltype(λ)
    Arch = typeof(architecture)
    V    = typeof(λ)
    P    = typeof(polygons)
    return UnstructuredSurfaceGrid{FT, Arch, V, P}(architecture, length(λ), 1, 1, 0, 0, 0, λ, φ, Az, convert(FT, radius), polygons)
end

function Adapt.adapt_structure(to, grid::UnstructuredSurfaceGrid)
    λ  = Adapt.adapt(to, grid.λ)
    φ  = Adapt.adapt(to, grid.φ)
    Az = Adapt.adapt(to, grid.Az)
    FT = eltype(grid)
    V  = typeof(λ)
    return UnstructuredSurfaceGrid{FT, Nothing, V, Nothing}(nothing, grid.Nx, grid.Ny, grid.Nz, grid.Hx, grid.Hy, grid.Hz,
                                                            λ, φ, Az, grid.radius, nothing)
end

@inline Grids.ξnode(i, j, k, grid::UnstructuredSurfaceGrid, ℓx, ℓy, ℓz) = @inbounds grid.λ[i]
@inline Grids.ηnode(i, j, k, grid::UnstructuredSurfaceGrid, ℓx, ℓy, ℓz) = @inbounds grid.φ[i]

Grids.surface_kernel_parameters(grid::UnstructuredSurfaceGrid) = KernelParameters(1:grid.Nx, 1:1)

Oceananigans.BoundaryConditions.FieldBoundaryConditions(::UnstructuredSurfaceGrid, location::Tuple, indices = (:, :, :); kwargs...) = nothing

Base.summary(grid::UnstructuredSurfaceGrid)      = string(grid.Nx, "-cell UnstructuredSurfaceGrid{", eltype(grid), "}")
Base.show(io::IO, grid::UnstructuredSurfaceGrid) = print(io, summary(grid))

"""
$(SIGNATURES)

Interpolate `from_field` onto a column of a `LatitudeLongitudeGrid`, `Flat` in longitude and latitude, at the column's
longitude and latitude.
"""
function Fields.interpolate!(to_field::Field{<:Any, <:Any, <:Any, <:Any, <:LatitudeLongitudeGrid{<:Any, Flat, Flat}},
                             from_field::AbstractField)
    to_grid = to_field.grid
    launch!(architecture(to_grid), to_grid, size(to_field), _interpolate_onto_column!, to_field, to_grid,
            instantiated_location(to_field), from_field, from_field.grid, instantiated_location(from_field))
    fill_halo_regions!(to_field)
    return to_field
end

@kernel function _interpolate_onto_column!(to_field, to_grid, to_location, from_field, from_grid, from_location)
    i, j, k = @index(Global, NTuple)
    @inbounds to_field[i, j, k] = interpolate(_node(i, j, k, to_grid, to_location...), from_field, from_location, from_grid)
end

# TODO: move to Oceananigans, next to `==(::AbstractGrid, ::AbstractGrid)`.
"""
$(SIGNATURES)

Whether `grid₁` and `grid₂` have the same horizontal cells: grids of one type with the same horizontal topologies, halos
and face nodes, whatever their vertical. Their fields are indexed by the same `(i, j)`, halos included. Immersed grids
have the same horizontal cells only when they are `==`.
"""
function same_horizontal_cells(grid₁::AbstractGrid, grid₂::AbstractGrid)
    grid₂ isa unparameterized_type(typeof(grid₁)) || return false
    if grid₁ isa ImmersedBoundaryGrid
        return grid₁ == grid₂
    end
    topology(grid₁, 1) === topology(grid₂, 1) && topology(grid₁, 2) === topology(grid₂, 2) || return false
    halo_size(grid₁)[1:2] == halo_size(grid₂)[1:2] || return false
    x₁, y₁, _ = nodes(grid₁, (Face(), Face(), Face()))
    x₂, y₂, _ = nodes(grid₂, (Face(), Face(), Face()))
    return @allowscalar x₁ == x₂ && y₁ == y₂
end

same_horizontal_cells(grid₁, grid₂) = grid₁ == grid₂

"""
$(SIGNATURES)

The level `k` of `field` as a two-dimensional field (located at `nothing` in `z`) that shares the memory of `field`.
"""
function horizontal_view(field::Field, k)
    LX, LY, _ = location(field)
    offset_x  = first(axes(field.data, 1)) - 1
    offset_y  = first(axes(field.data, 2)) - 1
    offset_z  = first(axes(field.data, 3)) - 1
    level     = view(parent(field.data), :, :, k - offset_z:k - offset_z)
    data      = StaticStridesOffsetArray(level, offset_x, offset_y, 0)
    return Field{LX, LY, Nothing}(field.grid; data, boundary_conditions = nothing)
end

# Upstream: the value at a cell of each entry of a Tuple or NamedTuple, unrolled so the entries may differ in type; a
# NamedTuple entry by entry at constant positions (`ntuple`), as a splat of more than 32 entries is a dynamic call on GPUs.
@inline Oceananigans.Utils.getvalue(::Tuple{}, i, j, k, grid, args...) = ()
@inline Oceananigans.Utils.getvalue(values::Tuple, i, j, k, grid, args...) = (getvalue(first(values), i, j, k, grid, args...), getvalue(Base.tail(values), i, j, k, grid, args...)...)
@inline Oceananigans.Utils.getvalue(values::NamedTuple{names}, i, j, k, grid, args...) where names =
    NamedTuple{names}(ntuple(@inline(n -> getvalue(values[n], i, j, k, grid, args...)), Val(length(names))))

AbstractOperations.operation_name(::TimeSeriesInterpolation) = "TimeSeriesInterpolation"

# Upstream: interpolating at fractional indices reads neither a location nor a grid.
@inline Fields.interpolate(indices::FractionalIndices, from_field) = _interpolate(from_field, interpolator(indices.i), interpolator(indices.j), interpolator(indices.k))

# Upstream: a time series reduced along a horizontal dimension has one value along it, as a reduced field does.
@inline Base.getindex(fts::Union{FlavorOfFTS{Nothing}, FlavorOfFTS{<:Any, Nothing}}, i::Int, j::Int, k::Int, time_index::Time) = interpolating_getindex(fts, ifelse(location(fts, 1) === Nothing, 1, i), ifelse(location(fts, 2) === Nothing, 1, j), k, time_index)

# A clock at time zero with the time type of `clock`.
Base.zero(clock::Clock) = Clock{typeof(clock.time)}(time = 0)

# Upstream (OceananigansReactantExt): Reactant traces arrays of numbers only, so on ReactantState an array of index
# tuples (an active-cells map) or of fractional indices holds one array of numbers per field, `nothing` for a field
# of type Nothing.
struct StructureOfArrays{T, N, S <: Tuple} <: AbstractArray{T, N}
    arrays :: S
    size   :: NTuple{N, Int}
end

StructureOfArrays{T}(arrays, size::NTuple{N, Int}) where {T, N} = StructureOfArrays{T, N, typeof(arrays)}(arrays, size)

Base.size(structure::StructureOfArrays) = structure.size

@inline field_value(array, I) = @inbounds array[I...]
@inline field_value(::Nothing, I) = nothing

@inline set_field_value!(array, value, I) = @inbounds array[I...] = value
@inline set_field_value!(::Nothing, value, I) = nothing

@inline element_fields(element::Tuple) = element
@inline element_fields(element::FractionalIndices) = (element.i, element.j, element.k)

@inline assemble(::Type{<:Tuple}, fields) = fields
@inline assemble(::Type{<:FractionalIndices}, (i, j, k)) = FractionalIndices(i, j, k)

@inline Base.getindex(structure::StructureOfArrays{T, N}, I::Vararg{Int, N}) where {T, N} =
    assemble(T, field_value.(structure.arrays, Ref(I)))

@inline function Base.setindex!(structure::StructureOfArrays{T, N}, element, I::Vararg{Int, N}) where {T, N}
    set_field_value!.(structure.arrays, element_fields(element), Ref(I))
    return structure
end

Adapt.adapt_structure(to, structure::StructureOfArrays{T}) where T =
    StructureOfArrays{T}(Adapt.adapt(to, structure.arrays), structure.size)

function Architectures.on_architecture(arch::ReactantState, elements::Array{T}) where T <: Union{NTuple{<:Any, <:Integer}, FractionalIndices}
    arrays = ()
    for f in 1:fieldcount(T)
        array  = fieldtype(T, f) === Nothing ? nothing : on_architecture(arch, getfield.(elements, f))
        arrays = (arrays..., array)
    end
    return StructureOfArrays{T}(arrays, size(elements))
end
