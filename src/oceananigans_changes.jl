#####
##### Definitions that belong in Oceananigans, proposed in CliMA/Oceananigans.jl#6888
#####

using Adapt: Adapt
using GPUArraysCore: @allowscalar
using Oceananigans.Architectures: architecture, on_architecture
using Oceananigans.Grids: Grids, AbstractGrid, Bounded, Face, Flat, halo_size, nodes, topology
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Utils: KernelParameters, SIGNATURES, unparameterized_type

struct UnstructuredGrid{FT, Arch, V, P} <: AbstractGrid{FT, Bounded, Bounded, Flat, Arch, Nothing}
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

"""
$(SIGNATURES)

A grid of `length(λ)` cells in one row without halos, centered at `λ` and `φ`, with areas `Az` and outlines `polygons`, and
`Flat` in the vertical.
"""
function UnstructuredGrid(architecture, λ, φ, Az, polygons; radius = Oceananigans.defaults.planet_radius)
    λ    = on_architecture(architecture, λ)
    φ    = on_architecture(architecture, φ)
    Az   = on_architecture(architecture, Az)
    FT   = eltype(λ)
    Arch = typeof(architecture)
    V    = typeof(λ)
    P    = typeof(polygons)
    return UnstructuredGrid{FT, Arch, V, P}(architecture, length(λ), 1, 1, 0, 0, 0, λ, φ, Az, convert(FT, radius), polygons)
end

function Adapt.adapt_structure(to, grid::UnstructuredGrid)
    λ  = Adapt.adapt(to, grid.λ)
    φ  = Adapt.adapt(to, grid.φ)
    Az = Adapt.adapt(to, grid.Az)
    FT = eltype(grid)
    V  = typeof(λ)
    return UnstructuredGrid{FT, Nothing, V, Nothing}(nothing, grid.Nx, grid.Ny, grid.Nz, grid.Hx, grid.Hy, grid.Hz,
                                                     λ, φ, Az, grid.radius, nothing)
end

@inline Grids.ξnode(i, j, k, grid::UnstructuredGrid, ℓx, ℓy, ℓz) = @inbounds grid.λ[i]
@inline Grids.ηnode(i, j, k, grid::UnstructuredGrid, ℓx, ℓy, ℓz) = @inbounds grid.φ[i]

Grids.surface_kernel_parameters(grid::UnstructuredGrid) = KernelParameters(1:grid.Nx, 1:1)

Oceananigans.BoundaryConditions.FieldBoundaryConditions(::UnstructuredGrid, location::Tuple, indices = (:, :, :); kwargs...) = nothing

Base.summary(grid::UnstructuredGrid)      = string(grid.Nx, "-cell UnstructuredGrid{", eltype(grid), "} on ", summary(architecture(grid)))
Base.show(io::IO, grid::UnstructuredGrid) = print(io, summary(grid))

"""
$(SIGNATURES)

Whether the fields of `grid₁` and `grid₂` are indexed by the same horizontal `(i, j)`, halos included, whatever their vertical.
"""
function same_horizontal_cells(grid₁::AbstractGrid, grid₂::AbstractGrid)
    grid₂ isa unparameterized_type(typeof(grid₁)) || return false
    topology(grid₁, 1) === topology(grid₂, 1) && topology(grid₁, 2) === topology(grid₂, 2) || return false
    size(grid₁)[1:2] == size(grid₂)[1:2] || return false
    halo_size(grid₁)[1:2] == halo_size(grid₂)[1:2] || return false
    x₁, y₁, _ = nodes(grid₁, (Face(), Face(), Face()))
    x₂, y₂, _ = nodes(grid₂, (Face(), Face(), Face()))
    return @allowscalar x₁ == x₂ && y₁ == y₂
end

same_horizontal_cells(grid₁::ImmersedBoundaryGrid, grid₂::AbstractGrid) = halo_size(grid₁)[1:2] == halo_size(grid₂)[1:2] && grid₁ == grid₂
