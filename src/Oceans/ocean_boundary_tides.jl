#####
##### The barotropic tide of a tidal atlas, added to a nested ocean's Flather exterior
#####

using DocStringExtensions: TYPEDEF, TYPEDFIELDS
using Oceananigans.Architectures: CPU, on_architecture
using Oceananigans.BoundaryConditions: tidal_atlas_constants, tidal_ramp
using Oceananigans.Forcings: tidal_forcing
using Oceananigans.Grids: λnode, φnode, static_column_depthᶜᶜᵃ

using ..DataWrangling: tidal_atlas_depth

"""
$(TYPEDEF)

The barotropic tide of `harmonics` (a `TidalHarmonics`, e.g. from [`earth_tidal_harmonics`](@ref)) with the harmonic
constants of the tidal atlas `atlas` (e.g. `TPXO10Atlas()`), which [`nested_ocean_model`](@ref) adds to the parent's
transport and sea level in the Flather condition of each open side, and to the boundary-normal velocity so that it
integrates to that transport. With `equilibrium = true` (the default) the child is also forced throughout by the
equilibrium tide of `harmonics`, as Oceananigans' `tidal_forcing`, so that the tide entering at the boundaries is
sustained by the same astronomical forcing inside. The harmonics' time `0` must be the child's time `0`.

With `scale_transport_to_depth = true` (the default) the atlas's transport is multiplied by the ratio of the child's
resting depth to the atlas's depth at each boundary point, so the tide enters with the atlas's depth-mean velocity, as
the parent's transport does. Other keyword arguments, such as the `dir` the atlas is read from, reach
`tidal_atlas_constants` and `tidal_atlas_depth`.

$(TYPEDFIELDS)
"""
struct BoundaryTides{H, A, K}
    "the tidal constituents and their astronomical phases"
    harmonics :: H
    "the dataset `tidal_atlas_constants` samples"
    atlas :: A
    "whether the atlas's transport is scaled from the atlas's depth to the child's"
    scale_transport_to_depth :: Bool
    "whether the child is forced throughout by the equilibrium tide of `harmonics`"
    equilibrium :: Bool
    "keyword arguments for `tidal_atlas_constants` and `tidal_atlas_depth`"
    atlas_kw :: K
end

BoundaryTides(harmonics, atlas; scale_transport_to_depth = true, equilibrium = true, atlas_kw...) =
    BoundaryTides(harmonics, atlas, scale_transport_to_depth, equilibrium, NamedTuple(atlas_kw))

# The tide along one open side: complex constants at each boundary point `along[1]:along[2]`, one column per constituent
struct TidalBoundaryValue{H, C}
    harmonics :: H
    constants :: C
    along     :: NTuple{2, Int}
end

Adapt.adapt_structure(to, b::TidalBoundaryValue) =
    TidalBoundaryValue(adapt(to, b.harmonics), adapt(to, b.constants), b.along)

Oceananigans.Architectures.on_architecture(to, b::TidalBoundaryValue) =
    TidalBoundaryValue(b.harmonics, on_architecture(to, b.constants), b.along)

@inline tidal_time(clock) = clock.time
@inline tidal_time(::Nothing) = 0

@inline function BoundaryConditions.getbc(b::TidalBoundaryValue, s::Integer, k::Integer, grid::AbstractGrid,
                                          clock=nothing, args...)
    t = tidal_time(clock)
    n = clamp(s, b.along...) - first(b.along) + 1
    harmonics = b.harmonics
    value = zero(grid)

    @inbounds for c in eachindex(harmonics.frequencies)
        rotation = harmonics.nodal_factors[c] * cis(harmonics.frequencies[c] * t + harmonics.phases[c])
        value += real(b.constants[n, c] * rotation)
    end

    return convert(typeof(value), tidal_ramp(harmonics, t)) * value
end

@inline boundary_tide(::Nothing, s, k, grid, clock) = zero(grid)
@inline boundary_tide(tide, s, k, grid, clock) = BoundaryConditions.getbc(tide, s, k, grid, clock)

# The constants of every constituent at the boundary points `index` (normal) × `along` of side dimension `dim`, at `loc`
function tidal_constants(tides, grid, dim, index, along, loc)
    points = along[1]:along[2]
    indices = [horizontal_indices(Val(dim), index, s) for s in points]
    nodes = [(λnode(i, j, 1, grid, loc...), φnode(i, j, 1, grid, loc...)) for (i, j) in indices]
    per_constituent = map(name -> tidal_atlas_constants(tides.atlas, nodes, name; tides.atlas_kw...),
                          tides.harmonics.constituents)
    return indices, nodes, per_constituent
end

constants_matrix(columns, FT) = Complex{FT}.(reduce(hcat, columns))

# The sine and cosine of the angle between the child grid's axes and east-north, at a velocity face
grid_sincos(i, j, grid::OrthogonalSphericalShellGrid, ℓx, ℓy) = face_sincos(i, j, grid, ℓx, ℓy)
grid_sincos(i, j, grid::ImmersedBoundaryGrid, ℓx, ℓy) = grid_sincos(i, j, grid.underlying_grid, ℓx, ℓy)
grid_sincos(i, j, grid, ℓx, ℓy) = (zero(eltype(grid)), one(eltype(grid)))

# The atlas's eastward and northward transports, rotated onto the boundary-normal direction of the child grid
function normal_transport_constants(per_constituent, indices, grid, dim, loc)
    angles = [grid_sincos(i, j, grid, loc[1], loc[2]) for (i, j) in indices]
    normal(U, V, (sinθ, cosθ)) = dim == 1 ? U * cosθ - V * sinθ : U * sinθ + V * cosθ
    return map(p -> normal.(p.eastward_transport, p.northward_transport, angles), per_constituent)
end

# The child's resting depth over the atlas's at the boundary points, by which the atlas's transport is multiplied
transport_depth_scaling(::Val{false}, tides, grid, dim, cell, along, nodes) = 1

function transport_depth_scaling(::Val{true}, tides, grid, dim, cell, along, nodes)
    child_depth = [static_column_depthᶜᶜᵃ(horizontal_indices(Val(dim), cell, s)..., grid) for s in along[1]:along[2]]
    atlas_depth = tidal_atlas_depth(tides.atlas, nodes; tides.atlas_kw...)
    return @. ifelse(atlas_depth > 0, child_depth / atlas_depth, one(child_depth))
end

side_tides(::Nothing, grid, side, transport_along, sea_level_along) = (nothing, nothing)

function side_tides(tides::BoundaryTides, grid, side, transport_along, sea_level_along)
    arch = architecture(grid)
    cpu_grid = on_architecture(CPU(), grid)
    FT = eltype(grid)
    dim = boundary_dimension(side)
    N = size(grid, dim)
    transport_loc = dim == 1 ? (Face(), Center(), nothing) : (Center(), Face(), nothing)

    face = boundary_index(Face(), side, N)
    cell = boundary_index(Center(), side, N)
    indices, nodes, at_transport = tidal_constants(tides, cpu_grid, dim, face, transport_along, transport_loc)
    scaling = transport_depth_scaling(Val(tides.scale_transport_to_depth), tides, cpu_grid, dim, cell, transport_along, nodes)
    transport = map(constants -> constants .* scaling, normal_transport_constants(at_transport, indices, cpu_grid, dim, transport_loc))

    _, _, at_sea_level = tidal_constants(tides, cpu_grid, dim, cell, sea_level_along, free_surface_location)
    sea_level = map(p -> p.sea_surface_height, at_sea_level)

    harmonics = tides.harmonics
    U = TidalBoundaryValue(harmonics, on_architecture(arch, constants_matrix(transport, FT)), transport_along)
    η = TidalBoundaryValue(harmonics, on_architecture(arch, constants_matrix(sea_level, FT)), sea_level_along)

    return U, η
end

# The equilibrium tide pulls against the child's free-surface pressure gradient, so it takes the free surface's g
free_surface_gravitational_acceleration(::Nothing) = Oceananigans.defaults.gravitational_acceleration
free_surface_gravitational_acceleration(free_surface) = free_surface.gravitational_acceleration

tidal_body_forcing(::Nothing, free_surface) = NamedTuple()
tidal_body_forcing(tides::BoundaryTides, free_surface) = tidal_body_forcing(Val(tides.equilibrium), tides.harmonics, free_surface)
tidal_body_forcing(::Val{false}, harmonics, free_surface) = NamedTuple()

tidal_body_forcing(::Val{true}, harmonics, free_surface) =
    tidal_forcing(harmonics; gravitational_acceleration = free_surface_gravitational_acceleration(free_surface))
