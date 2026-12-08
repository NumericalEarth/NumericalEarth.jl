#####
##### Latitude sections: the cell faces that separate the cells north and south of a latitude
#####

"""
    LatitudeSections{L, I, B, D, C, M}

The staircases of cell faces that follow latitude circles on any horizontal grid. See
[`LatitudeSections(grid)`](@ref).
"""
struct LatitudeSections{L, I, B, D, C, M}
    latitudes :: L
    i :: I               # indices of the faces that cross at least one latitude
    j :: I
    x_face :: B          # true for an x-face (between cells i-1 and i), false for a y-face (between rows j-1 and j)
    first_latitude :: I  # the face crosses latitudes first_latitude:last_latitude
    last_latitude :: I
    direction :: D       # +1 if the face's positive direction points north across those latitudes, -1 if south
    band :: C            # number of latitudes south of each cell center
    mask :: M            # the cell columns included (wet, and in the basin if one is given)
end

"""
$(TYPEDSIGNATURES)

Return the sections of `grid` that follow the latitude circles `latitudes` (in degrees, sorted).

The section for latitude ``φ`` is the set of cell faces between a cell whose center lies south of ``φ`` and
a neighboring cell whose center lies north of it. On grids whose rows do not follow latitude circles,
such as tripolar grids, the section is a staircase of x- and y-faces. Because the section is made of the
model's own faces, the transport across it is exactly the flow into the region north of the latitude, as in
the `sectionate` and `regionate` packages of [Drake et al. (2025)](@cite drake2025water).

The northern boundary may be a wall (`Bounded`) or a fold through the top row of faces, as in a
`TripolarGrid`, whose paired cells share a latitude so no face of the fold crosses a section.

Keyword arguments
=================

- `latitudes`: latitudes of the sections, in degrees. Default: every 0.5ᵒ from 79.5ᵒ S to 89.5ᵒ N.
- `basin`: restricts the sections to the cell columns of a basin. Either `nothing` (the whole ocean), a
  [`Basin`](@ref), a tuple of `Basin`s (their union, e.g. the Atlantic and Arctic oceans), or a matrix of
  `Bool`s with one entry per cell column. Default: `nothing`.

Example
=======

```jldoctest
using Oceananigans
using NumericalEarth.Diagnostics: LatitudeSections

grid = LatitudeLongitudeGrid(size = (36, 16, 2), longitude = (0, 360), latitude = (-80, 80), z = (-100, 0))
sections = LatitudeSections(grid; latitudes = -60:20:60)

# output

LatitudeSections at 7 latitudes from -60.0 to 60.0 with 252 crossing faces
```
"""
function LatitudeSections(grid; latitudes = -79.5:0.5:89.5, basin = nothing)
    latitudes = collect(eltype(grid), latitudes)
    issorted(latitudes) || throw(ArgumentError("latitudes must be sorted from south to north"))

    # The sections are found once, on the CPU
    cpu_grid = on_architecture(CPU(), grid)
    Nx, Ny, _ = size(cpu_grid)
    mask = column_mask(cpu_grid, basin)
    band = [latitudes_south_of(latitudes, cell_latitude(i, j, cpu_grid)) for i in 1:Nx, j in 1:Ny]
    check_northern_boundary(cpu_grid, latitudes, band)

    faces = crossing_faces(band, mask, topology(cpu_grid, 1) === Periodic)

    arch = architecture(grid)
    return LatitudeSections(latitudes,
                            on_architecture(arch, faces.i),
                            on_architecture(arch, faces.j),
                            on_architecture(arch, faces.x_face),
                            on_architecture(arch, faces.first_latitude),
                            on_architecture(arch, faces.last_latitude),
                            on_architecture(arch, faces.direction),
                            on_architecture(arch, band),
                            on_architecture(arch, mask))
end

Base.summary(sections::LatitudeSections) =
    string("LatitudeSections at ", length(sections.latitudes), " latitudes from ", first(sections.latitudes),
           " to ", last(sections.latitudes), " with ", length(sections.i), " crossing faces")

Base.show(io::IO, sections::LatitudeSections) = print(io, summary(sections))

@inline cell_latitude(i, j, grid) = φnode(i, j, 1, grid, Center(), Center(), Center())
latitudes_south_of(latitudes, φ) = Int32(searchsortedfirst(latitudes, φ) - 1)

wet_columns(grid) = (Nz = size(grid, 3); [!inactive_node(i, j, Nz, grid, Center(), Center(), Center()) for i in 1:size(grid, 1), j in 1:size(grid, 2)])

column_mask(grid, ::Nothing) = wet_columns(grid)
column_mask(grid, basin::Basin) = wet_columns(grid) .& Array(interior(on_architecture(CPU(), basin.mask), :, :, 1))
column_mask(grid, basins::Tuple) = mapreduce(basin -> column_mask(grid, basin), .|, basins)
column_mask(grid, mask::AbstractMatrix{Bool}) = wet_columns(grid) .& Array(mask)

function check_northern_boundary(grid, latitudes, band)
    topology(grid, 2) === Bounded && return nothing

    # A fold through the top row of faces (as in a TripolarGrid) pairs cell i of the top row with cell
    # Nx + 1 - i: the halo row beyond the fold mirrors the top row, and paired cells share a latitude, so no
    # face of the fold crosses a latitude. Other northern boundaries are not supported.
    Nx, Ny = size(band)
    halo_mirrors_top_row = all(isapprox(cell_latitude(i, Ny + 1, grid), cell_latitude(Nx + 1 - i, Ny, grid); atol = 1e-8)
                               for i in 1:Nx)
    fold_faces_cross_nothing = all(band[i, Ny] == band[Nx + 1 - i, Ny] for i in 1:Nx)

    halo_mirrors_top_row && fold_faces_cross_nothing ||
        throw(ArgumentError("LatitudeSections supports a northern wall or a fold through the top row of faces " *
                            "(as in TripolarGrid); this grid's northern boundary is neither"))
    return nothing
end

function crossing_faces(band, mask, x_periodic)
    Nx, Ny = size(band)
    faces = (i = Int32[], j = Int32[], x_face = Bool[], first_latitude = Int32[], last_latitude = Int32[], direction = Int8[])

    for j in 1:Ny, i in 1:Nx
        # x-face between cells (i-1, j) and (i, j); with a periodic x-direction the first face closes the circle
        iʷ = i == 1 ? ifelse(x_periodic, Nx, 0) : i - 1
        iʷ > 0 && add_crossing_face!(faces, i, j, true, band[iʷ, j], band[i, j], mask[iʷ, j] & mask[i, j])

        # y-face between cells (i, j-1) and (i, j); the southern boundary is a wall
        j > 1 && add_crossing_face!(faces, i, j, false, band[i, j-1], band[i, j], mask[i, j-1] & mask[i, j])
    end

    return faces
end

# The face's positive direction points from cell 1 to cell 2
function add_crossing_face!(faces, i, j, x_face, band₁, band₂, included)
    (included && band₁ != band₂) || return nothing
    push!(faces.i, i)
    push!(faces.j, j)
    push!(faces.x_face, x_face)
    push!(faces.first_latitude, min(band₁, band₂) + 1)
    push!(faces.last_latitude, max(band₁, band₂))
    push!(faces.direction, ifelse(band₂ > band₁, 1, -1))
    return nothing
end

# Volume transport through a face, positive northward across the face's latitudes; zero through walls
@inline function northward_face_transport(i, j, k, grid, u, v, x_face, direction)
    Uˣ = @inbounds u[i, j, k] * Axᶠᶜᶜ(i, j, k, grid)
    Uʸ = @inbounds v[i, j, k] * Ayᶜᶠᶜ(i, j, k, grid)
    wall = ifelse(x_face, peripheral_node(i, j, k, grid, Face(), Center(), Center()),
                          peripheral_node(i, j, k, grid, Center(), Face(), Center()))
    U = ifelse(x_face, Uˣ, Uʸ) * direction
    return ifelse(wall, zero(U), U)
end

#####
##### Overturning transport
#####

"""
    DepthCoordinate()

Sort the [`OverturningTransport`](@ref) by model level.
"""
struct DepthCoordinate end

"""
    PotentialDensityCoordinate{FT, E}

Sort the [`OverturningTransport`](@ref) by potential density. See
[`PotentialDensityCoordinate(; reference_height, bin_edges)`](@ref).
"""
struct PotentialDensityCoordinate{FT, E}
    reference_height :: FT
    bin_edges :: E
end

"""
$(TYPEDSIGNATURES)

Sort the [`OverturningTransport`](@ref) by the potential density anomaly ``σ = ρ - 1000`` (kg m⁻³) of the water
crossing each face, with ``ρ`` the density at `reference_height` (m; the default -2000 m gives ``σ₂``) from
the model's equation of state. The density at a face is the mean of the densities of the two cells that
share it. Bin 1 holds water lighter than `bin_edges[1]`, bin ``n`` water between `bin_edges[n-1]` and
`bin_edges[n]`, and the last bin water denser than `bin_edges[end]`.
"""
PotentialDensityCoordinate(; reference_height = -2000, bin_edges = default_potential_density_bin_edges()) =
    PotentialDensityCoordinate(reference_height, collect(bin_edges))

# Coarse for light water, fine for the dense deep and bottom water
default_potential_density_bin_edges() = vcat(28:0.2:34.8, 35:0.05:35.95, 36:0.02:37.6)

struct MaterializedPotentialDensity{FT, E, T, S, EOS}
    reference_height :: FT
    bin_edges :: E
    temperature :: T
    salinity :: S
    equation_of_state :: EOS
end

materialize_coordinate(::DepthCoordinate, ocean_model) = DepthCoordinate()

function materialize_coordinate(coordinate::PotentialDensityCoordinate, ocean_model)
    grid = ocean_model.grid
    FT = eltype(grid)
    bin_edges = on_architecture(architecture(grid), collect(FT, coordinate.bin_edges))
    equation_of_state = ocean_model.buoyancy.formulation.equation_of_state
    return MaterializedPotentialDensity(convert(FT, coordinate.reference_height), bin_edges,
                                        ocean_model.tracers.T, ocean_model.tracers.S, equation_of_state)
end

coordinate_length(::DepthCoordinate, grid) = size(grid, 3)
coordinate_length(coordinate::MaterializedPotentialDensity, grid) = length(coordinate.bin_edges) + 1

"""
    OverturningTransport{S, U, V, G, C, R}

Northward volume transport across latitude sections. See
[`OverturningTransport(model, sections)`](@ref).
"""
struct OverturningTransport{S, U, V, G, C, R}
    sections :: S
    u :: U
    v :: V
    grid :: G
    coordinate :: C
    transport :: R
end

"""
$(TYPEDSIGNATURES)

Return the northward volume transport (m³ s⁻¹) across each of the `sections` of an ocean `model` (or the
ocean of an `EarthSystemModel`), sorted by model level (`coordinate = DepthCoordinate()`) or by potential
density (`coordinate = PotentialDensityCoordinate()`).

Calling the returned object computes the transport and returns an array with one row per latitude and one
column per model level or density bin. It can therefore be given as an output to an output writer, and
averaged in time with `AveragedTimeInterval`. The overturning streamfunction is the transport summed from
the surface down to each level (`reverse(cumsum(reverse(transport, dims=2), dims=2), dims=2)` with the levels
in model order, bottom first) or summed from the lightest bin to each bin.

The transport through each face is the model's own volume flux, ``u A_x`` or ``v A_y``, with face areas that
follow the moving vertical grid, so the transport across a section is exactly the flow into the region
north of it.

Example
=======

```jldoctest
using Oceananigans
using NumericalEarth.Diagnostics: LatitudeSections, OverturningTransport

grid = LatitudeLongitudeGrid(size = (36, 16, 2), longitude = (0, 360), latitude = (-80, 80), z = (-100, 0))
model = HydrostaticFreeSurfaceModel(grid; tracers = (:T, :S), buoyancy = SeawaterBuoyancy())
sections = LatitudeSections(grid; latitudes = -60:20:60)
transport = OverturningTransport(model, sections)
size(transport(model))

# output

(7, 2)
```
"""
function OverturningTransport(model, sections::LatitudeSections; coordinate = DepthCoordinate())
    ocean = ocean_model(model)
    grid = ocean.grid
    coordinate = materialize_coordinate(coordinate, ocean)
    Nφ = length(sections.latitudes)
    transport = on_architecture(architecture(grid), zeros(eltype(grid), Nφ, coordinate_length(coordinate, grid)))
    return OverturningTransport(sections, ocean.velocities.u, ocean.velocities.v, grid, coordinate, transport)
end

ocean_model(model) = model
ocean_model(model::EarthSystemModel) = model.ocean.model

Base.summary(t::OverturningTransport) = string("OverturningTransport across ", summary(t.sections))
Base.show(io::IO, t::OverturningTransport) = print(io, summary(t))

function (t::OverturningTransport)(model = nothing)
    compute_overturning_transport!(t)
    return t.transport
end

function compute_overturning_transport!(t::OverturningTransport)
    fill!(t.transport, 0)
    s = t.sections
    worksize = (length(s.i), size(t.grid, 3))
    launch_transport_kernel!(t.coordinate, t, s, worksize)
    return t
end

launch_transport_kernel!(::DepthCoordinate, t, s, worksize) =
    launch!(architecture(t.grid), t.grid, worksize, _accumulate_level_transport!, t.transport, t.grid,
            s.i, s.j, s.x_face, s.first_latitude, s.last_latitude, s.direction, t.u, t.v)

launch_transport_kernel!(c::MaterializedPotentialDensity, t, s, worksize) =
    launch!(architecture(t.grid), t.grid, worksize, _accumulate_density_transport!, t.transport, t.grid,
            s.i, s.j, s.x_face, s.first_latitude, s.last_latitude, s.direction, t.u, t.v,
            c.temperature, c.salinity, c.equation_of_state, c.reference_height, c.bin_edges)

@kernel function _accumulate_level_transport!(transport, grid, face_i, face_j, x_face, first_latitude, last_latitude,
                                              direction, u, v)
    f, k = @index(Global, NTuple)
    @inbounds begin
        i = face_i[f]
        j = face_j[f]
        U = northward_face_transport(i, j, k, grid, u, v, x_face[f], direction[f])
        for n in first_latitude[f]:last_latitude[f]
            @atomic transport[n, k] += U
        end
    end
end

@kernel function _accumulate_density_transport!(transport, grid, face_i, face_j, x_face, first_latitude, last_latitude,
                                                direction, u, v, T, S, equation_of_state, Zᵣ, bin_edges)
    f, k = @index(Global, NTuple)
    @inbounds begin
        i = face_i[f]
        j = face_j[f]
        is_x_face = x_face[f]
        U = northward_face_transport(i, j, k, grid, u, v, is_x_face, direction[f])

        # The cell that shares the face: to the west of an x-face, to the south of a y-face
        i⁻ = ifelse(is_x_face, i - 1, i)
        j⁻ = ifelse(is_x_face, j, j - 1)
        ρ⁻ = ρ(T[i⁻, j⁻, k], S[i⁻, j⁻, k], Zᵣ, equation_of_state)
        ρ⁺ = ρ(T[i, j, k], S[i, j, k], Zᵣ, equation_of_state)
        m = bin_index((ρ⁻ + ρ⁺) / 2 - 1000, bin_edges)

        for n in first_latitude[f]:last_latitude[f]
            @atomic transport[n, m] += U
        end
    end
end

# One plus the number of bin edges at or below σ, by bisection
@inline function bin_index(σ, bin_edges)
    lower = 0
    upper = length(bin_edges)
    while lower < upper
        middle = (lower + upper + 1) ÷ 2
        above = @inbounds bin_edges[middle] <= σ
        lower = ifelse(above, middle, lower)
        upper = ifelse(above, upper, middle - 1)
    end
    return lower + 1
end

#####
##### Zonal averages
#####

"""
    ZonalAverage{S, F, G, R}

Volume-weighted average of a field between neighboring latitudes. See [`ZonalAverage(field, sections)`](@ref).
"""
struct ZonalAverage{S, F, G, R}
    sections :: S
    field :: F
    grid :: G
    integral :: R
    volume :: R
    average :: R
end

"""
$(TYPEDSIGNATURES)

Return the volume-weighted average of a cell-centered `field` over the cells whose centers lie between
neighboring latitudes of `sections`, at each model level. On grids whose rows do not follow latitude circles
this is a true zonal average, unlike an average along grid rows.

Calling the returned object computes the average and returns an array with one row per latitude band and
one column per model level. Band 1 lies south of `sections.latitudes[1]`, band ``n`` between
`sections.latitudes[n-1]` and `sections.latitudes[n]`, and the last band north of `sections.latitudes[end]`.
Bands with no ocean cells are `NaN`.

Example
=======

```jldoctest
using Oceananigans
using NumericalEarth.Diagnostics: LatitudeSections, ZonalAverage

grid = LatitudeLongitudeGrid(size = (36, 16, 2), longitude = (0, 360), latitude = (-80, 80), z = (-100, 0))
c = CenterField(grid)
set!(c, (λ, φ, z) -> z)
sections = LatitudeSections(grid; latitudes = -60:20:60)
average = ZonalAverage(c, sections)
round.(average()[1, :])

# output

2-element Vector{Float64}:
 -75.0
 -25.0
```
"""
function ZonalAverage(field, sections::LatitudeSections)
    location(field) == (Center, Center, Center) ||
        throw(ArgumentError("ZonalAverage needs a field at cell centers, not at $(location(field))"))
    grid = field.grid
    zeros_band_level() = on_architecture(architecture(grid), zeros(eltype(grid), length(sections.latitudes) + 1, size(grid, 3)))
    return ZonalAverage(sections, field, grid, zeros_band_level(), zeros_band_level(), zeros_band_level())
end

Base.summary(a::ZonalAverage) = string("ZonalAverage of ", summary(a.field), " between ", summary(a.sections))
Base.show(io::IO, a::ZonalAverage) = print(io, summary(a))

function (a::ZonalAverage)(model = nothing)
    fill!(a.integral, 0)
    fill!(a.volume, 0)
    # An explicit size covers every cell, not only the active cells some grids launch over
    launch!(architecture(a.grid), a.grid, size(a.grid), _accumulate_zonal_integral!, a.integral, a.volume, a.grid,
            a.sections.band, a.sections.mask, a.field)
    a.average .= a.integral ./ a.volume
    return a.average
end

@kernel function _accumulate_zonal_integral!(integral, volume, grid, band, mask, c)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        active = !inactive_node(i, j, k, grid, Center(), Center(), Center()) & mask[i, j]
        V = ifelse(active, Vᶜᶜᶜ(i, j, k, grid), zero(grid))
        n = band[i, j] + 1
        @atomic integral[n, k] += ifelse(active, V * c[i, j, k], zero(V))
        @atomic volume[n, k] += V
    end
end
