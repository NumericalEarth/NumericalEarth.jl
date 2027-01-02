using NCDatasets
using JLD2
using KernelAbstractions: @kernel, @index
using Oceananigans.Grids: λnodes, φnodes, Periodic, Bounded, TwoSided, CommunicatingSide, AbstractMutableGrid, Face,
                          interior_indices, ξnode, ηnode, znode, halo_size, topology
using Oceananigans.Architectures: on_architecture, AbstractSerialArchitecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Fields: interpolate, interpolate!, _interpolate!
using Oceananigans.Utils: launch!, KernelParameters

#####
##### Location with automatic restriction based on region
#####

Oceananigans.location(metadata::Metadata) = restrict_location(dataset_location(metadata.dataset, metadata.name), metadata.region)

restrict_location(loc, ::Nothing) = loc
restrict_location(loc, ::BoundingBox) = loc
restrict_location(loc, ::ProjectedBoundingBox) = loc
restrict_location((LX, LY, LZ), ::Column) = (Nothing, Nothing, LZ)

#####
##### Native grid construction — dispatches on region type
#####

restrict(::Nothing, interfaces, N) = interfaces, N
restrict(::Nothing, interfaces::NTuple{2,Any}, N) = interfaces, N
restrict(::Nothing, interfaces::AbstractVector, N) = interfaces, N

"""
    native_cell_range(bounds, interfaces, N)

The 1-based range of native cells covered by `bounds` on an axis spanning `interfaces` in
`N` cells: the cells whose centers bracket `bounds`, including the cell whose center is at
or below the lower edge and the one at or above the upper edge, so `bounds` stays inside
the center hull and interpolatable at its edges.
"""
function native_cell_range(bounds, interfaces, N)
    left, right = interfaces
    Δ = (right - left) / N
    i⁻ = clamp(floor(Int, (bounds[1] - left) / Δ - 1/2), 0, N)
    i⁺ = clamp(ceil( Int, (bounds[2] - left) / Δ + 1/2), 0, N)
    if i⁺ ≤ i⁻
        i⁺ = min(i⁻ + 1, N)
        i⁻ = max(i⁺ - 1, 0)
    end
    return (i⁻ + 1):i⁺
end

"""
$(TYPEDSIGNATURES)

Return the `(column_offset, row_offset, Nx, Ny)` raster window of `dataset` whose cells are
the native-grid cells covering `region`. Offsets count from zero, columns west to east and
rows north to south, as rasters store them.
"""
function projected_window(dataset, region)
    Nx, Ny, _ = size(dataset, nothing)
    columns = native_cell_range(region.x, x_interfaces(dataset), Nx)
    rows    = native_cell_range(region.y, y_interfaces(dataset), Ny)
    return (column_offset = first(columns) - 1, row_offset = Ny - last(rows), Nx = length(columns), Ny = length(rows))
end

"""
$(TYPEDSIGNATURES)

Return the cell-center coordinates `(x, y)` of the raster `window` of `dataset`, ascending
in both directions.
"""
function projected_window_centers(dataset, window)
    Nx, Ny, _ = size(dataset, nothing)
    x₁, x₂ = x_interfaces(dataset)
    y₁, y₂ = y_interfaces(dataset)
    Δx = (x₂ - x₁) / Nx
    Δy = (y₂ - y₁) / Ny
    j₀ = Ny - window.row_offset - window.Ny
    x = [x₁ + (window.column_offset + i - 1/2) * Δx for i in 1:window.Nx]
    y = [y₁ + (j₀ + j - 1/2) * Δy for j in 1:window.Ny]
    return x, y
end

"""
$(TYPEDSIGNATURES)

Check that `region` is a [`ProjectedBoundingBox`](@ref) overlapping the projected extent of
`dataset`. Projected mosaics are too large to read without a region.
"""
function validate_projected_region(region::ProjectedBoundingBox, dataset)
    x₁, x₂ = x_interfaces(dataset)
    y₁, y₂ = y_interfaces(dataset)
    overlaps = region.x[2] > x₁ && region.x[1] < x₂ && region.y[2] > y₁ && region.y[1] < y₂
    overlaps || error("$(nameof(typeof(dataset))) covers x = ($x₁, $x₂) and y = ($y₁, $y₂) m; " *
                      "requested $(summary(region)).")
    return nothing
end

validate_projected_region(region, dataset) =
    error("$(nameof(typeof(dataset)))() must be used with a ProjectedBoundingBox in projected metres; " *
          "the mosaic is never read in full. For example\n" *
          "    Metadatum(name; dataset = $(nameof(typeof(dataset)))(),\n" *
          "              region = ProjectedBoundingBox(x = (x₁, x₂), y = (y₁, y₂)))")

"""
$(TYPEDSIGNATURES)

Write the window `data` of a polar stereographic (EPSG:3031) dataset, with ascending cell centers
`x` and `y`, as the variable `variable_name` of the NetCDF file `path`. Written to a temporary file
and moved, so an interrupted download leaves no partial file.
"""
function write_projected_window(path, variable_name, x, y, data; units)
    Nx, Ny = length(x), length(y)
    temporary_path = tempname(dirname(path)) * ".nc"
    Dataset(temporary_path, "c") do ds
        NCDatasets.defDim(ds, "x", Nx)
        NCDatasets.defDim(ds, "y", Ny)
        projected = ["units" => "m", "grid_mapping" => "EPSG:3031"]
        x_var = NCDatasets.defVar(ds, "x", Float64, ("x",); attrib = ["long_name" => "polar stereographic x"; projected])
        y_var = NCDatasets.defVar(ds, "y", Float64, ("y",); attrib = ["long_name" => "polar stereographic y"; projected])
        data_var = NCDatasets.defVar(ds, variable_name, Float32, ("x", "y");
                                     attrib = ["units" => units], chunksizes = [min(512, Nx), min(512, Ny)])
        x_var[:] = x
        y_var[:] = y
        data_var[:, :] = data
    end
    mv(temporary_path, path; force = true)
    return nothing
end

function restrict(bbox_interfaces, interfaces::NTuple{2,Any}, N)
    left, right = interfaces
    Δ = (right - left) / N
    cells = native_cell_range(bbox_interfaces, interfaces, N)
    i⁻, i⁺ = first(cells) - 1, last(cells)
    return (left + i⁻ * Δ, left + i⁺ * Δ), i⁺ - i⁻
end

# Stretched native grid: same center-bracketing on irregular interfaces.
function restrict(bbox_interfaces, interfaces::AbstractVector, N)
    lo, hi = bbox_interfaces
    n = length(interfaces)
    k  = clamp(searchsortedlast(interfaces,  lo), 1, n - 1)
    i⁻ = (interfaces[k]   + interfaces[k+1]) / 2 ≤ lo ? k : max(k - 1, 1)
    m  = clamp(searchsortedfirst(interfaces, hi), 2, n)
    i⁺ = (interfaces[m-1] + interfaces[m])   / 2 ≥ hi ? m : min(m + 1, n)
    rN = max(i⁺ - i⁻, 1)
    return interfaces[i⁻:i⁺], rN
end

native_convention_longitude(::Nothing, native) = nothing

# Map a bbox longitude into the native longitude convention
function native_convention_longitude(bbox_longitude, native)
    λ⁻ = convert_to_λ₀_λ₀_plus360(bbox_longitude[1], native[1])
    return (λ⁻, λ⁻ + (bbox_longitude[2] - bbox_longitude[1]))
end

restrict_longitude(bbox_interfaces, interfaces, N) =
    restrict(bbox_interfaces, interfaces, N)

restrict_longitude(::Nothing, interfaces::NTuple{2,Any}, N) = interfaces, N

function restrict_longitude(bbox_interfaces, interfaces::NTuple{2,Any}, N)
    left, right = interfaces
    Δ = (right - left) / N

    if bbox_interfaces[2] - bbox_interfaces[1] == 360
        return interfaces, N
    elseif bbox_interfaces[1] ≥ left && bbox_interfaces[2] > right
        i⁻ = max(floor(Int, (bbox_interfaces[1] - left) / Δ - 1/2), 0)
        i⁺ = ceil(Int, (bbox_interfaces[2] - left) / Δ + 1/2)
        return (left + i⁻ * Δ, left + i⁺ * Δ), i⁺ - i⁻
    else
        return restrict(bbox_interfaces, interfaces, N)
    end
end

"""
$(SIGNATURES)

Regular lat/lon raster of cell steps `Δλ`/`Δφ` (degrees) covering `region`, snapped to the global
lattice anchored at `(-180, -90)` and padded by `pad` cells on each side. Returns
`(; west, south, Δλ, Δφ, Nx, Ny)`.

Datasets distributed as vector or tiled files lay out the raster they burn onto with this, so the
result is a sub-window of the global lattice `Field(::Metadatum)` assumes.
"""
function native_region_grid(region::BoundingBox, Δλ, Δφ; pad = 2)
    west, east   = region.longitude
    south, north = region.latitude
    i₀ = floor(Int, (west  + 180) / Δλ) - pad
    j₀ = floor(Int, (south +  90) / Δφ) - pad
    i₁ = ceil(Int,  (east  + 180) / Δλ) + pad
    j₁ = ceil(Int,  (north +  90) / Δφ) + pad
    return (; west = -180 + i₀ * Δλ, south = -90 + j₀ * Δφ, Δλ, Δφ, Nx = i₁ - i₀, Ny = j₁ - j₀)
end

"""
$(SIGNATURES)

Return the native grid corresponding to `metadata` with `halo` size.
Returns a `LatitudeLongitudeGrid` for global or `BoundingBox` regions,
and a column `RectilinearGrid` for `Column` regions.

The grid is built on the child architecture of `arch`, so with a `Distributed` architecture every rank reads and
inpaints the whole dataset and then regrids onto its own subdomain.
"""
native_grid(metadata::Metadata, arch=CPU(); halo=(3, 3, 3)) = construct_native_grid(metadata, metadata.region, child_architecture(arch); halo)

# A z-restricted download (`BoundingBox`/`Column` with `z`) yields a file with
# fewer levels than the dataset's full water column. When `z_interfaces` returns
# an explicit interface vector (read from that file), the vertical size is set by
# the vector, not by the dataset's hard-coded full-column `Nz`.
vertical_size(z::AbstractVector, Nz) = length(z) - 1
vertical_size(z, Nz) = Nz

# 2D-only datasets (surface forcing like JRA55) skip the z dimension.
function construct_native_grid(metadata, ::Nothing, arch; halo)
    FT = eltype(metadata)
    longitude = longitude_interfaces(metadata)
    latitude = latitude_interfaces(metadata)
    Nx, Ny, Nz = size(metadata)

    if is_three_dimensional(metadata)
        z = z_interfaces(metadata)
        Nz = vertical_size(z, Nz)
        return LatitudeLongitudeGrid(arch, FT; size = (Nx, Ny, Nz),
                                     halo, longitude, latitude, z = z)
    else
        return LatitudeLongitudeGrid(arch, FT; size = (Nx, Ny),
                                     halo = halo[1:2], longitude, latitude,
                                     topology = (Periodic, Bounded, Flat))
    end
end

function construct_native_grid(metadata, bbox::BoundingBox, arch; halo)
    FT = eltype(metadata)
    native_longitude = longitude_interfaces(metadata)
    native_latitude  = latitude_interfaces(metadata)

    # Map the bbox into the native longitude convention.
    bbox_lon = native_convention_longitude(bbox.longitude, native_longitude)

    Nx, Ny, Nz = size(metadata)
    longitude, Nx = restrict_longitude(bbox_lon, native_longitude, Nx)
    latitude,  Ny = restrict(bbox.latitude,  native_latitude,  Ny)

    TX = infer_longitudinal_topology(native_longitude, longitude)

    # Relabel the grid longitudes back to the bbox's convention (data is array-indexed, so the
    # ordering is unchanged). The shift is 0 when the bbox already matches the dataset's native
    # convention and ±360 when they differ (e.g. a [-180, 180] bbox over ERA5's [0, 360] native
    # grid), so a `NestedSimulation` child sees a parent grid labeled in its own convention.
    if !isnothing(bbox.longitude)
        shift = bbox_lon[1] - bbox.longitude[1]
        longitude = longitude .- shift
    end

    if is_three_dimensional(metadata)
        z = z_interfaces(metadata)
        Nz = vertical_size(z, Nz)
        return LatitudeLongitudeGrid(arch, FT; size = (Nx, Ny, Nz),
                                     halo, longitude, latitude, z = z,
                                     topology = (TX, Bounded, Bounded))
    else
        return LatitudeLongitudeGrid(arch, FT; size = (Nx, Ny),
                                     halo = halo[1:2], longitude, latitude,
                                     topology = (TX, Bounded, Flat))
    end
end

# Projected datasets are two-dimensional maps in metres.
function construct_native_grid(metadata, box::ProjectedBoundingBox, arch; halo)
    FT = eltype(metadata)
    Nx, Ny, _ = size(metadata)
    x, Nx = restrict(box.x, x_interfaces(metadata.dataset), Nx)
    y, Ny = restrict(box.y, y_interfaces(metadata.dataset), Ny)
    return RectilinearGrid(arch, FT; size = (Nx, Ny), halo = halo[1:2], x, y,
                           topology = (Bounded, Bounded, Flat))
end

# 2D-only datasets collapse to (Flat, Flat, Flat); 3D keep z Bounded.
function construct_native_grid(metadata, col::Column, arch; halo)
    FT = eltype(metadata)
    x  = FT(col.longitude)
    y  = FT(col.latitude)

    if is_three_dimensional(metadata)
        _, _, Nz, _ = size(metadata)
        z = z_interfaces(metadata)
        Nz = vertical_size(z, Nz)
        return RectilinearGrid(arch, FT; size = Nz, halo = halo[3],
                               x = x, y = y, z = z, topology = (Flat, Flat, Bounded))
    else
        return RectilinearGrid(arch, FT; size = (), halo = (),
                               x, y, topology = (Flat, Flat, Flat))
    end
end

"""
    retrieve_data(metadata)

Retrieve data from netcdf file according to `metadata`.
"""
function retrieve_data(metadata::Metadatum)
    data, _, _ = retrieve_window(metadata, :, :)
    return is_three_dimensional(metadata) ? data : dropdims(data, dims=3)
end

"""
$(SIGNATURES)

Return a `Field` on `arch`itecture described by `metadata` with `halo` size.
If not `nothing`, the `inpainting` method is used to fill the cells
within the specified `mask`. `mask` is set to `compute_mask` for non-nothing
`inpainting`. Keyword argument `cache_inpainted_data` dictates whether the inpainted
data is cached to avoid recomputing it; default: `true`.
"""
function Oceananigans.Fields.Field(metadata::Metadatum, arch=CPU();
                                   inpainting = default_inpainting(metadata),
                                   mask = nothing,
                                   halo = (3, 3, 3),
                                   cache_inpainted_data = true)

    Downloads.download(metadata)

    # Inpainting on a (Flat, Flat, *) column field is meaningless and the
    # iterative algorithm doesn't terminate gracefully without horizontal
    # neighbors; the NaN-aware bracket-blend in `set_region_data!` handles
    # land cells directly.
    if metadata.region isa Column
        inpainting = nothing
    end

    grid = native_grid(metadata, arch; halo)
    LX, LY, LZ = location(metadata)
    field = Field{LX, LY, LZ}(grid)

    if !isnothing(inpainting)
        inpainted_path = inpainted_metadata_path(metadata)
        if isfile(inpainted_path)
            # apply a load guard for corrupted files
            loaded = false
            try
                jldopen(inpainted_path, "r") do file
                    if haskey(file, "inpainting_maxiter") &&
                       file["inpainting_maxiter"] == inpainting.maxiter
                        copyto!(parent(field), file["data"])
                        loaded = true
                    end
                end
            catch err
                @warn "Could not load existing inpainted data at $inpainted_path; " *
                      "re-inpainting and saving data..." exception=err
                rm(inpainted_path, force=true)
                loaded = false
            end
            loaded && return field
        end
    end

    # Retrieve data from file according to metadata type
    data = retrieve_data(metadata)

    set_metadata_field!(field, data, metadata)
    fill_halo_regions!(field)

    # Columns have no horizontal neighbours, the propagate is vertical
    if metadata.region isa Column
        propagate_vertically!(field)
    end

    if !isnothing(inpainting)
        # Respect user-supplied mask, but otherwise build default mask for this dataset.
        if isnothing(mask)
            mask = compute_mask(metadata, field)
        end

        # Make sure all values are extended properly
        name = string(metadata.name)
        date = string(metadata.dates)
        dataset = summary(metadata.dataset)
        info_str = string("Inpainting ", dataset, " ", name, " data")
        if date !== "nothing"
            info_str *= string(" from ", date)
        end
        info_str *= "..."
        @info info_str

        start_time = time_ns()

        inpaint_mask!(field, mask; inpainting)
        fill_halo_regions!(field)

        elapsed = 1e-9 * (time_ns() - start_time)
        @info string(" ... (", prettytime(elapsed), ")")

        # We cache the inpainted data to avoid recomputing it. Any rank may write it,
        # so it is written in a temporary directory to avoid races then moved.
        if cache_inpainted_data
            temporary_path = tempname(dirname(inpainted_path)) * ".jld2"
            jldopen(temporary_path, "w") do file
                file["data"] = on_architecture(CPU(), parent(field))
                file["inpainting_maxiter"] = inpainting.maxiter
            end
            mv(temporary_path, inpainted_path; force = true)
        end
    end

    return field
end

@kernel function _interpolate_physical!(to_field, to_grid, to_location, from_field, from_grid, from_location)
    i, j, k = @index(Global, NTuple)
    ℓx, ℓy, ℓz = to_location
    # Sample at the target's deformed `znode`, not the reference coordinate that
    # `_node` (and hence Oceananigans' `interpolate!`) uses on a mutable grid.
    to_node = (ξnode(i, j, k, to_grid, ℓx, ℓy, ℓz),
               ηnode(i, j, k, to_grid, ℓx, ℓy, ℓz),
               znode(i, j, k, to_grid, ℓx, ℓy, ℓz))
    @inbounds to_field[i, j, k] = interpolate(to_node, from_field, from_location, from_grid)
end

same_grid(a::AbstractGrid, b::AbstractGrid) = typeof(a) === typeof(b) && a == b

"""
    interpolate_physical!(to_field, from_field)

Interpolate `from_field` onto `to_field`. Identical to Oceananigans'
`interpolate!` for ordinary grids, but on a `MutableVerticalDiscretization`
(terrain-following) target it samples the source at the target's *deformed*
`znode` rather than the reference `rnode`. `interpolate!` builds its target node
from `_node`, whose vertical component is `rnode`, so it would place the source
at the LAM's reference heights and ignore the terrain — putting the lowest cells
below the surface of a `PressureLevelGrid` source.

!!! note "TODO"
    Drop this once Oceananigans' `interpolate!` resolves the target vertical node
    from the physical `znode` for mutable grids.
"""
function interpolate_physical!(to_field, from_field)
    to_field.grid isa AbstractMutableGrid || return interpolate!(to_field, from_field)

    to_grid       = to_field.grid
    from_grid     = from_field.grid
    arch          = child_architecture(to_grid)
    from_location = Tuple(L() for L in location(from_field))
    to_location   = Tuple(L() for L in location(to_field))
    params        = KernelParameters(interior_indices(to_field))

    launch!(arch, to_grid, params, interpolation_kernel(to_grid, to_location[3]), 
            to_field, to_grid, to_location, from_field, from_grid, from_location)

    fill_halo_regions!(to_field)
    return to_field
end

const ConnectedTopology = Union{TwoSided{<:CommunicatingSide}, TwoSided{<:Any, <:CommunicatingSide}}

# A rank's serial copy of a distributed grid (see `local_serial_grid`), which keeps the `Connected` sides
const LocallyConnectedGrid = Union{AbstractGrid{<:Any, <:ConnectedTopology, <:Any, <:Any, <:AbstractSerialArchitecture},
                                   AbstractGrid{<:Any, <:Any, <:ConnectedTopology, <:Any, <:AbstractSerialArchitecture}}

const LocallyConnectedField = Field{<:Any, <:Any, <:Any, <:Any, <:LocallyConnectedGrid}

# Halos facing neighbouring ranks are interpolated from the source, so the load needs no communication
function interpolate_physical!(to_field::LocallyConnectedField, from_field)
    to_grid       = to_field.grid
    from_grid     = from_field.grid
    arch          = child_architecture(to_grid)
    from_location = Tuple(L() for L in location(from_field))
    to_location   = Tuple(L() for L in location(to_field))
    Nx, Ny, Nz    = size(to_field)
    Hx, Hy, _     = halo_size(to_grid)
    TX, TY, _     = topology(to_grid)
    params        = KernelParameters(interpolation_range(to_grid, to_location[1], TX, Nx, Hx),
                                     interpolation_range(to_grid, to_location[2], TY, Ny, Hy),
                                     1:Nz)

    launch!(arch, to_grid, params, interpolation_kernel(to_grid, to_location[3]),
            to_field, to_grid, to_location, from_field, from_grid, from_location)

    fill_halo_regions!(to_field)
    return to_field
end

interpolation_kernel(grid, ℓz) = _interpolate!
interpolation_kernel(::AbstractMutableGrid, ℓz) = _interpolate_physical!
interpolation_kernel(::AbstractMutableGrid, ::Nothing) = _interpolate!   # no vertical node to deform

# Halos on physical boundaries and in z lie outside the source and are filled by `fill_halo_regions!`
interpolation_range(grid, ℓ, topo, N, H) = 1:N
interpolation_range(grid, ℓ, ::Type{TwoSided{L, R}}, N, H) where {L, R} = first_index(grid, ℓ, L(), H):last_index(R(), N, H)

first_index(grid, ℓ, side, H) = 1
first_index(grid, ℓ, ::CommunicatingSide, H) = 1 - H

# A mutable grid's face `znode` averages ηⁿ with its west or south neighbour, which the outermost halo cell lacks
first_index(::AbstractMutableGrid, ::Face, ::CommunicatingSide, H) = 2 - H

last_index(side, N, H) = N
last_index(::CommunicatingSide, N, H) = N + H

# Regrid the native-grid field onto the target during `Field(metadata, grid)` and
# `set!`. The default is bilinear `interpolate_physical!`; datasets whose variables
# need a different scheme (e.g. conservative area-weighting for fractions, or an
# area-majority vote for categorical codes) extend this metadatum-dispatched method.
interpolate_physical!(to_field, from_field, metadata) = interpolate_physical!(to_field, from_field)

"""
$(SIGNATURES)

Load `metadata` on its native grid and interpolate onto `grid` — the
`Field` analog of `FieldTimeSeries(metadata, grid)`. Keyword arguments are
forwarded to the native-grid `Field(metadata, arch; …)` (e.g. `inpainting`,
`mask`, `halo`, `cache_inpainted_data`).

With `cache = true` the regridded result is cached to disk and reused by later
reads with the same dataset, variable, date, region, target-grid geometry, and
read keywords — skipping the native materialization and regrid entirely; with
`cache = false` (default) the cache is disabled entirely and nothing is read or
written. The key carries a size/mtime stamp of the local dataset file where one
exists, so a re-download invalidates the cache. For streaming datasets with no
local file, pass `overwrite_cache = true` after replacing data upstream: it
skips the lookup and overwrites the entry with a freshly regridded result.
"""
function Oceananigans.Fields.Field(metadata::Metadatum, grid::AbstractGrid;
                                   cache = false, overwrite_cache = false,
                                   tile_bytes = default_tile_bytes, kw...)
    LX, LY, LZ = location(metadata)

    if cache && !overwrite_cache
        config = FieldRegridding(grid, metadata, values(kw))
        data = load_field_cache(config)
        if !isnothing(data)
            target = Field{LX, LY, LZ}(grid)
            interior(target) .= on_architecture(architecture(grid), data)
            fill_halo_regions!(target)
            return target
        end
    end

    target = Field{LX, LY, LZ}(grid)
    regrid_from_metadata!(target, metadata; tile_bytes, kw...)
    if cache
        # rebuild the key: the native read may have just downloaded the dataset file it stamps
        config = FieldRegridding(grid, metadata, values(kw))
        save_field_cache(config, Array(interior(target)))
    end
    return target
end

function Oceananigans.Fields.set!(target_field::Field, metadata::Metadatum, args...; kw...)
    regrid_from_metadata!(target_field, metadata; kw...)
    return target_field
end

function set_metadata_field!(field, data, metadatum)
    full_data = ndims(data) == 2 ? reshape(data, size(data, 1), size(data, 2), 1) : data
    λc, φc = read_file_coords(metadatum)
    set_region_data!(field, full_data, λc, φc, metadatum)
    return nothing
end

# Read the lon/lat cell centers from the NetCDF file using the names supplied
# by the dataset's `longitude_name` / `latitude_name` traits.
function read_file_coords(metadatum)
    ds = Dataset(metadata_path(metadatum))
    λc = ds[longitude_name(metadatum)][:]
    φc = ds[latitude_name(metadatum)][:]
    close(ds)
    reversed_latitude_axis(metadatum.dataset) && reverse!(φc)
    return λc, φc
end

#####
##### Helper functions
#####

"""
    centers_to_interfaces(z_centers)

Compute ``z``-interfaces (cell faces) from cell center positions.
`z_centers` should be sorted most negative first (deepest first).
The top face is placed at 0.0 (sea surface). Interior faces are
midpoints between adjacent centers. The bottom face is extrapolated.

Note: the grid's cell centers (midpoints of faces) will approximately
but not exactly match the input centers when spacing is irregular.
"""
function centers_to_interfaces(z_centers)
    Nz = length(z_centers)
    z_faces = zeros(Nz + 1)

    for k in 1:Nz-1
        z_faces[k+1] = (z_centers[k] + z_centers[k+1]) / 2
    end
    # Extrapolate bottom face
    z_faces[1] = z_centers[1] - (z_faces[2] - z_centers[1])
    return z_faces
end

# Convert missing values to NaN
@inline nan_convert_missing(FT, x::Number) = convert(FT, x)
@inline nan_convert_missing(FT, ::Missing) = convert(FT, NaN)
@inline nan_convert_missing(FT, x, ::Missing) = nan_convert_missing(FT, x)
@inline nan_convert_missing(FT, x, missing_val::Number) = ifelse(ismissing(x) || x == missing_val, convert(FT, NaN), nan_convert_missing(FT, x))

# No units conversion
@inline convert_units(T, units) = T

# Just switch sign!
@inline convert_units(T::FT, ::InverseSign) where FT = - T

# Temperature units
@inline convert_units(T::FT, ::Kelvin) where FT = T - convert(FT, 273.15)
@inline convert_units(T::FT, ::Celsius) where FT = T + convert(FT, 273.15)

# Pressure units
@inline convert_units(P::FT, ::Millibar) where FT = P * convert(FT, 100)

# Precipitation rate (assuming ρ_water = 1000 kg/m³, so 1 mm/hr = 1 kg/m²/hr = 1/3600 kg/m²/s)
@inline convert_units(r::FT, ::MillimetersPerHour) where FT = r / convert(FT, 3600)

# ERA5 total precipitation is an hourly accumulated depth (m); m/hr → kg/m²/s.
@inline convert_units(p::FT, ::MetersPerHour) where FT = p * convert(FT, 1000) / convert(FT, 3600)

# ERA5 ssrd/strd are energy accumulated over the previous hour (J/m²); ÷3600 s → mean W/m².
@inline convert_units(ℐ::FT, ::JoulesPerSquareMeterPerHour) where FT = ℐ / convert(FT, 3600)

# Molar units
@inline convert_units(C::FT, ::Union{MolePerLiter, MolePerKilogram})           where FT = C * convert(FT, 1e3)
@inline convert_units(C::FT, ::Union{MillimolePerLiter, MillimolePerKilogram}) where FT = C * convert(FT, 1)
@inline convert_units(C::FT, ::Union{MicromolePerLiter, MicromolePerKilogram}) where FT = C * convert(FT, 1e-3)
@inline convert_units(C::FT, ::Union{NanomolePerLiter, NanomolePerKilogram})   where FT = C * convert(FT, 1e-6)
@inline convert_units(C::FT, ::MilliliterPerLiter)                             where FT = C / convert(FT, 22.3916)
@inline convert_units(C::FT, ::GramPerKilogramMinus35)                         where FT = C + convert(FT, 35)
@inline convert_units(Φ::FT, ::InverseGravity)                                 where FT = Φ / convert(FT, 9.80665)
@inline convert_units(V::FT, ::CentimetersPerSecond)                           where FT = V / convert(FT, 100)

# Mass fractions (convert to kg/kg)
@inline convert_units(χ::FT, ::DecigramPerKilogram) where FT = χ / convert(FT, 1e4)
@inline convert_units(χ::FT, ::GramPerKilogram) where FT = χ / convert(FT, 1e3)
@inline convert_units(χ::FT, ::WeightPercent) where FT = χ / convert(FT, 100)

# Densities (convert to kg/m^3)
@inline convert_units(ρ::FT, ::HectogramPerCubicMeter) where FT = ρ / convert(FT, 10)
@inline convert_units(ρ::FT, ::CentigramPerCubicCentimeter) where FT = ρ * convert(FT, 10)
@inline convert_units(ρ::FT, ::GramPerCubicCentimeter) where FT = ρ * convert(FT, 1000)

#####
##### Masking data for inpainting
#####

# Fallback for lower and higher bounds: 1e5
lower_bound(metadata, name) = -1f5
higher_bound(metadata, name) = 1f5

"""
$(SIGNATURES)

A boolean field where `true` represents a missing value in the dataset_field.
"""
function compute_mask(metadata::Metadatum, dataset_field,
                      mask_value = default_mask_value(metadata.dataset),
                      minimum_value = lower_bound(metadata, Val(metadata.name)),
                      maximum_value = higher_bound(metadata, Val(metadata.name)))

    grid = dataset_field.grid
    arch = Oceananigans.Architectures.architecture(grid)
    LX, LY, LZ = location(dataset_field)
    mask = Field{LX, LY, LZ}(grid, Bool)

    # Set the mask with zeros where field is defined
    launch!(arch, grid, :xyz, _compute_mask!,
            mask, dataset_field, minimum_value, maximum_value, mask_value)

    return mask
end

@kernel function _compute_mask!(mask, field, min_value, max_value, mask_value)
    i, j, k = @index(Global, NTuple)
    @inbounds mask[i, j, k] = is_masked(field[i, j, k], min_value, max_value, mask_value)
end

@inline is_masked(a, min_value, max_value, mask_value) = isnan(a) | (a ≤ min_value) | (a ≥ max_value) | (a == mask_value)

#####
##### Field / FieldTimeSeries for MetadataSet
#####

"""
$(SIGNATURES)

Build a `NamedTuple` of `Field`s — one per variable in `mset`, keyed by the
verbose dataset variable name. Each value is `Field(mset[name], arch; kw...)`.

Requires `mset` to hold scalar `dates` so each `mset[name]` is a `Metadatum`; for
multi-date sets, build a `NamedTuple` of `FieldTimeSeries` per variable, e.g.
`NamedTuple(name => FieldTimeSeries(mset[name], grid) for name in mset.names)`.
"""
function Oceananigans.Fields.Field(mset::MetadataSet, arch=CPU(); kw...)
    dates = getfield(mset, :dates)
    if !(dates isa AnyDateTime)
        throw(ArgumentError("Field(::MetadataSet) requires a scalar `date`, got a multi-date axis"))
    end
    names = getfield(mset, :names)
    return NamedTuple{names}(map(n -> Field(mset[n], arch; kw...), names))
end
