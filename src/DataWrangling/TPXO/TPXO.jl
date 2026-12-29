module TPXO

export TPXO10Atlas

using DocStringExtensions: TYPEDEF, TYPEDSIGNATURES
using NCDatasets: Dataset
using Oceananigans: Oceananigans
using Oceananigans.Fields: Field, interior, interpolate
using Oceananigans.Grids: Bounded, Center, Face, Flat, LatitudeLongitudeGrid

using ..DataWrangling: DataWrangling, AbstractStaticDataset, inpaint_mask!

download_TPXO_cache::String = ""
function __init__()
    global download_TPXO_cache = DataWrangling.download_cache("TPXO10")
end

"""
$(TYPEDEF)

The TPXO10-atlas-v2 solution for the barotropic tide, on a 1/30° grid
[Egbert and Erofeeva (2002)](@cite egbert2002efficient).

TPXO is licensed, so its files cannot be downloaded: request them at https://www.tpxo.net, then
unpack `grid_tpxo10atlas_v2.nc` together with the elevation and transport files of the constituents
to be forced into `dir`.
"""
struct TPXO10Atlas <: AbstractStaticDataset end

DataWrangling.default_download_directory(::TPXO10Atlas) = download_TPXO_cache

constituent_path(::TPXO10Atlas, dir, variable, constituent) =
    joinpath(dir, string(variable, "_", lowercase(string(constituent)), "_tpxo10_atlas_30_v2.nc"))

atlas_grid_path(::TPXO10Atlas, dir) = joinpath(dir, "grid_tpxo10atlas_v2.nc")

# The atlas grid is an Arakawa C-grid: `lon_u` holds the western faces of the elevation cells and
# `lat_v` their southern faces, so it maps onto a `LatitudeLongitudeGrid` cell for cell. The window's
# `columns` count on past the atlas's last column into the next lap of longitude, so a region across
# the atlas's first meridian is read as one window.
function atlas_window(dataset, dir, region)
    path = atlas_grid_path(dataset, dir)
    isfile(path) ||
        error("$path not found; TPXO10 is licensed and must be downloaded by hand from https://www.tpxo.net")

    λᶠ, φᶠ = Dataset(path) do atlas
        (atlas["lon_u"][:], atlas["lat_v"][:])
    end

    west = mod(first(region.longitude), 360)
    east = west + last(region.longitude) - first(region.longitude)
    south, north = region.latitude

    λ̃ᶠ = vcat(λᶠ, λᶠ .+ 360)
    columns = searchsortedlast(λ̃ᶠ, west):(searchsortedfirst(λ̃ᶠ, east) - 1)
    rows = searchsortedlast(φᶠ, south):(searchsortedfirst(φᶠ, north) - 1)

    grid = LatitudeLongitudeGrid(size = (length(columns), length(rows)),
                                 longitude = (λ̃ᶠ[first(columns)], λ̃ᶠ[last(columns) + 1]),
                                 latitude = (φᶠ[first(rows)], φᶠ[last(rows) + 1]),
                                 topology = (Bounded, Bounded, Flat))

    return (; grid, rows, columns, Nλ = length(λᶠ), west = λ̃ᶠ[first(columns)])
end

with_last_face(indices, ::Type{Center}) = indices
with_last_face(indices, ::Type{Face}) = first(indices):(last(indices) + 1)

# `name` at `rows` and the window's `columns`, read lap by lap of longitude as [longitude, latitude]
function read_window(atlas, name, rows, columns, Nλ)
    laps = fld(first(columns) - 1, Nλ):fld(last(columns) - 1, Nλ)
    pieces = map(laps) do lap
        lap_columns = max(first(columns), lap * Nλ + 1):min(last(columns), (lap + 1) * Nλ)
        atlas[name][rows, (lap_columns .- lap * Nλ)]
    end
    return permutedims(reduce(hcat, pieces))
end

# The atlas stores its arrays as [latitude, longitude], and land as exactly zero in both parts.
function atlas_field(window, path, names, (LX, LY), conversion)
    columns = with_last_face(window.columns, LX)
    rows = with_last_face(window.rows, LY)

    real_data, imaginary_data = Dataset(path) do atlas
        map(name -> read_window(atlas, name, rows, columns, window.Nλ), names)
    end

    land = @. (real_data == 0) & (imaginary_data == 0)
    real_part, imaginary_part = map(data -> inpainted_field(window, conversion .* data, land, (LX, LY)), (real_data, imaginary_data))

    constants = Field{LX, LY, Nothing}(window.grid, ComplexF64)
    interior(constants, :, :, 1) .= complex.(interior(real_part, :, :, 1), interior(imaginary_part, :, :, 1))

    return constants
end

function inpainted_field(window, data, land, (LX, LY))
    mask = Field{LX, LY, Nothing}(window.grid, Bool)
    interior(mask, :, :, 1) .= land
    field = Field{LX, LY, Nothing}(window.grid)
    interior(field, :, :, 1) .= data
    inpaint_mask!(field, mask)
    return field
end

# A region one degree wider than the `nodes` on every side
function nodes_region(nodes)
    λs = first.(nodes)
    φs = last.(nodes)
    return (longitude = (minimum(λs) - 1, maximum(λs) + 1), latitude = (minimum(φs) - 1, maximum(φs) + 1))
end

at_nodes(field, nodes, window) = [interpolate((window.west + mod(λ - window.west, 360), φ), field) for (λ, φ) in nodes]

"""
$(TYPEDSIGNATURES)

Read the harmonic constants of `constituent` at each `(longitude, latitude)` point in `nodes`, by
reading a window of the atlas covering them, inpainting its land, and interpolating onto the exact
points requested. Elevations are stored in millimeters and transports in centimeters squared per
second.
"""
function Oceananigans.BoundaryConditions.tidal_atlas_constants(dataset::TPXO10Atlas, nodes, constituent;
                                                                dir = DataWrangling.default_download_directory(dataset))

    window = atlas_window(dataset, dir, nodes_region(nodes))
    elevation_path = constituent_path(dataset, dir, "h", constituent)
    transport_path = constituent_path(dataset, dir, "u", constituent)

    η_field = atlas_field(window, elevation_path, ("hRe", "hIm"), (Center, Center), 1e-3)
    u_field = atlas_field(window, transport_path, ("uRe", "uIm"), (Face, Center), 1e-4)
    v_field = atlas_field(window, transport_path, ("vRe", "vIm"), (Center, Face), 1e-4)

    return (; sea_surface_height = at_nodes(η_field, nodes, window),
              eastward_transport = at_nodes(u_field, nodes, window),
              northward_transport = at_nodes(v_field, nodes, window))
end

"""
$(TYPEDSIGNATURES)

Read the atlas's water depth `hz`, in meters, at each `(longitude, latitude)` point in `nodes`, inpainting its land.
"""
function DataWrangling.tidal_atlas_depth(dataset::TPXO10Atlas, nodes;
                                         dir = DataWrangling.default_download_directory(dataset))
    window = atlas_window(dataset, dir, nodes_region(nodes))

    depth = Dataset(atlas_grid_path(dataset, dir)) do atlas
        read_window(atlas, "hz", window.rows, window.columns, window.Nλ)
    end

    return at_nodes(inpainted_field(window, depth, depth .== 0, (Center, Center)), nodes, window)
end

end # module TPXO
