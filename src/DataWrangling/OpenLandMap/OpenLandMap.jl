module OpenLandMap

export OpenLandMapSoilDB

using Downloads: Downloads
using NCDatasets: NCDataset, defDim, defVar
using Oceananigans: Center, Face
using Oceananigans.Grids: LatitudeLongitudeGrid, znodes
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.DistributedComputations: @root
using Oceananigans.Utils: TYPEDSIGNATURES

using ..DataWrangling: DataWrangling, AbstractStaticDataset, Metadatum, BoundingBox, Dataset,
                       WeightPercent, GramPerCubicCentimeter,
                       metadata_path, dataset_variable_name, bounding_box_suffix, valid_area_mean!

import Oceananigans

download_OpenLandMap_cache::String = ""
function __init__()
    global download_OpenLandMap_cache = DataWrangling.download_cache("OpenLandMap")
    return nothing
end

"""
    OpenLandMapSoilDB <: AbstractStaticDataset

OpenLandMap-soilDB global soil properties at 30 m (Hengl et al., 2026), predicted
from spatiotemporal machine learning over Landsat/MODIS/Sentinel covariates.

Delivers static soil texture mass fractions (`:sand_fraction`, `:silt_fraction`,
`:clay_fraction`, in kg/kg) and fine-earth bulk density (`:bulk_density`, in
kg/m³) over the three native depth intervals 0–30, 30–60, and 60–100 cm — stored
as a three-dimensional field whose vertical axis carries the depths (deepest
first). Data are plain geographic EPSG:4326 so no reprojection is needed.

Because the global grid is ~1.44M × 528k cells, this dataset is read in regional
windows only: construct the [`Metadatum`](@ref) with a longitude/latitude
[`BoundingBox`](@ref). Reading the cloud-optimized GeoTIFFs requires ArchGDAL to
be loaded (`using ArchGDAL`); access is anonymous, no credentials needed.

Coverage spans latitudes −56° to 76° (Antarctica excluded); permanent ice and
sand deserts are masked to `NaN` (pass `inpainting` to `Field` to fill them).

`OpenLandMapSoilDB(; level = 0)` reads the COGs' averaged overviews at `level > 0`, where
each cell is a block of 2^`level` × 2^`level` native cells (30 m × 2^`level`).

On a latitude-longitude grid whose layers are the dataset's depth intervals, each cell takes the
area-weighted mean of the dataset's cells under it, masked values left out; a cell with none is `NaN`.
Other grids are interpolated bilinearly.

Data source: https://stac.openlandmap.org/ (CC-BY 4.0).

```jldoctest
using NumericalEarth

metadatum = Metadatum(:clay_fraction;
                      dataset = OpenLandMapSoilDB(),
                      region = BoundingBox(longitude = (-112.3, -111.9),
                                           latitude  = (36.0, 36.4)))

metadatum.filename

# output
"OpenLandMap_clay_fraction_lon_-112.3_-111.9_lat_36.0_36.4.nc"
```
"""
struct OpenLandMapSoilDB <: AbstractStaticDataset
    level :: Int
end

OpenLandMapSoilDB(; level = 0) = OpenLandMapSoilDB(level)

const OpenLandMapSoilDBMetadatum = Metadatum{<:OpenLandMapSoilDB}

OpenLandMap_dataset_variable_names = Dict(
    :sand_fraction => "sand",
    :silt_fraction => "silt",
    :clay_fraction => "clay",
    :bulk_density  => "bd")

# Per-variable cloud-optimized GeoTIFF location. Texture and bulk density live
# under different versioned mosaic directories, so each is pinned individually.
# Resolved from the OpenLandMap STAC at build time; scale/offset/nodata are read
# from each COG band directly (not hardcoded here).
OpenLandMap_cog_sources = Dict(
    :sand_fraction => (slug = "sand.tot_iso.11277.2020.wpct", directory = "global_soil_props_v20250523",        version = "v20250523"),
    :silt_fraction => (slug = "silt.tot_iso.11277.2020.wpct", directory = "global_soil_props_v20250523",        version = "v20250523"),
    :clay_fraction => (slug = "clay.tot_iso.11277.2020.wpct", directory = "global_soil_props_v20250523",        version = "v20250523"),
    :bulk_density  => (slug = "bd.core_iso.11272.2017.g.cm3", directory = "global_soil_props_v20250204_mosaics", version = "v20250204"))

const OpenLandMap_s3_base = "https://s3.opengeohub.org/global-soil"

# Depth intervals, deepest first.
const OpenLandMap_depths = ("b60cm..100cm", "b30cm..60cm", "b0cm..30cm")

const OpenLandMap_date_range = "20200101_20221231"

cog_url(source, depth) = string(OpenLandMap_s3_base, "/", source.directory, "/",
    source.slug, "_m_30m_", depth, "_", OpenLandMap_date_range,
    "_g_epsg.4326_", source.version, ".tif")

#####
##### Dataset traits
#####

DataWrangling.available_variables(::OpenLandMapSoilDB) = OpenLandMap_dataset_variable_names
DataWrangling.default_download_directory(::OpenLandMapSoilDB) = download_OpenLandMap_cache

# True COG extent (EPSG:4326 cell faces); Δλ = Δφ = 0.00025° × 2^level. Coverage is
# latitudes −56° to 76°, not the full globe.
Base.size(dataset::OpenLandMapSoilDB, variable) = (1440004 >> dataset.level, 528004 >> dataset.level, 3)
DataWrangling.longitude_interfaces(::OpenLandMapSoilDB) = (-180.0005, 180.0005)
DataWrangling.latitude_interfaces(::OpenLandMapSoilDB)  = (-56.0005, 76.0005)

# Faces of the 60–100 / 30–60 / 0–30 cm intervals, increasing upward (m).
DataWrangling.z_interfaces(::OpenLandMapSoilDB) = [-1.0, -0.6, -0.3, 0.0]
DataWrangling.reversed_vertical_axis(::OpenLandMapSoilDB) = false

#####
##### Metadatum traits
#####

DataWrangling.is_three_dimensional(::OpenLandMapSoilDBMetadatum) = true
DataWrangling.dataset_variable_name(data::OpenLandMapSoilDBMetadatum) = OpenLandMap_dataset_variable_names[data.name]
DataWrangling.longitude_name(::OpenLandMapSoilDBMetadatum) = "lon"
DataWrangling.latitude_name(::OpenLandMapSoilDBMetadatum)  = "lat"

# The windowed reader already decodes COG integers to physical units (percent for
# texture, g/cm³ for bulk density) and masks nodata to NaN. `conversion_units`
# applies only the final unit conversion to model units.
function DataWrangling.conversion_units(metadatum::OpenLandMapSoilDBMetadatum)
    if metadatum.name ∈ (:sand_fraction, :silt_fraction, :clay_fraction)
        return WeightPercent()
    elseif metadatum.name == :bulk_density
        return GramPerCubicCentimeter()
    else
        return nothing
    end
end

Oceananigans.Fields.location(::OpenLandMapSoilDBMetadatum) = (Center, Center, Center)

#####
##### Regridding onto a model grid
#####

# Texture and bulk density stand for the soil of a whole model cell, so a cell takes the area
# mean of the dataset's cells under it rather than the value at its center.
function DataWrangling.interpolate_physical!(target, source, metadatum::OpenLandMapSoilDBMetadatum)
    averages_by_area(target.grid, metadatum.dataset) || return DataWrangling.interpolate_physical!(target, source)
    return valid_area_mean!(target, source)
end

averages_by_area(grid, dataset) = false
averages_by_area(grid::ImmersedBoundaryGrid, dataset) = averages_by_area(grid.underlying_grid, dataset)

# The mean is taken layer by layer, so the grid's layers have to be the depth intervals.
function averages_by_area(grid::LatitudeLongitudeGrid, dataset::OpenLandMapSoilDB)
    layer_faces = znodes(grid, Center(), Center(), Face())
    isnothing(layer_faces) && return false
    depth_interval_faces = DataWrangling.z_interfaces(dataset)
    return length(layer_faces) == length(depth_interval_faces) && Array(layer_faces) ≈ depth_interval_faces
end

# Masked cells (ice, sand deserts, water, outside −56°–76°) stay NaN by default.
# Pass an explicit `inpainting = NearestNeighborInpainting(n)` to `Field` to fill them.
DataWrangling.default_inpainting(::OpenLandMapSoilDBMetadatum) = nothing

#####
##### Regional-window filename (variable + region)
#####

DataWrangling.metadata_filename(dataset::OpenLandMapSoilDB, name, date, region) =
    string("OpenLandMap_", name, dataset.level == 0 ? "" : "_level_$(dataset.level)", "_",
           bounding_box_suffix(region), ".nc")

function DataWrangling.validate_dataset_coverage(grid, metadata::OpenLandMapSoilDBMetadatum)
    region = metadata.region
    if !(region isa BoundingBox) || isnothing(region.longitude) || isnothing(region.latitude)
        error("OpenLandMapSoilDB() must be used with a bounded region. " *
              "The global 30 m grid is ~1.44M × 528k cells and is never read in full. " *
              "Build the metadatum with a longitude/latitude BoundingBox, e.g.\n" *
              "    metadatum = Metadatum(:clay_fraction; dataset = OpenLandMapSoilDB(),\n" *
              "                          region = BoundingBox(longitude = (λ₁, λ₂), latitude = (φ₁, φ₂)))")
    end

    # Coverage is latitudes −56° to 76° (longitude is global); reject a box with no overlap.
    φ_south, φ_north = DataWrangling.latitude_interfaces(metadata.dataset)
    if region.latitude[2] < φ_south || region.latitude[1] > φ_north
        error("OpenLandMapSoilDB latitude coverage is $(φ_south)° to $(φ_north)°; " *
              "requested latitude = $(region.latitude).")
    end
    return nothing
end

#####
##### Download: window each depth COG into a stacked regional NetCDF
#####

function Downloads.download(metadatum::OpenLandMapSoilDBMetadatum)
    DataWrangling.validate_dataset_coverage(nothing, metadatum)

    nc_path = metadata_path(metadatum)
    @root if !isfile(nc_path)
        source = OpenLandMap_cog_sources[metadatum.name]
        sources = ["/vsicurl/" * cog_url(source, depth) for depth in OpenLandMap_depths]
        name = dataset_variable_name(metadatum)
        @info "Downloading OpenLandMap-soilDB (30 m × 2^$(metadatum.dataset.level)) $(metadatum.name) over $(summary(metadatum.region))..."
        cog_window_to_netcdf(sources, nc_path, name, metadatum.region; metadatum.dataset.level)
    end
    return nc_path
end

# Read the stacked (lon, lat, depth) regional NetCDF; the vertical axis is already
# deepest-first (increasing upward), so no reversal is needed.
function DataWrangling.retrieve_data(metadata::OpenLandMapSoilDBMetadatum)
    path = metadata_path(metadata)
    name = dataset_variable_name(metadata)
    data = Dataset(path) do ds
        Array(ds[name][:, :, :])
    end
    return data
end

# The 30 m regional window is large and regridded by window.
DataWrangling.windowed_retrieval(::OpenLandMapSoilDB) = true

"""
    read_cog_window(source, bbox; rows = Colon(), level = 0)

Read the `bbox` longitude/latitude window from a single-band EPSG:4326
cloud-optimized GeoTIFF `source`, decode raw integers to physical units (mask
nodata → `NaN`, then apply the band `scale`/`offset`), and return
`(longitude, latitude, data)` with ascending, cell-center coordinates (latitude
south-to-north, per CF convention). `rows` selects the window's rows, counted
from 1 at its southern edge, and `level > 0` reads the overview averaging 2^`level` native
cells along each axis.

Implemented in `ext/NumericalEarthArchGDALExt/openlandmap.jl` when ArchGDAL is loaded; the
fallback below fires only when the extension is not active.
"""
read_cog_window(source, bbox; rows = Colon(), level = 0) =
    error("Reading OpenLandMap COGs requires the ArchGDAL package. Load it with `using ArchGDAL`.")

"""
    cog_window_coordinates(source, bbox; level = 0)

Return the ascending cell-center `(longitude, latitude)` of the `bbox` window of the
cloud-optimized GeoTIFF `source` at overview `level`, without reading its data.
"""
cog_window_coordinates(source, bbox; level = 0) =
    error("Reading OpenLandMap COGs requires the ArchGDAL package. Load it with `using ArchGDAL`.")

# Window each depth COG in `sources` (deepest-first) over `bbox` at overview `level` and stack them
# into a `(lon, lat, depth)` NetCDF at `nc_path`, in bands of latitude rows holding at most
# `strip_bytes` of data, so that the window is never resident. All depths share one grid.
# The file is written beside `nc_path` and moved there once complete.
function cog_window_to_netcdf(sources, nc_path, variable_name, bbox; level = 0, strip_bytes = 2^30)
    longitude, latitude = cog_window_coordinates(first(sources), bbox; level)
    Nx, Ny, Nz = length(longitude), length(latitude), length(sources)

    # A strip at least one chunk tall spans whole chunks.
    chunk = [min(512, Nx), min(512, Ny), Nz]
    strip_rows = clamp(fld(strip_bytes, Nx * Nz * sizeof(Float32)), 1, Ny)
    strip_rows >= chunk[2] && (strip_rows -= strip_rows % chunk[2])

    # Interval midpoints (m) from the dataset's depth faces, deepest first.
    z = DataWrangling.z_interfaces(OpenLandMapSoilDB())
    depth_centers = Nz == length(z) - 1 ? (z[1:end-1] .+ z[2:end]) ./ 2 : collect(1.0:Nz)

    partial_path = nc_path * ".partial"
    NCDataset(partial_path, "c") do ds
        defDim(ds, "lon", Nx)
        defDim(ds, "lat", Ny)
        defDim(ds, "depth", Nz)

        lon_var   = defVar(ds, "lon", Float64, ("lon",);
                           attrib = ["units" => "degrees_east", "long_name" => "longitude"])
        lat_var   = defVar(ds, "lat", Float64, ("lat",);
                           attrib = ["units" => "degrees_north", "long_name" => "latitude"])
        depth_var = defVar(ds, "depth", Float64, ("depth",);
                           attrib = ["units" => "m", "long_name" => "depth interval midpoint"])
        data_var  = defVar(ds, variable_name, Float32, ("lon", "lat", "depth"); chunksizes = chunk)

        lon_var[:]   = longitude
        lat_var[:]   = latitude
        depth_var[:] = depth_centers

        for first_row in 1:strip_rows:Ny
            rows = first_row:min(first_row + strip_rows - 1, Ny)
            strip = Array{Float32}(undef, Nx, length(rows), Nz)
            for (k, source) in enumerate(sources)
                strip[:, :, k] = last(read_cog_window(source, bbox; rows, level))
            end
            data_var[:, rows, :] = strip
        end
    end
    mv(partial_path, nc_path; force = true)

    return nothing
end

#####
##### Windowing and decoding, independent of the GDAL reader
#####

# The windowing math and the north→south row reversal below assume a north-up,
# axis-aligned geographic (EPSG:4326, degrees) grid.
function validate_geographic_northup(geotransform)
    _, dx, rx, _, ry, dy = geotransform
    (rx == 0 && ry == 0) ||
        error("Windowed COG reader requires an axis-aligned grid (no rotation/shear); " *
              "got geotransform $geotransform.")
    (dx > 0 && dy < 0) ||
        error("Windowed COG reader assumes west→east (Δλ > 0) and north→south (Δφ < 0) " *
              "pixel order; got Δλ = $dx, Δφ = $dy.")
    return nothing
end

"""
$(TYPEDSIGNATURES)

Check that `coordinate_system_code` identifies WGS84 longitude and latitude in
degrees (EPSG:4326). WGS84 means World Geodetic System 1984, a standard reference
system defining Earth's shape and how coordinates locate points on it.
EPSG:4326 is the catalog code for its longitude/latitude representation.
Accept `nothing` when no code is available, leaving the coordinate system unverified.
"""
function validate_wgs84_longitude_latitude(coordinate_system_code)
    isnothing(coordinate_system_code) || coordinate_system_code == 4326 ||
        error("Expected WGS84 longitude/latitude in degrees (EPSG:4326), " *
              "but the source declares EPSG:$coordinate_system_code.")
    return nothing
end

"""
$(TYPEDSIGNATURES)

Return `(column_offset, row_offset, Nx, Ny)` for a rectangular raster patch covering
the longitude/latitude bounds `bbox`, padded by one pixel and clipped to the image.
Offsets count columns and rows from zero; `Nx` and `Ny` are the patch's pixel counts.
The full image has `width` columns and `height` rows, ordered west to east and north
to south, with `geotransform = [western_edge, longitude_spacing, 0,
northern_edge, 0, latitude_spacing]` in degrees and negative `latitude_spacing`.
"""
function raster_window_indices(geotransform, width, height, bbox)
    x0, dx, _, y0, _, dy = geotransform
    W, E = bbox.longitude
    S, N = bbox.latitude

    # Pad one native cell on each side so the window is a strict superset of the
    # framework's center-bracketed native grid; otherwise the grid can hold one
    # more cell than the file, forcing a clamped read that shifts the whole
    # window by a pixel and duplicates the outermost row/column.
    column_offset = clamp(floor(Int, (W - x0) / dx) - 1, 0, width - 1)
    row_offset    = clamp(floor(Int, (N - y0) / dy) - 1, 0, height - 1)
    Nx            = clamp(ceil(Int, (E - x0) / dx) + 1 - column_offset, 1, width - column_offset)
    Ny            = clamp(ceil(Int, (S - y0) / dy) + 1 - row_offset, 1, height - row_offset)

    return column_offset, row_offset, Nx, Ny
end

"""
$(TYPEDSIGNATURES)

Return a `Float32` array of physical values with the same shape as `raw`.
Replace values equal to `missing_value` with `NaN`, then decode all other values
as `value * value_scale + value_offset`. Use `missing_value = nothing` when
the raster has no missing-value marker.
"""
function decode_raster_values(raw, value_scale, value_offset, missing_value)
    decoded = Array{Float32}(undef, size(raw))
    @inbounds for idx in eachindex(raw)
        value = Float64(raw[idx])
        is_nodata = !isnothing(missing_value) && isequal(value, missing_value)
        decoded[idx] = is_nodata ? NaN32 : Float32(value * value_scale + value_offset)
    end
    return decoded
end

"""
$(TYPEDSIGNATURES)

Return the ascending pixel-center `(longitude, latitude)` of an `Nx × Ny` raster patch whose
first pixel sits `column_offset` columns and `row_offset` rows (from zero, west to east and north
to south) into the image of `geotransform`.
"""
function raster_window_coordinates(geotransform, column_offset, row_offset, Nx, Ny)
    x0, dx, _, y0, _, dy = geotransform

    # Pixel centers lie half a pixel inward from their western and northern edges.
    longitude = [x0 + (column_offset + i - 0.5) * dx for i in 1:Nx]
    latitude  = reverse([y0 + (row_offset + j - 0.5) * dy for j in 1:Ny])

    return longitude, latitude
end

"""
$(TYPEDSIGNATURES)

Return `(longitude, latitude, data)` for a rectangular raster patch `raw`, whose
first dimension runs west to east and second dimension runs north to south.
The `geotransform` contains the full image's western and northern edges and pixel
spacing in degrees as `[western_edge, longitude_spacing, 0, northern_edge, 0,
latitude_spacing]`. `column_offset` and `row_offset` locate the patch's first
pixel within that image, counting from zero.

Compute pixel-center coordinates and reorder latitude and data from south to north.
Replace `missing_value` with `NaN`. Convert each remaining value `v` to
`Float32(v * value_scale + value_offset)`.
"""
function assemble_raster_window(raw, geotransform, column_offset, row_offset, value_scale, value_offset, missing_value)
    longitude, latitude = raster_window_coordinates(geotransform, column_offset, row_offset, size(raw)...)
    # Reverse north-first rows so the data run south to north.
    data = reverse(decode_raster_values(raw, value_scale, value_offset, missing_value), dims = 2)

    return longitude, latitude, data
end

end # module OpenLandMap
