#####
##### OpenLandMap-soilDB windowed COG reader
#####

# The band of `ds` at overview `level` (0 is native), its geotransform `[x₀, Δλ, 0, y₀, 0, Δφ]`,
# and its pixel window covering `bbox`.
function raster_window(ds, bbox, level)
    band   = ArchGDAL.getband(ds, 1)
    raster = level == 0 ? band : ArchGDAL.getoverview(band, level - 1)
    width, height = ArchGDAL.width(raster), ArchGDAL.height(raster)

    # An overview spans the image with fewer, larger pixels.
    x0, dx, rx, y0, ry, dy = ArchGDAL.getgeotransform(ds)
    geotransform = [x0, dx * ArchGDAL.width(ds) / width, rx, y0, ry, dy * ArchGDAL.height(ds) / height]
    validate_geographic_northup(geotransform)
    validate_wgs84_longitude_latitude(source_coordinate_system_code(ds))

    return raster, geotransform, raster_window_indices(geotransform, width, height, bbox)...
end

function NumericalEarth.DataWrangling.OpenLandMap.cog_window_coordinates(source, bbox::BoundingBox; level = 0)
    configure_vsicurl!()
    return ArchGDAL.read(source) do ds
        _, window... = raster_window(ds, bbox, level)
        return raster_window_coordinates(window...)
    end
end

function NumericalEarth.DataWrangling.OpenLandMap.read_cog_window(source, bbox::BoundingBox; rows = Colon(), level = 0)
    configure_vsicurl!()

    return ArchGDAL.read(source) do ds
        raster, geotransform, column_offset, row_offset, Nx, Ny = raster_window(ds, bbox, level)

        band          = ArchGDAL.getband(ds, 1)
        value_scale   = ArchGDAL.getscale(band)
        value_offset  = ArchGDAL.getoffset(band)
        missing_value = ArchGDAL.getnodatavalue(band)

        # Ascending row j of the window is north-first raster row Ny - j + 1.
        ascending = (1:Ny)[rows]
        first_row = row_offset + Ny - last(ascending)

        raw = ArchGDAL.read(raster, column_offset, first_row, Nx, length(ascending))  # (lon, lat), north-first
        return assemble_raster_window(raw, geotransform, column_offset, first_row, value_scale, value_offset, missing_value)
    end
end
