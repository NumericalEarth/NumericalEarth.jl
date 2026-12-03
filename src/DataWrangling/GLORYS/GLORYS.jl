module GLORYS

export GLORYSStatic, GLORYSDaily, GLORYSMonthly

using Dates: DateTime, Day, Month
using NCDatasets: NCDatasets, Dataset
using Printf: Printf, @sprintf

using Oceananigans.Fields: Center

using NumericalEarth.DataWrangling: DataWrangling, Metadata, Metadatum, metadata_path

download_GLORYS_cache::String = ""
function __init__()
    global download_GLORYS_cache = DataWrangling.download_cache("GLORYS")
    return nothing
end

# Datasets
abstract type GLORYSDataset end

DataWrangling.default_download_directory(::GLORYSDataset) = download_GLORYS_cache

# This contains "static" variables -- eg the grid
struct GLORYSStatic <: GLORYSDataset end
struct GLORYSDaily <: GLORYSDataset end
struct GLORYSMonthly <: GLORYSDataset end

dataset_name(::GLORYSStatic) = "GLORYSStatic"
dataset_name(::GLORYSDaily) = "GLORYSDaily"
dataset_name(::GLORYSMonthly) = "GLORYSMonthly"

# GLORYS's points lie on the 1/12° lattice through (−180°, −80°): 4320 longitudes from −180 to 179.917°E and 2041
# latitudes from 80°S to 90°N (see `longitude_interfaces` below)
Base.size(::GLORYSDataset, variable) = (4320, 2041, 50)

DataWrangling.all_dates(::GLORYSStatic, var) = [nothing]
DataWrangling.all_dates(::GLORYSDaily, var) = range(DateTime("1993-01-01"), stop=DateTime("2021-06-30"), step=Day(1))
DataWrangling.all_dates(::GLORYSMonthly, var) = range(DateTime("1993-01-01"), stop=DateTime("2021-06-01"), step=Month(1))

# `P1D-m` is a one-day mean, and Copernicus Marine stamps the start of an averaging period rather
# than its center: its monthly means for July 2010 carry 2010-07-01.
DataWrangling.averaging_window(metadatum::Metadatum{<:GLORYSDaily}) =
    (metadatum.dates, metadatum.dates + Day(1))

DataWrangling.averaging_window(metadatum::Metadatum{<:GLORYSMonthly}) = DataWrangling.calendar_month_window(metadatum)

copernicusmarine_dataset_id(::GLORYSStatic) = "cmems_mod_glo_phy_my_0.083deg_static"
copernicusmarine_dataset_id(::GLORYSDaily) = "cmems_mod_glo_phy_my_0.083deg_P1D-m"
copernicusmarine_dataset_id(::GLORYSMonthly) = "cmems_mod_glo_phy_my_0.083deg_P1M-m"

struct CMEMSHourlyAnalysis <: GLORYSDataset end
copernicusmarine_dataset_id(::CMEMSHourlyAnalysis) = "cmems_mod_glo_phy_anfc_0.083deg_PT1H-m"

const GLORYSMetadata{D} = Metadata{<:GLORYSDataset, D}
const GLORYSMetadatum = Metadatum{<:GLORYSDataset}

Base.size(::GLORYSMetadatum) = (4320, 2041, 50, 1)

DataWrangling.reversed_vertical_axis(::GLORYSDataset) = true

DataWrangling.available_variables(::GLORYSDataset) = GLORYS_dataset_variable_names

GLORYS_dataset_variable_names = Dict(
    :temperature => "thetao",
    :depth => "deptho",
    :salinity => "so",
    :sea_ice_concentration => "siconc",
    :sea_ice_thickness => "sithick",
    :u_velocity=> "uo",
    :v_velocity=> "vo",
    :sea_ice_u_velocity => "usi",
    :sea_ice_v_velocity => "vsi",
    :free_surface => "zos",
)

start_date_str(date) = string(date)
end_date_str(date) = string(date)
start_date_str(dates::AbstractVector) = first(dates) |> string
end_date_str(dates::AbstractVector) = last(dates) |> string

DataWrangling.dataset_variable_name(metadata::GLORYSMetadata) = GLORYS_dataset_variable_names[metadata.name]

bbox_strs(::Nothing) = "_nothing", "_nothing"
bbox_strs(c::Number) = @sprintf("_%.1f", c), @sprintf("_%.1f", c)

function bbox_strs(c)
    first = @sprintf("_%.1f", c[1])
    second = @sprintf("_%.1f", c[2])
    return first, second
end

colon2dash(s::String) = replace(s, ":" => "-")

function region_suffix(::Nothing)
    return ""
end

function region_suffix(region)
    w, e = bbox_strs(region.longitude)
    s, n = bbox_strs(region.latitude)
    return string(w, e, s, n, z_suffix(region.z))
end

# A z-restricted download must cache to a distinct file from the full-column one,
# otherwise `skip_existing` returns the wrong (full-depth) file. Regions without
# `z` keep their existing filenames (empty suffix) for backward compatibility.
z_suffix(::Nothing) = ""
z_suffix(z) = string(bbox_strs(z)...)

function metadata_prefix(dataset::GLORYSDataset, name, date, region)
    var = GLORYS_dataset_variable_names[name]
    ds = dataset_name(dataset)
    start_date = start_date_str(date)
    end_date = end_date_str(date)
    suffix = region_suffix(region)
    return string(var, "_",
                  ds, "_",
                  start_date, "_",
                  end_date, suffix) |> colon2dash
end

function DataWrangling.metadata_filename(dataset::GLORYSDataset, name, date, region)
    prefix = metadata_prefix(dataset, name, date, region)
    return string(prefix, ".nc")
end

# "_centred": inpainted data cached before the native cells were centred on GLORYS's points hold every value
# half a cell east and half a cell south of its place, so they are not reused
DataWrangling.inpainted_metadata_filename(metadata::GLORYSMetadatum) =
    string(metadata_prefix(metadata.dataset, metadata.name, metadata.dates, metadata.region), "_inpainted_centred.jld2")

const GLORYS_surface_variables = (:free_surface, :sea_ice_thickness, :sea_ice_concentration,
                                   :sea_ice_u_velocity, :sea_ice_v_velocity)

function DataWrangling.dataset_location(::GLORYSDataset, name)
    name ∈ GLORYS_surface_variables && return (Center, Center, Nothing)
    return (Center, Center, Center)
end

DataWrangling.is_three_dimensional(metadata::GLORYSMetadata) = metadata.name ∉ GLORYS_surface_variables

# Native cells centred on GLORYS's points, so that each value sits where GLORYS has it. With interfaces (−180, 180) and
# (−80, 90), the centres were half a cell (1/24°) east and north of the points; a regional file is matched to the
# native cells by its coordinates, so every value sat half a cell east and south of its place (the global file's
# 2041 rows were averaged pairwise instead). The northernmost row is cut at the pole.
DataWrangling.longitude_interfaces(::GLORYSMetadata) = (-180 - 1/24, 180 - 1/24)
DataWrangling.latitude_interfaces(::GLORYSMetadata) = vcat(range(-80 - 1/24, step = 1/12, length = 2041), 90)

function DataWrangling.z_interfaces(metadata::GLORYSMetadata)
    metadata.name ∈ GLORYS_surface_variables && return (-1.0, 0.0)
    paths = metadata_path(metadata)
    path = paths isa AbstractVector ? first(paths) : paths
    ds = Dataset(path)
    depth = Float64.(ds["depth"][:])   # level depths, positive, from the top down
    close(ds)

    # Interfaces such that every cell's centre (halfway between its interfaces) is at GLORYS's level depth: from the
    # top down, each interface is the mirror of the one above about the level between them. Interfaces halfway
    # between the levels put the centres up to 6.4 m off GLORYS's depths.
    top = first(depth) < 1 ? 0.0 : (3 * depth[1] - depth[2]) / 2   # the surface, or half a spacing above a z-restricted file
    zf = accumulate((f, d) -> 2d - f, depth; init = top)
    issorted(vcat(top, zf); lt = ≤) || error("GLORYS's levels $depth give no increasing interfaces")
    return -reverse(vcat(top, zf))
end

end # module GLORYS

