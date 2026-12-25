module GLORYS

export GLORYSStatic, GLORYSDaily, GLORYSMonthly

using Dates: DateTime, Day, Month
using NCDatasets: NCDatasets, Dataset

using Oceananigans.Fields: Center

using NumericalEarth.DataWrangling: DataWrangling, Metadata, Metadatum, metadata_path, retrieve_window,
                                    start_date_str, end_date_str, region_suffix, colon2dash

download_GLORYS_cache::String = ""
function __init__()
    global download_GLORYS_cache = DataWrangling.download_cache("GLORYS")
    return nothing
end

# Datasets
abstract type GLORYSDataset end

DataWrangling.default_download_directory(::GLORYSDataset) = download_GLORYS_cache
DataWrangling.default_horizontal_padding(::GLORYSDataset) = 1/6  # two native (1/12°) cells

# This contains "static" variables -- eg the grid
struct GLORYSStatic <: GLORYSDataset end
struct GLORYSDaily <: GLORYSDataset end
struct GLORYSMonthly <: GLORYSDataset end

dataset_name(::GLORYSStatic) = "GLORYSStatic"
dataset_name(::GLORYSDaily) = "GLORYSDaily"
dataset_name(::GLORYSMonthly) = "GLORYSMonthly"

Base.size(::GLORYSDataset, variable) = (4320, 2041, 50)

DataWrangling.all_dates(::GLORYSStatic, var) = [nothing]
DataWrangling.all_dates(::GLORYSDaily, var) = range(DateTime("1993-01-01"), stop=DateTime("2021-06-30"), step=Day(1))
DataWrangling.all_dates(::GLORYSMonthly, var) = range(DateTime("1993-01-01"), stop=DateTime("2021-06-01"), step=Month(1))

# `P1D-m` is a one-day mean, and Copernicus Marine stamps the start of an averaging period rather
# than its center: its monthly means for July 2010 carry 2010-07-01.
DataWrangling.averaging_window(metadatum::Metadatum{<:GLORYSDaily})   = (metadatum.dates, metadatum.dates + Day(1))
DataWrangling.averaging_window(metadatum::Metadatum{<:GLORYSMonthly}) = DataWrangling.calendar_month_window(metadatum)

# The bathymetry of the GLORYS model itself: its static sea floor depth, `deptho`
DataWrangling.matching_bathymetry(::GLORYSDataset; region = nothing, dir = download_GLORYS_cache) = Metadatum(:depth; dataset = GLORYSStatic(), region, dir)

copernicusmarine_dataset_id(::GLORYSStatic)  = "cmems_mod_glo_phy_my_0.083deg_static"
copernicusmarine_dataset_id(::GLORYSDaily)   = "cmems_mod_glo_phy_my_0.083deg_P1D-m"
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

DataWrangling.dataset_variable_name(metadata::GLORYSMetadata) = GLORYS_dataset_variable_names[metadata.name]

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

DataWrangling.inpainted_metadata_filename(metadata::GLORYSMetadatum) = 
    string(metadata_prefix(metadata.dataset, metadata.name, metadata.dates, metadata.region), "_inpainted_centered.jld2")

# Ice-free ocean and land are both missing in the sea-ice variables, and both read as zero ice.
function DataWrangling.retrieve_data(metadata::GLORYSMetadatum)
    data, _, _ = retrieve_window(metadata, :, :)
    if metadata.name ∈ (:sea_ice_thickness, :sea_ice_concentration)
        data = coalesce.(data, zero(eltype(metadata)))
    end
    return DataWrangling.is_three_dimensional(metadata) ? data : dropdims(data, dims=3)
end

const GLORYS_surface_variables = (:free_surface, 
                                  :depth, 
                                  :sea_ice_thickness, 
                                  :sea_ice_concentration,
                                  :sea_ice_u_velocity, 
                                  :sea_ice_v_velocity)

function DataWrangling.dataset_location(::GLORYSDataset, name)
    name ∈ GLORYS_surface_variables && return (Center, Center, Nothing)
    return (Center, Center, Center)
end

DataWrangling.is_three_dimensional(metadata::GLORYSMetadata) = metadata.name ∉ GLORYS_surface_variables

# Cells centred on GLORYS's points, -180 + n/12 °E and -80 + n/12 °N; the northernmost row is cut at the pole.
DataWrangling.longitude_interfaces(::GLORYSMetadata) = (-180 - 1/24, 180 - 1/24)
DataWrangling.latitude_interfaces(::GLORYSMetadata)  = vcat(range(-80 - 1/24, step=1/12, length=2041), 90)

function DataWrangling.z_interfaces(metadata::GLORYSMetadata)
    metadata.name ∈ GLORYS_surface_variables && return (-1.0, 0.0)
    paths = metadata_path(metadata)
    path = paths isa AbstractVector ? first(paths) : paths
    ds = Dataset(path)
    depth = Float64.(ds["depth"][:])
    close(ds)

    # Each interface is the mirror of the one above about the level between them,
    # so that cell centres are at GLORYS's depths. `top` is the surface unless the file is restricted in depth.
    top = first(depth) < 1 ? 0.0 : (3depth[1] - depth[2]) / 2
    interfaces = accumulate((above, level) -> 2level - above, depth; init=top)
    pushfirst!(interfaces, top)
    all(>(0), diff(interfaces)) || error("GLORYS's depths $depth give non-increasing interfaces")

    return -reverse(interfaces)
end

end # module GLORYS

