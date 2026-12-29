module TOPAZ

export TOPAZ4bDaily, TOPAZ4bMonthly, TOPAZECOSMOMonthly

using Dates: DateTime, Day, Month
using DocStringExtensions: TYPEDEF
using NCDatasets: Dataset

using Oceananigans.Fields: Center

using NumericalEarth.DataWrangling: DataWrangling, Metadata, Metadatum, metadata_path,
                                    start_date_str, end_date_str, region_suffix, colon2dash

download_TOPAZ_cache::String = ""
function __init__()
    global download_TOPAZ_cache = DataWrangling.download_cache("TOPAZ")
    return nothing
end

abstract type ArcticReanalysisDataset end

DataWrangling.default_download_directory(::ArcticReanalysisDataset) = download_TOPAZ_cache

"""
$(TYPEDEF)

Daily means of the TOPAZ4b Arctic Ocean physics reanalysis (Copernicus Marine product
`ARCTIC_MULTIYEAR_PHY_002_003`), regridded by Copernicus Marine to a 1/8° latitude-longitude
grid north of 50°N, with eastward and northward velocities on 40 depth levels down to 4000 m.
"""
struct TOPAZ4bDaily <: ArcticReanalysisDataset end

"""
$(TYPEDEF)

Monthly means of the TOPAZ4b Arctic Ocean physics reanalysis; see [`TOPAZ4bDaily`](@ref).
"""
struct TOPAZ4bMonthly <: ArcticReanalysisDataset end

"""
$(TYPEDEF)

Monthly means of the TOPAZ-ECOSMO Arctic Ocean biogeochemistry reanalysis (Copernicus Marine product
`ARCTIC_MULTIYEAR_BGC_002_005`), regridded by Copernicus Marine to a 1/4° latitude-longitude
grid north of 43.5°N on 40 depth levels down to 4000 m.
"""
struct TOPAZECOSMOMonthly <: ArcticReanalysisDataset end

const TOPAZ4bDataset = Union{TOPAZ4bDaily, TOPAZ4bMonthly}

dataset_name(::TOPAZ4bDaily) = "TOPAZ4bDaily"
dataset_name(::TOPAZ4bMonthly) = "TOPAZ4bMonthly"
dataset_name(::TOPAZECOSMOMonthly) = "TOPAZECOSMOMonthly"

copernicusmarine_dataset_id(::TOPAZ4bDaily) = "cmems_mod_arc_phy_my_topaz4_P1D-m"
copernicusmarine_dataset_id(::TOPAZ4bMonthly) = "cmems_mod_arc_phy_my_topaz4_P1M"
copernicusmarine_dataset_id(::TOPAZECOSMOMonthly) = "cmems_mod_arc_bgc_my_ecosmo_P1M"

native_horizontal_resolution(::TOPAZ4bDataset) = 1 / 8
native_horizontal_resolution(::TOPAZECOSMOMonthly) = 1 / 4

southernmost_latitude(::TOPAZ4bDataset) = 50
southernmost_latitude(::TOPAZECOSMOMonthly) = 43.5

Base.size(::TOPAZ4bDataset, variable) = (2880, 321, 40)
Base.size(::TOPAZECOSMOMonthly, variable) = (1440, 187, 40)

DataWrangling.all_dates(::TOPAZ4bDaily, variable) = range(DateTime("1991-01-01"), stop=DateTime("2026-08-31"), step=Day(1))
DataWrangling.all_dates(::TOPAZ4bMonthly, variable) = range(DateTime("1991-01-01"), stop=DateTime("2026-08-01"), step=Month(1))
DataWrangling.all_dates(::TOPAZECOSMOMonthly, variable) = range(DateTime("2007-01-01"), stop=DateTime("2022-12-01"), step=Month(1))

# Copernicus Marine stamps the start of an averaging period
DataWrangling.averaging_window(metadatum::Metadatum{<:TOPAZ4bDaily}) = (metadatum.dates, metadatum.dates + Day(1))
DataWrangling.averaging_window(metadatum::Metadatum{<:TOPAZ4bMonthly}) = DataWrangling.calendar_month_window(metadatum)
DataWrangling.averaging_window(metadatum::Metadatum{<:TOPAZECOSMOMonthly}) = DataWrangling.calendar_month_window(metadatum)

const ArcticReanalysisMetadata{D} = Metadata{<:ArcticReanalysisDataset, D}
const ArcticReanalysisMetadatum = Metadatum{<:ArcticReanalysisDataset}

Base.size(metadatum::ArcticReanalysisMetadatum) = (size(metadatum.dataset, metadatum.name)..., 1)

DataWrangling.reversed_vertical_axis(::ArcticReanalysisDataset) = true

TOPAZ_dataset_variable_names = Dict(
    :temperature => "thetao",
    :salinity => "so",
    :u_velocity => "vxo",
    :v_velocity => "vyo",
    :free_surface => "zos",
    :sea_ice_concentration => "siconc",
    :sea_ice_thickness => "sithick",
    :snow_thickness => "sisnthick",
    :sea_ice_u_velocity => "vxsi",
    :sea_ice_v_velocity => "vysi",
)

ECOSMO_dataset_variable_names = Dict(
    :nitrate => "no3",
    :phosphate => "po4",
    :silicate => "si",
    :dissolved_oxygen => "o2",
    :chlorophyll => "chl",
    :phytoplankton_carbon => "phyc",
    :zooplankton_carbon => "zooc",
)

dataset_variable_names(::TOPAZ4bDataset) = TOPAZ_dataset_variable_names
dataset_variable_names(::TOPAZECOSMOMonthly) = ECOSMO_dataset_variable_names

DataWrangling.available_variables(dataset::ArcticReanalysisDataset) = dataset_variable_names(dataset)
DataWrangling.dataset_variable_name(metadata::ArcticReanalysisMetadata) = dataset_variable_names(metadata.dataset)[metadata.name]

function metadata_prefix(dataset::ArcticReanalysisDataset, name, date, region)
    var = dataset_variable_names(dataset)[name]
    return string(var, "_",
                  dataset_name(dataset), "_",
                  start_date_str(date), "_",
                  end_date_str(date), region_suffix(region)) |> colon2dash
end

DataWrangling.metadata_filename(dataset::ArcticReanalysisDataset, name, date, region) =
    string(metadata_prefix(dataset, name, date, region), ".nc")

DataWrangling.inpainted_metadata_filename(metadata::ArcticReanalysisMetadatum) =
    string(metadata_prefix(metadata.dataset, metadata.name, metadata.dates, metadata.region), "_inpainted_centred.jld2")

const TOPAZ_surface_variables = (:free_surface, :sea_ice_concentration, :sea_ice_thickness, :snow_thickness,
                                 :sea_ice_u_velocity, :sea_ice_v_velocity)

function DataWrangling.dataset_location(::ArcticReanalysisDataset, name)
    name ∈ TOPAZ_surface_variables && return (Center, Center, Nothing)
    return (Center, Center, Center)
end

DataWrangling.is_three_dimensional(metadata::ArcticReanalysisMetadata) = metadata.name ∉ TOPAZ_surface_variables

# Cells centred on the regridded points, -180 + nΔ °E and φₛ + nΔ °N; the northernmost row is cut at the pole.
function DataWrangling.longitude_interfaces(metadata::ArcticReanalysisMetadata)
    Δ = native_horizontal_resolution(metadata.dataset)
    return (-180 - Δ/2, 180 - Δ/2)
end

function DataWrangling.latitude_interfaces(metadata::ArcticReanalysisMetadata)
    Δ = native_horizontal_resolution(metadata.dataset)
    Ny = size(metadata.dataset, metadata.name)[2]
    return vcat(range(southernmost_latitude(metadata.dataset) - Δ/2, step=Δ, length=Ny), 90)
end

function DataWrangling.z_interfaces(metadata::ArcticReanalysisMetadata)
    metadata.name ∈ TOPAZ_surface_variables && return (-1.0, 0.0)
    paths = metadata_path(metadata)
    path = paths isa AbstractVector ? first(paths) : paths
    depth = Dataset(path) do ds
        Float64.(ds["depth"][:])
    end
    interfaces = depth_interfaces(depth)
    all(>(0), diff(interfaces)) || error("$(dataset_name(metadata.dataset))'s depths $depth give non-increasing interfaces")
    return -reverse(interfaces)
end

# The levels start at the surface and are unevenly spaced, so no interfaces can centre every cell
# on its level; they sit halfway between levels instead. The top is the surface unless the file is restricted in depth.
function depth_interfaces(depth)
    length(depth) == 1 && return [0.0, max(2first(depth), 1.0)]
    midpoints = (depth[1:end-1] .+ depth[2:end]) ./ 2
    top = max(0.0, (3depth[1] - depth[2]) / 2)
    bottom = (3depth[end] - depth[end-1]) / 2
    return vcat(top, midpoints, bottom)
end

end # module TOPAZ
