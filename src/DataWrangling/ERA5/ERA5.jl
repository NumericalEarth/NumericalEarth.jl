module ERA5

# 2-D data
export ERA5HourlySingleLevel, ERA5MonthlySingleLevel, ERA5YearlySingleLevel
export ERA5HourlyLand, ERA5MonthlyLand

# 3-D data
export ERA5HourlyPressureLevels, ERA5MonthlyPressureLevels, ERA5_all_pressure_levels, pressure_field, hPa
export standard_atmosphere_z_interfaces, mean_geopotential_z_interfaces

using Dates: Dates, DateTime, Month, Hour
using Downloads: Downloads
using Oceananigans: Oceananigans, location
using Oceananigans.DistributedComputations: @root
using Oceananigans.Architectures: CPU
using Oceananigans.BoundaryConditions: fill_halo_regions!, FieldBoundaryConditions
using Oceananigans.Fields: Field, Center, CenterField, set!
using Oceananigans.OutputReaders: Cyclical, Linear, Clamp, FieldTimeSeries, TimeSeriesInterpolation, FlavorOfFTS, time_indices
using Oceananigans.TimeSteppers: Clock
using Oceananigans.Utils: SIGNATURES, TYPEDSIGNATURES
using NCDatasets: NCDatasets
using Printf: Printf, @sprintf
using Statistics: Statistics, mean

using ..DataWrangling: Nearest, Column
using ..DataWrangling: DataWrangling, Metadata, Metadatum, MetadataSet, InverseGravity,
                       MetersPerHour, JoulesPerSquareMeterPerHour, metadata_path, metadata_filename,
                       native_grid, dataset_variable_name, available_variables, retrieve_data,
                       native_times, set_metadata_field!, DatasetBackend, PrefetchingBackend, BoundingBox, group_by_calendar_month,
                       instantiate, DatewiseFilename, cyclical_time_indexing, clock_time_type,
                       validate_time_coverage, unzip, is_zip,
                       retrieve_with_retries
using ..DataWrangling: default_cds_client, cds_retrieve
using ..DataWrangling: PressureLevelVerticalDiscretization, PressureLevelGrid, NearestNeighborInpainting


download_ERA5_cache::String = ""

function __init__()
    global download_ERA5_cache = DataWrangling.download_cache("ERA5")
    return nothing
end

#####
##### ERA5 Datasets
#####

abstract type ERA5Dataset end

DataWrangling.default_download_directory(::ERA5Dataset) = download_ERA5_cache

# ERA5 stores latitude north-to-south (90 → -90); flip on read
DataWrangling.reversed_latitude_axis(::ERA5Dataset) = true

const ERA5Metadata{D} = Metadata{<:ERA5Dataset, D}
const ERA5Metadatum = Metadatum{<:ERA5Dataset}

#####
##### Grid interfaces
#####

# ERA5 global coverage: 0-359.75 longitude, -90 to 90 latitude at 0.25 degree resolution
DataWrangling.longitude_interfaces(::ERA5Metadata) = (-0.125, 359.875)
DataWrangling.latitude_interfaces(::ERA5Metadata) = (-90, 90)
DataWrangling.default_horizontal_padding(::ERA5Dataset) = 1/2  # two native (1/4°) cells

# Regional files can carry any number of padding rows. ERA5 samples latitude
# on cell faces, so locate the window by the centers of the pairs we average.
function DataWrangling.latitude_mapping(metadata::Metadata{<:ERA5Dataset, <:Any, <:BoundingBox}, φc)
    Δφ = 180 / size(metadata)[2]
    if isapprox(first(φc), round(first(φc) / Δφ) * Δφ; atol=Δφ / 4)
        centers = (@view(φc[1:end-1]) .+ @view(φc[2:end])) ./ 2
        return centers, DataWrangling.AverageNorthSouth()
    end
    return φc, nothing
end

# ERA5 single-levels (2-D) data product
DataWrangling.z_interfaces(::ERA5Metadata) = (0, 1)

# ERA5 data is stored as Float32
Base.eltype(::ERA5Metadata) = Float32

#####
##### Shared filename utilities
#####

function date_str(date::DateTime)
    y = Dates.year(date)
    m = lpad(Dates.month(date), 2, '0')
    d = lpad(Dates.day(date),   2, '0')
    h = lpad(Dates.hour(date),  2, '0')
    return "$(y)-$(m)-$(d)T$(h)"
end

start_date_str(date::DateTime) = date_str(date)
end_date_str(date::DateTime) = date_str(date)
start_date_str(dates::AbstractVector) = date_str(first(dates))
end_date_str(dates::AbstractVector) = date_str(last(dates))

colon2dash(s::String) = replace(s, ":" => "-")
underscore_spaces(s::String) = replace(s, " " => "_")

function bbox_strs(::Nothing)
    return "_nothing", "_nothing"
end

bbox_strs(c::Number) = @sprintf("_%.1f", c), @sprintf("_%.1f", c)

function bbox_strs(c)
    first = @sprintf("_%.1f", c[1])
    second = @sprintf("_%.1f", c[2])
    return first, second
end

region_suffix(::Nothing) = ""

function region_suffix(region)
    w, e = bbox_strs(region.longitude)
    s, n = bbox_strs(region.latitude)
    return string(w, e, s, n)
end

function metadata_prefix(dataset::ERA5Dataset, name, date, region)
    var = available_variables(dataset)[name]
    ds = dataset_name(dataset)
    start_date = start_date_str(date)
    end_date = end_date_str(date)

    suffix = region_suffix(region)

    if start_date == end_date
        prefix = string(var, "_", ds, "_", start_date, suffix)
    else
        prefix = string(var, "_", ds, "_", start_date, "_", end_date, suffix)
    end
    prefix = colon2dash(prefix)
    prefix = underscore_spaces(prefix)
    return prefix
end

function DataWrangling.metadata_filename(dataset::ERA5Dataset, name, date, region)
    prefix = metadata_prefix(dataset, name, date, region)
    return string(prefix, ".nc")
end

#####
##### Single-level and pressure-level specifics
#####

include("ERA5_single_levels.jl")
include("ERA5_land.jl")
include("ERA5_field_time_series.jl")  # Yearly file reading (like JRA55)
include("ERA5_pressure_levels.jl")
include("ERA5_batched_downloads.jl")
include("ERA5_downloads.jl")

end # module ERA5
