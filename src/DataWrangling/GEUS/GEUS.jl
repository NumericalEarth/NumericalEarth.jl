module GEUS

# Datasets
export GEUSSolidIceDischarge

# Prescribed components
export GEUSPrescribedLand

using Dates: Dates, DateTime, Day, Month, Millisecond, firstdayofmonth, lastdayofmonth
using Downloads: Downloads
using NCDatasets: Dataset
using Oceananigans.Architectures: architecture
using Oceananigans.Fields: Center, set!
using Oceananigans.Grids: Bounded, Flat, RectilinearGrid
using Oceananigans.OutputReaders: Clamp, FieldTimeSeries
using Oceananigans.Units: days
using Oceananigans.Utils: TYPEDSIGNATURES
using Statistics: mean

using ..DataWrangling: DataWrangling, write_atomically

download_GEUS_cache::String = ""

function __init__()
    global download_GEUS_cache = DataWrangling.download_cache("GEUS")
    return nothing
end

struct GEUSSolidIceDischarge
    version :: Int
end

"""
$(TYPEDSIGNATURES)

Greenland solid ice discharge across the ~270 flux gates upstream of the marine-terminating glacier
fronts, from release `version` of the GEUS Dataverse record
[Mankoff et al. (2020)](@cite Mankoff2020solid) (doi:10.22008/promice/data/ice_discharge).
The record starts in 1986 and is updated every few weeks, each update a new `version`.
"""
GEUSSolidIceDischarge(; version = 132) = GEUSSolidIceDischarge(version)

Base.summary(dataset::GEUSSolidIceDischarge) = string("GEUSSolidIceDischarge(version=", dataset.version, ")")

const GEUS_DATAVERSE = "https://dataverse.geus.dk"
const GEUS_DISCHARGE_DOI = "doi:10.22008/promice/data/ice_discharge/d/v02"

# Before the record starts, each month takes its mean over these years.
const GEUS_CLIMATOLOGY_YEARS = 1987:1996

"""
$(TYPEDSIGNATURES)

Download `gate.nc` of `dataset`'s release into `dir`, unless it is already there, and return its path.
"""
function Downloads.download(dataset::GEUSSolidIceDischarge, dir = download_GEUS_cache)
    path = joinpath(dir, string("gate_V", dataset.version, ".nc"))
    isfile(path) && return path

    listing_url = string(GEUS_DATAVERSE, "/api/datasets/:persistentId/versions/", dataset.version, ".0?persistentId=", GEUS_DISCHARGE_DOI)
    listing     = String(take!(Downloads.download(listing_url, IOBuffer())))
    file_id     = match(r"\"id\":(\d+),[^{}]*\"filename\":\"gate\.nc\"", listing)[1]
    file_url    = string(GEUS_DATAVERSE, "/api/access/datafile/", file_id)

    return write_atomically(staging_path -> Downloads.download(file_url, staging_path), path)
end

"""
$(TYPEDSIGNATURES)

Return the longitude, latitude, first days of the months, and the monthly mean discharge
(Gt yr⁻¹, months × gates) in the `gate.nc` file at `path`. The irregularly sampled discharge
is interpolated linearly to daily values, which are averaged over every complete month.
"""
function monthly_gate_discharge(path)
    λ, φ, sample_dates, discharge = Dataset(path) do ds
        Float64.(ds["mean_lon"][:]), Float64.(ds["mean_lat"][:]), DateTime.(ds["time"][:]), Float64.(ds["discharge"][:, :])
    end

    months = firstdayofmonth(first(sample_dates)):Month(1):firstdayofmonth(last(sample_dates))
    months = filter(m -> m ≥ first(sample_dates) && lastdayofmonth(m) ≤ last(sample_dates), months)

    monthly_discharge = zeros(length(months), length(λ))
    for (m, month) in enumerate(months), day in month:Day(1):lastdayofmonth(month)
        n = min(searchsortedlast(sample_dates, day), length(sample_dates) - 1)
        w = (day - sample_dates[n]) / (sample_dates[n+1] - sample_dates[n])
        monthly_discharge[m, :] .+= ((1 - w) .* discharge[n, :] .+ w .* discharge[n+1, :]) ./ Dates.daysinmonth(month)
    end

    return λ, φ, months, monthly_discharge
end

end # module GEUS
