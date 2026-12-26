module RACMO

export RACMOAntarcticaMonthly

using Dates: DateTime, Month, year, month, daysinmonth
using Downloads: Downloads
using NCDatasets: Dataset
using KernelAbstractions: @kernel, @index

using Oceananigans.Architectures: child_architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.DistributedComputations: @root
using Oceananigans.Fields: interpolate, location
using Oceananigans.Grids: LatitudeLongitudeGrid, RectilinearGrid, Bounded, Flat, ξnode, ηnode, λnode, φnode, interior_indices
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Utils: launch!, KernelParameters

using NumericalEarth.DataWrangling: DataWrangling, Metadata, Metadatum, DownloadProgress,
                                    metadata_path, metadata_url, download_with_retries,
                                    dataset_variable_name

download_RACMO_cache::String = ""
function __init__()
    global download_RACMO_cache = DataWrangling.download_cache("RACMO")
    return nothing
end

RACMO_variable_names = Dict(
    :surface_mass_balance => "smb",
    :temperature          => "t2m",
    :skin_temperature     => "tskin",
)

RACMO_filenames = Dict(
    :surface_mass_balance => "smb_monthlyS_ANT27_ERA5-3H_RACMO2.3p2_197901_202212.nc",
    :temperature          => "t2m_monthlyA_ANT27_ERA5-3H_RACMO2.3p2_197901_202212.nc",
    :skin_temperature     => "tskin_monthlyA_ANT27_ERA5-3H_RACMO2.3p2_197901_202212.nc",
)

"""
    RACMOAntarcticaMonthly

Monthly RACMO2.3p2 regional climate model output over Antarctica, forced by ERA5, on the
27 km rotated-pole ANT27 grid from January 1979 to December 2022. Supported variables are

- `:surface_mass_balance`: surface mass balance (kg m⁻² s⁻¹), the monthly total divided by the month length;
- `:temperature`: 2 m air temperature (K);
- `:skin_temperature`: surface skin temperature (K).

Fields are regridded from the rotated-pole grid onto a `LatitudeLongitudeGrid`, or onto a
`RectilinearGrid` whose `x` and `y` are Antarctic polar stereographic coordinates (EPSG:3031) in meters.
Points outside the rotated-pole domain take the value at its nearest edge.

Data: van Wessem, van de Berg and van den Broeke, https://doi.org/10.5281/zenodo.7760491 (CC-BY-4.0).

```jldoctest
julia> using NumericalEarth, Dates

julia> metadata = Metadata(:surface_mass_balance; dataset = RACMOAntarcticaMonthly(),
                           start_date = DateTime(1995, 1, 1), end_date = DateTime(2014, 12, 1));

julia> length(metadata)
240
```
"""
struct RACMOAntarcticaMonthly end

const RACMOMetadata  = Metadata{<:RACMOAntarcticaMonthly}
const RACMOMetadatum = Metadatum{<:RACMOAntarcticaMonthly}

# Cell centers are at rlon = -32.75:0.25:32.5 and rlat = -30:0.25:29.75.
Base.size(::RACMOAntarcticaMonthly, variable)      = (262, 240, 1)
DataWrangling.all_dates(::RACMOAntarcticaMonthly, variable) = DateTime(1979, 1, 1):Month(1):DateTime(2022, 12, 1)
DataWrangling.averaging_window(metadatum::RACMOMetadatum)  = DataWrangling.calendar_month_window(metadatum)
DataWrangling.default_download_directory(::RACMOAntarcticaMonthly) = download_RACMO_cache
DataWrangling.available_variables(::RACMOAntarcticaMonthly) = RACMO_variable_names
DataWrangling.longitude_interfaces(::RACMOAntarcticaMonthly) = (-32.875, 32.625)
DataWrangling.latitude_interfaces(::RACMOAntarcticaMonthly)  = (-30.125, 29.875)
DataWrangling.longitude_name(::RACMOMetadata) = "rlon"
DataWrangling.latitude_name(::RACMOMetadata)  = "rlat"
DataWrangling.is_three_dimensional(::RACMOMetadata) = false
DataWrangling.default_inpainting(::RACMOMetadata)   = nothing
DataWrangling.dataset_variable_name(metadata::RACMOMetadata) = RACMO_variable_names[metadata.name]

DataWrangling.metadata_filename(::RACMOAntarcticaMonthly, name, date, region) = RACMO_filenames[name]
DataWrangling.metadata_url(metadata::RACMOMetadatum) =
    "https://zenodo.org/records/7760491/files/" * metadata.filename * "?download=1"

struct MonthlyTotal{FT}
    seconds :: FT
end

@inline DataWrangling.convert_units(m::FT, units::MonthlyTotal) where FT = m / convert(FT, units.seconds)

DataWrangling.conversion_units(metadatum::RACMOMetadatum) =
    metadatum.name == :surface_mass_balance ? MonthlyTotal(86400 * daysinmonth(metadatum.dates)) : nothing

# The rotated longitude axis spans 65° only, so it is not periodic.
function DataWrangling.construct_native_grid(metadata::RACMOMetadata, ::Nothing, arch; halo)
    Nx, Ny, _ = size(metadata)
    return LatitudeLongitudeGrid(arch, eltype(metadata); size = (Nx, Ny), halo = halo[1:2],
                                 longitude = DataWrangling.longitude_interfaces(metadata.dataset),
                                 latitude = DataWrangling.latitude_interfaces(metadata.dataset),
                                 topology = (Bounded, Bounded, Flat))
end

function DataWrangling.retrieve_data(metadata::RACMOMetadatum)
    n = 12 * (year(metadata.dates) - 1979) + month(metadata.dates)
    return Dataset(metadata_path(metadata)) do dataset
        dataset[dataset_variable_name(metadata)][:, :, 1, n]
    end
end

function Downloads.download(metadata::RACMOMetadata)
    @root for metadatum in metadata
        filepath = metadata_path(metadatum)
        if !isfile(filepath)
            @info "Downloading RACMO2.3p2 $(metadatum.name) to $(metadatum.dir)..."
            download_with_retries(metadata_url(metadatum), filepath; progress = DownloadProgress())
        end
    end
    return metadata_path(metadata)
end

#####
##### Regridding from the rotated-pole grid
#####

# Inverse Antarctic polar stereographic projection (EPSG:3031: WGS84, true scale at 71°S).
@inline function polar_stereographic_longitude_latitude(x, y)
    FT = typeof(x)
    a  = convert(FT, 6378137)
    ε  = convert(FT, 0.0818191908426)
    φᶜ = deg2rad(convert(FT, 71))

    sinφᶜ = sin(φᶜ)
    tᶜ = tan(convert(FT, π) / 4 - φᶜ / 2) / ((1 - ε * sinφᶜ) / (1 + ε * sinφᶜ))^(ε / 2)
    mᶜ = cos(φᶜ) / sqrt(1 - ε^2 * sinφᶜ^2)

    t = sqrt(x^2 + y^2) * tᶜ / (a * mᶜ)
    χ = convert(FT, π) / 2 - 2 * atan(t)

    ε² = ε^2
    ε⁴ = ε²^2
    ε⁶ = ε⁴ * ε²
    ε⁸ = ε⁴^2
    φ = χ + (ε² / 2 + 5ε⁴ / 24 + ε⁶ / 12 + 13ε⁸ / 360) * sin(2χ) +
            (7ε⁴ / 48 + 29ε⁶ / 240 + 811ε⁸ / 11520) * sin(4χ) +
            (7ε⁶ / 120 + 81ε⁸ / 1120) * sin(6χ) +
            4279ε⁸ / 161280 * sin(8χ)

    return rad2deg(atan(x, y)), -rad2deg(φ)
end

@inline longitude_latitude(λ, φ, ::LatitudeLongitudeGrid) = (λ, φ)
@inline longitude_latitude(x, y, ::RectilinearGrid) = polar_stereographic_longitude_latitude(x, y)
@inline longitude_latitude(ξ, η, grid::ImmersedBoundaryGrid) = longitude_latitude(ξ, η, grid.underlying_grid)

# The ANT27 rotated pole: grid_north_pole_latitude = -180°, grid_north_pole_longitude = -170°.
@inline function rotated_longitude_latitude(λ, φ)
    λ′ = deg2rad(λ - 10)
    φ′ = deg2rad(φ)
    λʳ = rad2deg(atan(cos(φ′) * sin(λ′), -sin(φ′)))
    φʳ = rad2deg(asin(cos(φ′) * cos(λ′)))
    return λʳ, φʳ
end

@kernel function _interpolate_rotated_pole!(to_field, to_grid, to_location, from_field, from_grid, from_location)
    i, j, k = @index(Global, NTuple)
    ℓx, ℓy, ℓz = to_location
    ξ = ξnode(i, j, k, to_grid, ℓx, ℓy, ℓz)
    η = ηnode(i, j, k, to_grid, ℓx, ℓy, ℓz)
    λ, φ = longitude_latitude(ξ, η, to_grid)
    λʳ, φʳ = rotated_longitude_latitude(λ, φ)

    # Points outside the rotated domain take the value at its nearest edge.
    Nx, Ny = from_grid.Nx, from_grid.Ny
    λʳ = clamp(λʳ, λnode(1, 1, 1, from_grid, from_location...), λnode(Nx, 1, 1, from_grid, from_location...))
    φʳ = clamp(φʳ, φnode(1, 1, 1, from_grid, from_location...), φnode(1, Ny, 1, from_grid, from_location...))

    @inbounds to_field[i, j, k] = interpolate((λʳ, φʳ, zero(λʳ)), from_field, from_location, from_grid)
end

function DataWrangling.interpolate_physical!(to_field, from_field, ::RACMOMetadatum)
    to_grid       = to_field.grid
    from_grid     = from_field.grid
    arch          = child_architecture(to_grid)
    from_location = Tuple(L() for L in location(from_field))
    to_location   = Tuple(L() for L in location(to_field))
    params        = KernelParameters(interior_indices(to_field))

    launch!(arch, to_grid, params, _interpolate_rotated_pole!,
            to_field, to_grid, to_location, from_field, from_grid, from_location)

    fill_halo_regions!(to_field)
    return to_field
end

end # module
