module Aq1

export Aq1Antarctica

using Downloads: Downloads
using Oceananigans.Utils: TYPEDSIGNATURES
using Oceananigans.DistributedComputations: @root

using ..DataWrangling: DataWrangling, AbstractStaticDataset, Metadatum, Dataset, metadata_path,
                       dataset_variable_name, bounding_box_suffix, projected_window,
                       projected_window_centers, validate_projected_region, write_projected_window,
                       download_with_retries, x_interfaces, y_interfaces

download_Aq1_cache::String = ""
function __init__()
    global download_Aq1_cache = DataWrangling.download_cache("Aq1")
    return nothing
end

"""
    Aq1Antarctica <: AbstractStaticDataset

The Aq1 geothermal heat flow model of Antarctica on its native 20 km grid of the Antarctic polar
stereographic projection (EPSG:3031). Delivers, in W m⁻², the heat flow into the base of the ice
(`:geothermal_heat_flux`) and its uncertainty (`:geothermal_heat_flux_error`). Cells off the continent
are `NaN`.

Construct the [`Metadatum`](@ref) with a [`ProjectedBoundingBox`](@ref) in EPSG:3031 metres; the
native grid is a `RectilinearGrid` on those coordinates. The 4 MB file needs no login; it is downloaded
once and each region is cached as its own NetCDF file.

Reference: Stål et al. (2021), https://doi.org/10.1029/2020GC009428
Data source: https://doi.org/10.1594/PANGAEA.924857

```jldoctest
using NumericalEarth

metadatum = Metadatum(:geothermal_heat_flux;
                      dataset = Aq1Antarctica(),
                      region = ProjectedBoundingBox(x = (-1.7e6, -1.5e6), y = (-4e5, -2e5)))

metadatum.filename

# output
"Aq1_Antarctica_geothermal_heat_flux_x_-1.7e6_-1.5e6_y_-400000.0_-200000.0.nc"
```
"""
struct Aq1Antarctica <: AbstractStaticDataset end

const Aq1AntarcticaMetadatum = Metadatum{<:Aq1Antarctica}

Aq1_dataset_variable_names = Dict(
    :geothermal_heat_flux       => "Q",
    :geothermal_heat_flux_error => "U")

const Aq1Antarctica_url = "https://download.pangaea.de/dataset/924857/files/aq1_01_20.nc"

#####
##### Dataset traits: 280 cell centers from -2800 km to 2800 km in both directions
#####

DataWrangling.available_variables(::Aq1Antarctica) = Aq1_dataset_variable_names
DataWrangling.default_download_directory(::Aq1Antarctica) = download_Aq1_cache

const Aq1_spacing = 5.6e6 / 279

Base.size(::Aq1Antarctica, variable) = (280, 280, 1)
DataWrangling.x_interfaces(::Aq1Antarctica) = (-2.8e6 - Aq1_spacing / 2, 2.8e6 + Aq1_spacing / 2)
DataWrangling.y_interfaces(::Aq1Antarctica) = (-2.8e6 - Aq1_spacing / 2, 2.8e6 + Aq1_spacing / 2)

#####
##### Metadatum traits
#####

DataWrangling.is_three_dimensional(::Aq1AntarcticaMetadatum) = false
DataWrangling.dataset_variable_name(data::Aq1AntarcticaMetadatum) = Aq1_dataset_variable_names[data.name]
DataWrangling.longitude_name(::Aq1AntarcticaMetadatum) = "x"
DataWrangling.latitude_name(::Aq1AntarcticaMetadatum)  = "y"
DataWrangling.default_inpainting(::Aq1AntarcticaMetadatum) = nothing

DataWrangling.metadata_filename(::Aq1Antarctica, name, date, region) =
    string("Aq1_Antarctica_", name, "_", bounding_box_suffix(region), ".nc")

DataWrangling.validate_dataset_coverage(grid, metadatum::Aq1AntarcticaMetadatum) =
    validate_projected_region(metadatum.region, metadatum.dataset)

#####
##### Download the file once, then cut each region into its own NetCDF
#####

function Downloads.download(metadatum::Aq1AntarcticaMetadatum)
    DataWrangling.validate_dataset_coverage(nothing, metadatum)

    path = metadata_path(metadatum)
    @root if !isfile(path)
        source = joinpath(metadatum.dir, basename(Aq1Antarctica_url))
        isfile(source) || download_with_retries(Aq1Antarctica_url, source)
        @info "Cutting Aq1 $(metadatum.name) over $(summary(metadatum.region))..."
        window_to_netcdf(source, path, metadatum.name, metadatum.dataset, metadatum.region)
    end
    return path
end

function DataWrangling.retrieve_data(metadatum::Aq1AntarcticaMetadatum)
    data = Dataset(metadata_path(metadatum)) do ds
        Array(ds[dataset_variable_name(metadatum)][:, :])
    end
    return data
end

"""
$(TYPEDSIGNATURES)

Check that the ascending cell centers `x` and `y` of a source file lie on the lattice of `dataset`.
"""
function validate_source_lattice(x, y, dataset)
    Nx, Ny, _ = size(dataset, nothing)
    x₁, x₂ = x_interfaces(dataset)
    y₁, y₂ = y_interfaces(dataset)
    Δx = (x₂ - x₁) / Nx
    Δy = (y₂ - y₁) / Ny
    expected = (x₁ + Δx / 2, Δx, length(x), y₁ + Δy / 2, Δy, length(y))
    source = (x[1], x[2] - x[1], length(x), y[1], y[2] - y[1], length(y))
    all(isapprox.(source, expected; atol = 1)) ||
        error("The source lattice (x₁, Δx, Nx, y₁, Δy, Ny) = $source differs from the Aq1Antarctica lattice $expected.")
    return nothing
end

# Rows are stored south to north, as the window centers are.
function window_to_netcdf(source, path, name, dataset, region)
    window = projected_window(dataset, region)
    _, Ny, _ = size(dataset, nothing)
    columns = window.column_offset .+ (1:window.Nx)
    rows = Ny - window.row_offset - window.Ny .+ (1:window.Ny)
    variable_name = Aq1_dataset_variable_names[name]

    data = Dataset(source) do ds
        validate_source_lattice(ds["X"][:], ds["Y"][:], dataset)
        raw = ds[variable_name][columns, rows]
        return Float32[coalesce(value, NaN32) for value in raw]
    end

    x, y = projected_window_centers(dataset, window)
    write_projected_window(path, variable_name, x, y, data; units = "W m-2")
    return nothing
end

end # module Aq1
