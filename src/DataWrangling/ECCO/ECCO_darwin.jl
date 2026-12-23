using MeshArrays: MeshArrays, GridSpec, GridLoad, GridLoadVar, interpolation_setup, land_mask

struct ECCO2DarwinMonthly     <:ECCODataset end
struct ECCO4DarwinMonthly     <:ECCODataset end
struct ECCO2DarwinClimatology <: ECCODataset end  # 12-month repeating aeolian iron climatology
struct ECCO4DarwinClimatology <: ECCODataset end  # 12-month repeating aeolian iron climatology

const ECCODarwin            = Union{ECCO2DarwinMonthly, ECCO4DarwinMonthly, ECCO2DarwinClimatology, ECCO4DarwinClimatology}
const ECCODarwinMonthly     = Union{ECCO2DarwinMonthly, ECCO4DarwinMonthly}
const ECCODarwinClimatology = Union{ECCO2DarwinClimatology, ECCO4DarwinClimatology}
const ECCO4Darwin           = Union{ECCO4DarwinMonthly, ECCO4DarwinClimatology}
const ECCO2Darwin           = Union{ECCO2DarwinMonthly, ECCO2DarwinClimatology}
const ECCODarwinMetadata    = Metadata{<:ECCODarwin}
const ECCODarwinMetadatum   = Metadatum{<:ECCODarwin}

# URLs for the ECCO datasets specific to each version
const ECCO4Darwin_url = "https://ecco.jpl.nasa.gov/drive/files/ECCO2/LLC90/ECCO-Darwin/"
const ECCO2Darwin_url = "https://ecco.jpl.nasa.gov/drive/files/ECCO2/LLC270/ECCO-Darwin_extension/"

Base.size(data::Metadata{<:ECCO4DarwinMonthly}) = (720,  360, 50, length(data.dates))
Base.size(::Metadatum{<:ECCO4DarwinMonthly})    = (720,  360, 50, 1)
Base.size(data::Metadata{<:ECCO2DarwinMonthly}) = (1440, 720, 50, length(data.dates))
Base.size(::Metadatum{<:ECCO2DarwinMonthly})    = (1440, 720, 50, 1)

# ---- 12-month aeolian iron climatology (1 layer) ----
Base.size(data::Metadata{<:ECCO4DarwinClimatology}) = (720,  360, 1, length(data.dates))
Base.size(::Metadatum{<:ECCO4DarwinClimatology})    = (720,  360, 1, 1)
Base.size(data::Metadata{<:ECCO2DarwinClimatology}) = (1440, 720, 1, length(data.dates))
Base.size(::Metadatum{<:ECCO2DarwinClimatology})    = (1440, 720, 1, 1)

metadata_time_step(::ECCO4DarwinMonthly)     = 3600
metadata_epoch(::ECCO4DarwinMonthly)         = DateTime(1992, 1, 1, 12, 0, 0)
metadata_time_step(::ECCO2DarwinMonthly)     = 1200
metadata_epoch(::ECCO2DarwinMonthly)         = DateTime(1992, 1, 1, 0, 0, 0)

# The climatology is a single repeating year, so its epoch is only a placeholder for the 12 monthly dates
metadata_epoch(::ECCODarwinClimatology)      = DateTime(1992, 1, 1, 0, 0, 0)

# The whole range of dates in the different dataset datasets
DataWrangling.all_dates(dataset::ECCO4DarwinMonthly, name) = metadata_epoch(dataset) : Month(1) : DateTime(2023, 3, 1)
DataWrangling.all_dates(dataset::ECCO2DarwinMonthly, name) = metadata_epoch(dataset) : Month(1) : DateTime(2025, 5, 1)
DataWrangling.all_dates(data::ECCODarwinClimatology, variable) = metadata_epoch(data) : Month(1) : metadata_epoch(data) + Month(11)

# ECCO4Darwin is stamped at noon on the first of the month, so the window is the calendar month
# containing the stamp rather than a month starting at it.
DataWrangling.averaging_window(metadatum::ECCODarwinMetadatum) = DataWrangling.calendar_month_window(metadatum)

# File name generation specific to each Dataset dataset
"""
    metadata_filename(dataset, name, date, region)

Generate the filename for a given ECCO Darwin dataset and date.

The filename is constructed using the dataset variable name, and the iteration number is calculated
from the date and epoch.
"""
function DataWrangling.metadata_filename(dataset::ECCODarwinMonthly, name, date, region)
    shortname = ECCO_darwin_dataset_variable_names[name]

    reference_date = metadata_epoch(dataset)
    timestep_size  = metadata_time_step(dataset)

    # Explicitly convert to Int to avoid return of a float
    iternum = Int(Dates.value((date - reference_date) / (timestep_size * 1e3)))
    iterstr = string(iternum, pad=10)

    return shortname * "." * iterstr * ".data"
end

# Climatology has a single fixed binary file per grid resolution
DataWrangling.metadata_filename(::ECCO4DarwinClimatology, name, date, region) = "llc90_Mahowald_2009_soluble_iron_dust.bin"
DataWrangling.metadata_filename(::ECCO2DarwinClimatology, name, date, region) = "llc270_Mahowald_2009_soluble_iron_dust.bin"

# Convenience functions
DataWrangling.dataset_variable_name(data::ECCODarwinMetadata) = ECCO_darwin_dataset_variable_names[data.name]
DataWrangling.longitude_name(           ::ECCODarwinMetadata) = "longitude"
DataWrangling.latitude_name(            ::ECCODarwinMetadata) = "latitude"
DataWrangling.default_mask_value(       ::ECCODarwinMetadata) = NaN
# The missing value for ECCODarwinMetadata is set to 0, NOT -999 like the metadata claims.
DataWrangling.missing_value(            ::ECCODarwinMetadata) = 0
# Darwin tracers are inpainted all the way, as temperature and salinity are: the generic ECCO default of
# 5 passes leaves the interior of the continents (and any ocean cell more than a few cells from data) as NaN,
# which `inpaint_mask!` then fills with zeros.
DataWrangling.default_inpainting(       ::ECCODarwinMetadata) = NearestNeighborInpainting(Inf)
DataWrangling.is_three_dimensional(::Metadata{<:ECCODarwinMonthly}) = true
DataWrangling.is_three_dimensional(::Metadata{<:ECCODarwinClimatology}) = false
DataWrangling.dataset_location(::ECCODarwinClimatology, name) = (Center, Center, Nothing)


ECCO_darwin_dataset_variable_names = Dict(
    :temperature                    => "THETA",
    :salinity                       => "SALTanom",
    :dissolved_inorganic_carbon     => "DIC",
    :alkalinity                     => "ALK",
    :phosphate                      => "PO4",
    :nitrate                        => "NO3",
    :dissolved_organic_phosphorus   => "DOP",
    :particulate_organic_phosphorus => "POP",
    :particulate_inorganic_carbon   => "PIC",
    :dissolved_iron                 => "FeT",
    :dissolved_silicate             => "SiO2",
    :dissolved_oxygen               => "O2",
    :aeolian_iron_deposition        => "AeolianIron",
)

"""
    conversion_units(metadatum::Metadatum{<:ECCODarwin})

Set up conversion from the ECCODarwin output data to standard units
  -  salinity = SALTanom + 35
  -  biogeochemical tracer concentrations are in umol => umol/L in the output files from Darwin
"""
function DataWrangling.conversion_units(metadatum::ECCODarwinMetadatum)
    if dataset_variable_name(metadatum) == "SALTanom"
        return GramPerKilogramMinus35()
    elseif dataset_variable_name(metadatum) == "AeolianIron"
        return NanomolePerSquareMeterPerSecond() # This is the unit of the aeolian iron deposition fields in the binary files, and we convert to mol/m2/s in the output FieldTimeSeries
    elseif dataset_variable_name(metadatum) != "THETA"
        return MicromolePerLiter() # or mmol/m3, but we choose the more conventional oceanographic units for biogeochemical tracers converted with a factor of 1000 to mol/m3
    else
        return nothing
    end
end

function DataWrangling.default_download_directory(::ECCO4DarwinMonthly)
    path = joinpath(download_ECCO_cache, "v4_darwin", "monthly")
    return mkpath(path)
end

function DataWrangling.default_download_directory(::ECCO2DarwinMonthly)
    path = joinpath(download_ECCO_cache, "v2_darwin", "monthly")
    return mkpath(path)
end

function DataWrangling.default_download_directory(::ECCO4DarwinClimatology)
    path = joinpath(download_ECCO_cache, "v4_darwin", "climatology")
    return mkpath(path)
end

function DataWrangling.default_download_directory(::ECCO2DarwinClimatology)
    path = joinpath(download_ECCO_cache, "v2_darwin", "climatology")
    return mkpath(path)
end

DataWrangling.metadata_url(m::Metadata{<:ECCO4DarwinMonthly}) = ECCO4Darwin_url * "monthly/" * dataset_variable_name(m) * "/" * m.filename
DataWrangling.metadata_url(m::Metadata{<:ECCO2DarwinMonthly}) = ECCO2Darwin_url * "monthly/" * dataset_variable_name(m) * "/" * m.filename
DataWrangling.metadata_url(m::Metadata{<:ECCO4DarwinClimatology}) =
    split(ECCO4Darwin_url, "ECCO-Darwin")[1] * "Release5/V4r5/" * m.filename
DataWrangling.metadata_url(m::Metadata{<:ECCO2DarwinClimatology}) =
    "https://data.nas.nasa.gov/ecco/llc_270/ecco_darwin_v5/input/darwin_forcing/" * m.filename

# Functions for reading the ECCO binary files using MeshArrays
DataWrangling.binary_data_grid(::ECCO4Darwin) = GridSpec(ID=:LLC90)
DataWrangling.binary_data_size(::ECCO4Darwin) = (90, 1170, 50)
DataWrangling.binary_data_grid(::ECCO2Darwin) = GridSpec(ID=:LLC270)
DataWrangling.binary_data_size(::ECCO2Darwin) = (270, 3510, 50)

# The MeshArrays interpolation weights for both LLC90 (0.5ᵒ) and LLC270 (0.25ᵒ) put the first longitude
# at -180ᵒ (-179.875ᵒ ... 179.875ᵒ for LLC270), whereas `ECCODataset` defaults to (0, 360).
DataWrangling.longitude_interfaces(::ECCODarwin) = (-180, 180)

# The binary files store exact zeros in some cells that `hFacC` considers wet, and small negative
# values (numerical noise) for several tracers. Neither is data: left in place, `MeshArrays.Interpolate`
# averages them into neighboring ocean cells, giving spuriously low (or negative) values. Setting them
# to NaN on the native grid makes the interpolation skip them. Works face by face because broadcasting
# scalars over a `MeshArray` is not supported.
function mask_nonpositive!(layer)
    for f in 1:length(layer.fSize)
        face = layer[f]
        face[face .<= 0] .= NaN
    end
    return layer
end

"""
    retrieve_data(metadata::Metadatum{<:ECCODarwinMonthly})

Read an ECCO Darwin data file and regrid using MeshArrays onto a regular lat-lon grid.
"""
function DataWrangling.retrieve_data(metadata::Metadatum{<:ECCODarwinMonthly})
    native_size = binary_data_size(metadata.dataset)
    native_grid = binary_data_grid(metadata.dataset)
    native_data = zeros(Float32, prod(native_size)) # Native LLC grid at precision of the input binary file

    read!(metadata_path(metadata), native_data)
    native_data = bswap.(native_data)

    meshed_data   = read(reshape(native_data, native_size...), native_grid)
    Nx, Ny, Nz, _ = size(metadata)
    data          = zeros(Float32, Nx, Ny, Nz) # Native LLC grid at precision of the input binary file
    mask          = zeros(Float32, Nx, Ny, Nz)

    # Download the native grid data from MeshArrays repo (only if not in already in datadeps)
    native_grid_coords = GridLoad(native_grid; option="full")

    # We can download interpolation weights for LLC90 and LLC270 grids to 1 or 
    #  0.5 degree lat-lon grids from the MeshArrays Artifacts list (since MeshArrays v0.5.7)
    coeffs = interpolation_setup(native_grid)

    # Read continental mask on the native model grid (1 on ocean, NaN on land)
    native_grid_fac_center = GridLoadVar("hFacC", native_grid)

    # Mask land as NaN on the native grid *before* interpolating: MeshArrays.Interpolate
    # excludes NaN neighbors from its weighted average, so this prevents land values
    # from contaminating coastal ocean cells during interpolation.
    for k in 1:Nz
        masked_layer = meshed_data[:, k] .* land_mask(native_grid_fac_center[:, k])

        # Zero is a valid temperature and salinity anomaly, so those are left alone.
        if metadata.name ∉ (:temperature, :salinity)
            mask_nonpositive!(masked_layer)
        end

        i, j, c = MeshArrays.Interpolate(masked_layer, coeffs)
        data[:, :, k] = c
    end

    # Reverse the z-axis
    data = reverse(data, dims=3)

    if metadata.name ∉ (:temperature, :salinity)
       # Negative values are unphysical for concentration data; treat them as missing so
       # they get inpainted
       data[data .<= 0] .= NaN
    end

    # Cells with no valid ocean neighbor stay NaN; mark them so compute_mask detects them
    data[isnan.(data)] .= default_mask_value(metadata.dataset)

    return data
end

# The climatology binary file contains all 12 months stacked as (n1, n2, 12).
# MeshArrays requires n3 > 1 to build a proper (N_faces, 12) MeshArray, so we
# read the full file and select the correct month via Dates.month().
function DataWrangling.retrieve_data(metadata::Metadatum{<:ECCODarwinClimatology})
    n1, n2           = binary_data_size(metadata.dataset)[1:2]
    native_size_full = (n1, n2, 12)          # full 12-month file layout
    native_grid      = binary_data_grid(metadata.dataset)
    native_data      = zeros(Float32, prod(native_size_full))

    read!(metadata_path(metadata), native_data)
    native_data = bswap.(native_data)

    meshed_data = read(reshape(native_data, native_size_full...), native_grid)

    Nx, Ny, _, _ = size(metadata)            # regridded output size (e.g. 720×360×1×1)
    data         = zeros(Float32, Nx, Ny, 1)
    mask         = zeros(Float32, Nx, Ny, 1)

    # Download the native grid data from MeshArrays repo (only if not in already in datadeps)
    native_grid_coords = GridLoad(native_grid; option="full")

    # We can download interpolation weights for LLC90 and LLC270 grids to 1 or 
    #  0.5 degree lat-lon grids from the MeshArrays Artifacts list (since MeshArrays v0.5.7)
    coeffs = interpolation_setup(native_grid)

    # Read continental mask on the native model grid (1 on ocean, NaN on land)
    native_grid_fac_center = GridLoadVar("hFacC", native_grid)

    # The file stores months 1–12 as z-levels; select the one matching this metadatum
    month_idx = Dates.month(metadata.dates)

    # Mask land as NaN before interpolating so it can't contaminate coastal ocean cells
    masked_layer = meshed_data[:, month_idx] .* land_mask(native_grid_fac_center[:, 1])
    mask_nonpositive!(masked_layer)

    i, j, c = MeshArrays.Interpolate(masked_layer, coeffs)
    data[:, :, 1] = c

    # Negative values are unphysical for this data; treat them as missing so
    # they get inpainted
    data[data .<= 0] .= NaN

    # Cells with no valid ocean neighbor stay NaN; mark them so compute_mask detects them
    data[isnan.(data)] .= default_mask_value(metadata.dataset)

    return data
end
