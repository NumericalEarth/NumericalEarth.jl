# Metadata

[`Metadata`](@ref) is an abstraction that _represents_ data, but does not embody it.
Unlike [`Oceananigans.Field`](https://clima.github.io/OceananigansDocumentation/stable/appendix/library#Fields),
which points to an array occupying space in memory, `Metadata` only contains information about
where files are stored, their origin, the grid they live on, and the date(s) they correspond to (if any).

```@docs
Metadata
```

When `Metadata` represents just one date, we call it [`Metadatum`](@ref).
For example, consider global temperature from January 1st, 2010 from the
[EN4 dataset](https://www.metoffice.gov.uk/hadobs/en4/),

```@example metadata
using NumericalEarth, Dates

metadatum = Metadatum(:temperature;
                      dataset = EN4Monthly(),
                      date = Date(2010, 1, 1))
```

To materialize the data described by a `metadatum`, we wrap it in an Oceananigans' `Field`,

```@example metadata
using Oceananigans

T_native = Field(metadatum)
```

We can also interpolate the data on a user-defined grid by using the function `set!`,

```@example metadata
grid = LatitudeLongitudeGrid(size = (360, 90, 1),
                             latitude = (-90, 90),
                             longitude = (0, 360),
                             z = (0, 1))
T = CenterField(grid)
set!(T, metadatum)
```

and then we can plot it:

```@example metadata
using CairoMakie
heatmap(T)
```

This looks a bit odd, but less so if we download bathymetry (for which we also use `Metadata`
under the hood) to create a temperature field with a land mask,

```@example metadata
bottom_height = regrid_bathymetry(grid)
grid = ImmersedBoundaryGrid(grid, GridFittedBottom(bottom_height))
T = CenterField(grid)
set!(T, metadatum)
heatmap(T)
```

The key ingredients stored in a [`Metadata`](@ref) or [`Metadatum`](@ref) object are:

- the variable name (for example `:temperature` or `:u_velocity`);
- the dataset (such as `EN4Monthly`, `ECCO2Daily`, or `GLORYSMonthly`);
- the temporal coverage: either a single timestamp (`Metadatum`) or a range/vector of dates (`Metadata`);
- an optional `region` describing the spatial extent — either a
  [`BoundingBox`](@ref NumericalEarth.DataWrangling.BoundingBox) for a rectangular sub-domain,
  a [`ConformalConicBox`](@ref) for a rectangle in conformal conic coordinates,
  a [`Column`](@ref NumericalEarth.DataWrangling.Column) for a single horizontal location, or
  `nothing` for the full global domain;
- the on-disk `dir`ectory where the dataset files are cached.

This bookkeeping lets downstream utilities (for example `set!` or `FieldTimeSeries`) request exactly the
slices of data they need, and it keeps track of where those slices live so we do not redownload
them unnecessarily.

## Conformal conic boxes

A `ConformalConicBox` specifies horizontal geometry independently of grid resolution.
Its origin is the geographic center, its orientation is counterclockwise from local east
in degrees, and its extent is the full projected width in each direction in meters.

```@example conic_box
using NumericalEarth, Oceananigans, Dates

region = ConformalConicBox(origin = (-105, 40),
                           orientation = 15,
                           extent = (4_000_000, 3_000_000),
                           standard_parallels = nothing)

grid = ConformalConicGrid(region; size=(40, 30, 10), z=(0, 10_000))
```

Explicit `standard_parallels = (30, 60)` places unit projection scale at those latitudes.
The default `nothing` chooses parallels one-sixth and five-sixths through the latitude
span estimated with a tangent cone at the origin. This is a construction convention,
not an optimization of distortion. Automatic selection requires a non-equatorial origin.
The region must fit within one longitude branch and exclude the cone apex; its orientation
is subject to that constraint. Projected lengths differ from physical lengths by the local
projection scale.

For geographic datasets, `Metadata` and `Metadatum` store the box's enclosing longitude–latitude
region. Provider-specific padding is applied by the existing download adapters. The model
grid continues to use the conic box:

```@example conic_box
metadatum = Metadatum(:temperature;
                      dataset = ERA5HourlySingleLevel(),
                      date = DateTime(2005, 2, 16),
                      region)

metadatum.region
```

This conversion uses the continuous edges, including latitude extrema between corners.
It returns continuous longitude bounds even across the antimeridian; support for downloading
across that seam depends on the dataset adapter. Supplying a conic box does not ask the provider
to reproject its data onto the model grid. Datasets requiring native projected selection can
specialize `NumericalEarth.DataWrangling.dataset_region(dataset, box)`.

```@docs
ConformalConicBox
NumericalEarth.DataWrangling.ConformalConicGrid(::ConformalConicBox)
```

## Where data is cached

If `dir` is not provided, each dataset defaults to a [Scratch.jl](https://github.com/JuliaPackaging/Scratch.jl)
space managed by Julia under the active depot (typically `~/.julia/scratchspaces/...`). To cache data
somewhere else — for example on a large scratch filesystem on an HPC cluster, or in a shared location
reused across Julia depots — set the `NUMERICALEARTH_DATA_DIRECTORY` environment variable *before* loading
NumericalEarth. Each dataset is then cached under its own subdirectory of that path:

```sh
NUMERICALEARTH_DATA_DIRECTORY=/scratch/$USER/numerical_earth_data julia
```

A per-`Metadata` `dir` keyword still overrides this for any individual dataset.

## Bundling variables with `MetadataSet`

Workflows often need _many_ variables from the same dataset — for example, temperature and salinity
to initialize an ocean model, or wind, humidity, pressure, and precipitation to drive an atmosphere.
Writing one `Metadata` (or `Metadatum`) per variable repeats the same `dataset`, `dates`, `region`, and
`dir` over and over. A [`MetadataSet`](@ref) bundles those variables into one object whose elements
are still individual `Metadata`/`Metadatum`:

```@example metadata
mset = MetadataSet(:temperature, :salinity;
                   dataset = EN4Monthly(),
                   date    = Date(2010, 1, 1))
```

The variable axis is exposed via property and indexed access; struct fields stay reachable too.
With a scalar `date`, each element is a `Metadatum`:

```@example metadata
mset.temperature              # → a `Metadatum`
```

```@example metadata
mset[:salinity] === mset[2]   # property and indexed access are symmetric
```

```@example metadata
keys(mset), mset.dataset      # the variable axis, plus shared kwargs
```

Pass a `dates` range (or vector) instead of a scalar `date` to bundle a time axis;
each element is then a `Metadata` covering that range:

```@example metadata
mset_ts = MetadataSet(:temperature, :salinity;
                      dataset = EN4Monthly(),
                      dates   = DateTime(2010, 1, 1):Month(1):DateTime(2010, 3, 1))
mset_ts.temperature           # → a `Metadata` (multi-date)
```

### `set!(model, mset)` — auto-routing

`set!(model, mset)` translates each variable's verbose dataset name (`:temperature`, `:salinity`, ...)
to the short model field-name the model expects (`:T`, `:S`, `:u`, `:ℵ`, ...) and forwards the result
as keyword arguments to the model's underlying `set!`. The translation table lives in
`NumericalEarth.DataWrangling.variable_glossary`, populated from the conventions in
[Notation](@ref Notation) — so a coupled set can drive ocean and sea-ice components from one call:

```julia
mset = MetadataSet(:temperature, :salinity,
                   :sea_ice_thickness, :sea_ice_concentration;
                   dataset = ECCO4Monthly(), date = start_date)

set!(ocean.model,   mset)   # picks up :temperature, :salinity → T, S
set!(sea_ice.model, mset)   # picks up :sea_ice_thickness, :sea_ice_concentration → h, ℵ
```

Variables absent from `variable_glossary` are silently skipped (lets one set partially drive each
component without manual filtering).

### Building `Field`s in bulk

`Field(mset, arch=CPU(); kw...)` builds a `NamedTuple` keyed by the variable names, with each
value materialized from the underlying per-variable `Metadata`. It requires a scalar `date`
(one snapshot per variable). For a multi-date set, build a `NamedTuple` of `FieldTimeSeries`
explicitly — one per variable — with a comprehension over `mset.names`:

```@example metadata
fields = Field(mset)              # (; temperature = Field, salinity = Field)
fields.temperature
```

```@example metadata
fts = NamedTuple(name => FieldTimeSeries(mset_ts[name]) for name in mset_ts.names)
fts.temperature[1]                # first temperature snapshot, as a Field
```

### Downloading

`download(mset)` fetches every variable in the set. The default is a per-variable loop; backends
that support batched multi-variable requests override this — for example, ERA5 pressure-level sets
route through one CDS API request per calendar day instead of one per (variable, day) pair.

## Supported datasets

NumericalEarth currently ships connectors for the following data products:

| Dataset            | Supported Variables                                      | Documentation Link                                                                                 |
|--------------------|-----------------------------------------------------------|-----------------------------------------------------------------------------------------------------|
| **Bathymetry and static grids** |                                            |                                                                                                     |
| `ETOPO2022`        | [Supported variables](@ref dataset-etopo2022-vars)        | [NOAA ETOPO 2022 overview](https://www.ncei.noaa.gov/products/etopo-global-relief-model)           |
| `GEBCO2026`        | [Supported variables](@ref dataset-gebco2024-vars)        | [GEBCO 2024 overview](https://www.gebco.net/data-products/gridded-bathymetry-data)                 |
| `IBCSOv2`          | [Supported variables](@ref dataset-ibcsov2-vars)          | [IBCSO overview](https://ibcso.org/ibcso-2024-annual-release/)                                     |
| `IBCAOv5`          | [Supported variables](@ref dataset-ibcaov5-vars)          | [IBCAO overview](https://www.gebco.net/data-products/gridded-bathymetry-data/arctic-ocean)         |
| `RTopo2`           | [Supported variables](@ref dataset-rtopo2-vars)           | [RTopo-2.0.4 (PANGAEA)](https://doi.org/10.1594/PANGAEA.905295)                                    |
| `ORCAOne`          | `:bottom_height`, `:mesh_mask`                            | [eORCA1 mesh and bathymetry (Zenodo)](https://zenodo.org/records/4436658)                          |
| `ORCATwo`          | `:bottom_height`, `:mesh_mask`                            | [ORCA2 domain configuration (Zenodo)](https://zenodo.org/records/15705144)                         |
| `ORCAQuarter`      | `:bottom_height`, `:mesh_mask`                            | [eORCA025 mesh and bathymetry (Zenodo)](https://zenodo.org/records/15494369)                       |
| `ORCATwelfth`      | `:bottom_height`, `:mesh_mask`                            | [eORCA12 mesh and bathymetry (Zenodo)](https://zenodo.org/records/15495870)                        |
| `GLORYSStatic`     | `:depth`                                                  | [Copernicus GLORYS static product](https://data.marine.copernicus.eu/product/GLOBAL_MULTIYEAR_PHY_001_030/description) |
| **Ocean reanalysis and climatology** |                                     |                                                                                                     |
| `ECCO2Monthly`     | [Supported variables](@ref dataset-ecco2monthly-vars)     | [ECCO2 documentation](https://ecco.jpl.nasa.gov/products/all/)                                     |
| `ECCO2Daily`       | [Supported variables](@ref dataset-ecco2daily-vars)       | [ECCO2 documentation](https://ecco.jpl.nasa.gov/products/all/)                                     |
| `ECCO4Monthly`     | [Supported variables](@ref dataset-ecco4monthly-vars)     | [ECCO V4r4 product guide](https://ecco-group.org/products-ECCO-V4r4.htm)                           |
| `EN4Monthly`       | [Supported variables](@ref dataset-en4monthly-vars)       | [Met Office EN4 overview](https://www.metoffice.gov.uk/hadobs/en4/)                                |
| `GLORYSDaily`      | [Supported variables](@ref dataset-glorysdaily-vars)      | [Copernicus GLORYS product page](https://data.marine.copernicus.eu/product/GLOBAL_MULTIYEAR_PHY_001_030/description) |
| `GLORYSMonthly`    | [Supported variables](@ref dataset-glorysmonthly-vars)    | [Copernicus GLORYS product page](https://data.marine.copernicus.eu/product/GLOBAL_MULTIYEAR_PHY_001_030/description) |
| `TOPAZ4bDaily`       | [Supported variables](@ref dataset-topaz4bdaily-vars)       | [Copernicus Arctic physics reanalysis](https://data.marine.copernicus.eu/product/ARCTIC_MULTIYEAR_PHY_002_003/description) |
| `TOPAZ4bMonthly`     | [Supported variables](@ref dataset-topaz4bmonthly-vars)     | [Copernicus Arctic physics reanalysis](https://data.marine.copernicus.eu/product/ARCTIC_MULTIYEAR_PHY_002_003/description) |
| `WOAAnnual`        | `:temperature`, `:salinity`, `:phosphate`, `:nitrate`, `:silicate`, `:dissolved_oxygen` | [World Ocean Atlas overview](https://www.ncei.noaa.gov/products/world-ocean-atlas) |
| `WOAMonthly`       | `:temperature`, `:salinity`, `:phosphate`, `:nitrate`, `:silicate`, `:dissolved_oxygen` | [World Ocean Atlas overview](https://www.ncei.noaa.gov/products/world-ocean-atlas) |
| **Biogeochemical reanalysis** |                                             |                                                                                                     |
| `TOPAZECOSMOMonthly`    | `:nitrate`, `:phosphate`, `:silicate`, `:dissolved_oxygen`, `:chlorophyll`, `:phytoplankton_carbon`, `:zooplankton_carbon` | [Copernicus Arctic biogeochemistry reanalysis](https://data.marine.copernicus.eu/product/ARCTIC_MULTIYEAR_BGC_002_005/description) |
| `ECCO2DarwinMonthly` | `:temperature`, `:salinity`, `:dissolved_inorganic_carbon`, `:alkalinity`, `:phosphate`, `:nitrate`, `:dissolved_organic_phosphorus`, `:particulate_organic_phosphorus`, `:dissolved_iron`, `:dissolved_silicate`, `:dissolved_oxygen` | [ECCO Darwin overview](https://ecco.jpl.nasa.gov/products/all/) |
| `ECCO4DarwinMonthly` | `:temperature`, `:salinity`, `:dissolved_inorganic_carbon`, `:alkalinity`, `:phosphate`, `:nitrate`, `:dissolved_organic_phosphorus`, `:particulate_organic_phosphorus`, `:dissolved_iron`, `:dissolved_silicate`, `:dissolved_oxygen` | [ECCO Darwin overview](https://ecco.jpl.nasa.gov/products/all/) |
| **Atmospheric forcing and reanalysis** |                                  |                                                                                                     |
| `RepeatYearJRA55`  | [Supported variables](@ref dataset-repeatyearjra55-vars)  | [JRA-55 Reanalysis](https://www.data.jma.go.jp/jra/html/JRA-55/index_en.html)                      |
| `MultiYearJRA55`   | [Supported variables](@ref dataset-multiyearjra55-vars)   | [JRA-55 Reanalysis](https://www.data.jma.go.jp/jra/html/JRA-55/index_en.html)                      |
| `ERA5HourlySingleLevel` | surface meteorology, flux, radiation, and wave variables | [ERA5 single levels overview](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=overview) |
| `ERA5MonthlySingleLevel` | surface meteorology, flux, radiation, and wave variables | [ERA5 single levels overview](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-monthly-means?tab=overview) |
| `ERA5HourlyPressureLevels` | pressure-level temperature, winds, humidity, geopotential, and cloud variables | [ERA5 pressure levels overview](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels?tab=overview) |
| `ERA5MonthlyPressureLevels` | pressure-level temperature, winds, humidity, geopotential, and cloud variables | [ERA5 pressure levels overview](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels-monthly-means?tab=overview) |
| **Regional observations** |                                                    |                                                                                                     |
| `OSPapaHourly`     | ocean profiles, near-surface meteorology, and currents    | [Ocean Station Papa dataset](https://www.pmel.noaa.gov/ocs/Papa)                                   |
| `OSPapaFluxHourly` | air-sea fluxes, stresses, evaporation, precipitation, and skin temperature | [Ocean Station Papa flux dataset](https://www.pmel.noaa.gov/ocs/Papa) |
| **Land** |                                                    |                                                                                                     |
| `ERA5HourlyLand`   | [Supported variables](@ref dataset-era5hourlyland-vars)   | [ERA5-Land hourly overview](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land?tab=overview) |
| `ERA5MonthlyLand`  | [Supported variables](@ref dataset-era5monthlyland-vars)  | [ERA5-Land monthly overview](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land-monthly-means?tab=overview) |
| `SoilGrids 2.0`     | Global profiles of soil texture, bulk density, and organic content in upper 2 meters  | [SoilGrids documentation](https://docs.isric.org/globaldata/soilgrids/)                                   |
| `OpenLandMapSoilDB` | 30 m global soil texture (sand, silt, clay) and fine-earth bulk density over 0–100 cm | [OpenLandMap STAC](https://stac.openlandmap.org/) |
| `CopernicusAlbedo` | `:albedo` — ten-day blue-sky broadband surface albedo on the global 1 km CGLS grid | [CGLS Surface Albedo](https://cds.climate.copernicus.eu/datasets/satellite-albedo) |
| `CopernicusAlbedoClimatology` | `:albedo` — 12-month climatology of the CGLS blue-sky broadband albedo | [CGLS Surface Albedo](https://cds.climate.copernicus.eu/datasets/satellite-albedo) |
| `GHSBuiltH`        | `:building_height` — mean net building height (ANBH, 100 m, epoch 2018) over a regional window; reprojected from GHSL World-Mollweide (needs `ArchGDAL`) | [GHSL GHS-BUILT-H](https://human-settlement.emergency.copernicus.eu) |
| `GHSBuiltS`        | `:built_up_fraction` — plan-area built-up fraction (10 m or 100 m) over a regional window; reprojected from GHSL World-Mollweide (needs `ArchGDAL`) | [GHSL GHS-BUILT-S](https://human-settlement.emergency.copernicus.eu) |
| `GHSBuilt`         | `:built_up_fraction` and `:building_volume` (m³ per m²): the GHS-BUILT-S fraction and its product with the epoch-2018 ANBH height, paired on the built-up surface pixels over a regional window; reprojected from GHSL World-Mollweide (needs `ArchGDAL`) | [GHSL GHS-BUILT-S and GHS-BUILT-H](https://human-settlement.emergency.copernicus.eu) |
| `ESAWorldCover`    | `:landcover_class`, `:vegetation_fraction`, and a per-class `:<class>_fraction` — 10 m land-cover classification aggregated block-wise over a regional window (needs `ArchGDAL`) | [ESA WorldCover](https://esa-worldcover.org/en/data-access) |
| `MCD15A2H` | `:leaf_area_index`, `:absorbed_par_fraction`, `:leaf_area_index_uncertainty`, `:landcover_code` — 8-day 500 m MODIS composites (needs `ArchGDAL`) | [MCD15A2H V061](https://www.earthdata.nasa.gov/data/catalog/lpcloud-mcd15a2h-061) |
| `MODISLAIClimatology` | 46-period seasonal climatology of an [`MCD15A2H`](@ref) variable | [MCD15A2H V061](https://www.earthdata.nasa.gov/data/catalog/lpcloud-mcd15a2h-061) |
| `MCD12Q1` | `:landcover_class`, `:quality_flag`, `:land_water_mask` — annual 500 m land cover on [`MCD15A2H`](@ref)'s lattice | [MCD12Q1 V061](https://www.earthdata.nasa.gov/data/catalog/lpcloud-mcd12q1-061) |
