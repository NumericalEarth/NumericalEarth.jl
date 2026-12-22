# Supported datasets

NumericalEarth currently ships connectors for the following data products:

| Dataset            | Supported Variables                                      | Documentation Link                                                                                 |
|--------------------|-----------------------------------------------------------|-----------------------------------------------------------------------------------------------------|
| **Bathymetry and static grids** |                                            |                                                                                                     |
| `ETOPO2022`        | [Supported variables](@ref dataset-etopo2022-vars)        | [NOAA ETOPO 2022 overview](https://www.ncei.noaa.gov/products/etopo-global-relief-model)           |
| `GEBCO2026`        | [Supported variables](@ref dataset-gebco2024-vars)        | [GEBCO 2024 overview](https://www.gebco.net/data-products/gridded-bathymetry-data)                 |
| `IBCSOv2`          | [Supported variables](@ref dataset-ibcsov2-vars)          | [IBCSO overview](https://ibcso.org/ibcso-2024-annual-release/)                                     |
| `IBCAOv5`          | [Supported variables](@ref dataset-ibcaov5-vars)          | [IBCAO overview](https://www.gebco.net/data-products/gridded-bathymetry-data/arctic-ocean)         |
| `RTopo2`           | [Supported variables](@ref dataset-rtopo2-vars)           | [RTopo-2.0.4 (PANGAEA)](https://doi.org/10.1594/PANGAEA.905295)                                    |
| `GLO30`            | [Supported variables](@ref dataset-glo30-vars)            | [Copernicus DEM GLO-30 (Earth Data Hub)](https://earthdatahub.destine.eu/collections/copernicus-dem/datasets/GLO-30) |
| `GLO90`            | [Supported variables](@ref dataset-glo90-vars)            | [Copernicus DEM GLO-90 (Earth Data Hub)](https://earthdatahub.destine.eu/collections/copernicus-dem/datasets/GLO-90) |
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
| `RACMOAntarcticaMonthly` | [Supported variables](@ref dataset-racmoantarcticamonthly-vars) | [RACMO2.3p2 ANT27 monthly (Zenodo)](https://doi.org/10.5281/zenodo.7760491) |
| **Land** |                                                    |                                                                                                     |
| `ERA5HourlyLand`   | [Supported variables](@ref dataset-era5hourlyland-vars)   | [ERA5-Land hourly overview](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land?tab=overview) |
| `ERA5MonthlyLand`  | [Supported variables](@ref dataset-era5monthlyland-vars)  | [ERA5-Land monthly overview](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land-monthly-means?tab=overview) |
| **Regional observations** |                                                    |                                                                                                     |
| `OSPapaHourly`     | ocean profiles, near-surface meteorology, and currents    | [Ocean Station Papa dataset](https://www.pmel.noaa.gov/ocs/Papa)                                   |
| `OSPapaFluxHourly` | air-sea fluxes, stresses, evaporation, precipitation, and skin temperature | [Ocean Station Papa flux dataset](https://www.pmel.noaa.gov/ocs/Papa) |

## [Supported variables for ETOPO2022](@id dataset-etopo2022-vars)

- `:bottom_height` - Global bathymetry/topography on a 1 arc-minute grid.

## [Supported variables for GLO30](@id dataset-glo30-vars)

- `:bottom_height` - Surface elevation (Digital Surface Model) on a global 30 m
  (1 arc-second) grid from the `GLO30` dataset. Read in regional windows only;
  requires a DestinE access token and `using Zarr`.

## [Supported variables for GLO90](@id dataset-glo90-vars)

- `:bottom_height` - Surface elevation (Digital Surface Model) on a global 90 m
  (3 arc-second) grid from the `GLO90` dataset; the coarser sibling of GLO-30.

## [Supported variables for ECCO2Monthly](@id dataset-ecco2monthly-vars)

- `:temperature` - Potential temperature on the ECCO2 three-dimensional grid (degC).
- `:salinity` - Practical salinity (psu).
- `:u_velocity` - Zonal velocity component (m s⁻¹).
- `:v_velocity` - Meridional velocity component (m s⁻¹).
- `:free_surface` - Sea surface height anomaly (m).
- `:sea_ice_thickness` - Effective sea-ice thickness (m).
- `:sea_ice_concentration` - Sea-ice area fraction (dimensionless).
- `:net_heat_flux` - Net surface heat flux into the ocean (W m⁻²).

## [Supported variables for ECCO2Daily](@id dataset-ecco2daily-vars)

- `:temperature` - Potential temperature on the ECCO2 three-dimensional grid (degC).
- `:salinity` - Practical salinity (psu).
- `:u_velocity` - Zonal velocity component (m s⁻¹).
- `:v_velocity` - Meridional velocity component (m s⁻¹).
- `:free_surface` - Sea surface height anomaly (m).
- `:sea_ice_thickness` - Effective sea-ice thickness (m).
- `:sea_ice_concentration` - Sea-ice area fraction (dimensionless).
- `:net_heat_flux` - Net surface heat flux into the ocean (W m⁻²).

## [Supported variables for ECCO4Monthly](@id dataset-ecco4monthly-vars)

- `:temperature` - Potential temperature on the ECCO V4 grid (degC).
- `:salinity` - Practical salinity (psu).
- `:u_velocity` - Zonal velocity component (m s⁻¹).
- `:v_velocity` - Meridional velocity component (m s⁻¹).
- `:free_surface` - Sea surface height anomaly (m).
- `:sea_ice_thickness` - Effective sea-ice thickness (m).
- `:sea_ice_concentration` - Sea-ice area fraction (dimensionless).
- `:net_heat_flux` - Net surface heat flux into the ocean (W m⁻²).
- `:sensible_heat_flux` - Surface sensible heat flux (W m⁻²).
- `:latent_heat_flux` - Surface latent heat flux (W m⁻²).
- `:net_freshwater_flux` - Net surface freshwater flux into the ocean (kg m⁻² s⁻¹).
- `:net_longwave` - Net longwave radiation at the surface (W m⁻²).
- `:downwelling_shortwave` - Downward shortwave radiation at the surface (W m⁻²).
- `:downwelling_longwave` - Downward longwave radiation at the surface (W m⁻²).

## [Supported variables for EN4Monthly](@id dataset-en4monthly-vars)

- `:temperature` - Objective analyses of ocean temperature (degC).
- `:salinity` - Objective analyses of ocean salinity (psu).

## [Supported variables for GLORYSDaily](@id dataset-glorysdaily-vars)

- `:temperature` - Potential temperature (degC).
- `:salinity` - Practical salinity (psu).
- `:u_velocity` - Zonal velocity component (m s⁻¹).
- `:v_velocity` - Meridional velocity component (m s⁻¹).
- `:sea_ice_concentration` - Sea-ice area fraction (dimensionless).
- `:sea_ice_thickness` - Sea-ice thickness (m).
- `:sea_ice_u_velocity` - Zonal sea-ice drift (m s⁻¹).
- `:sea_ice_v_velocity` - Meridional sea-ice drift (m s⁻¹).
- `:free_surface` - Sea surface height (m).
- `:depth` - Static bathymetry/depth (m).

## [Supported variables for GLORYSMonthly](@id dataset-glorysmonthly-vars)

- `:temperature` - Potential temperature (degC).
- `:salinity` - Practical salinity (psu).
- `:u_velocity` - Zonal velocity component (m s⁻¹).
- `:v_velocity` - Meridional velocity component (m s⁻¹).
- `:sea_ice_concentration` - Sea-ice area fraction (dimensionless).
- `:sea_ice_thickness` - Sea-ice thickness (m).
- `:sea_ice_u_velocity` - Zonal sea-ice drift (m s⁻¹).
- `:sea_ice_v_velocity` - Meridional sea-ice drift (m s⁻¹).
- `:free_surface` - Sea surface height (m).
- `:depth` - Static bathymetry/depth (m).

## [Supported variables for TOPAZ4bDaily](@id dataset-topaz4bdaily-vars)

- `:temperature` - Potential temperature (degC).
- `:salinity` - Practical salinity (psu).
- `:u_velocity` - Eastward velocity (m s⁻¹).
- `:v_velocity` - Northward velocity (m s⁻¹).
- `:free_surface` - Sea surface height (m).
- `:sea_ice_concentration` - Sea-ice area fraction (dimensionless).
- `:sea_ice_thickness` - Sea-ice thickness (m).
- `:snow_thickness` - Snow thickness on sea ice (m).
- `:sea_ice_u_velocity` - Eastward sea-ice drift (m s⁻¹).
- `:sea_ice_v_velocity` - Northward sea-ice drift (m s⁻¹).

## [Supported variables for TOPAZ4bMonthly](@id dataset-topaz4bmonthly-vars)

- `:temperature` - Potential temperature (degC).
- `:salinity` - Practical salinity (psu).
- `:u_velocity` - Eastward velocity (m s⁻¹).
- `:v_velocity` - Northward velocity (m s⁻¹).
- `:free_surface` - Sea surface height (m).
- `:sea_ice_concentration` - Sea-ice area fraction (dimensionless).
- `:sea_ice_thickness` - Sea-ice thickness (m).
- `:snow_thickness` - Snow thickness on sea ice (m).
- `:sea_ice_u_velocity` - Eastward sea-ice drift (m s⁻¹).
- `:sea_ice_v_velocity` - Northward sea-ice drift (m s⁻¹).

## [Supported variables for RepeatYearJRA55](@id dataset-repeatyearjra55-vars)

- `:temperature` - 2 m air temperature (K).
- `:specific_humidity` - 2 m specific humidity (kg kg⁻¹).
- `:eastward_velocity` - 10 m eastward wind (m s⁻¹).
- `:northward_velocity` - 10 m northward wind (m s⁻¹).
- `:sea_level_pressure` - Sea-level pressure (Pa).
- `:downwelling_shortwave_radiation` - Downward shortwave radiation (W m⁻²).
- `:downwelling_longwave_radiation` - Downward longwave radiation (W m⁻²).
- `:rain_freshwater_flux` - Liquid water precipitation flux (kg m⁻² s⁻¹).
- `:snow_freshwater_flux` - Solid precipitation flux (kg m⁻² s⁻¹).
- `:river_freshwater_flux` - River discharge flux (kg m⁻² s⁻¹).
- `:iceberg_freshwater_flux` - Iceberg calving flux (kg m⁻² s⁻¹).

## [Supported variables for MultiYearJRA55](@id dataset-multiyearjra55-vars)

- `:temperature` - 2 m air temperature (K).
- `:specific_humidity` - 2 m specific humidity (kg kg⁻¹).
- `:eastward_velocity` - 10 m eastward wind (m s⁻¹).
- `:northward_velocity` - 10 m northward wind (m s⁻¹).
- `:sea_level_pressure` - Sea-level pressure (Pa).
- `:downwelling_shortwave_radiation` - Downwelling shortwave radiation (W m⁻²).
- `:downwelling_longwave_radiation` - Downwelling longwave radiation (W m⁻²).
- `:rain_freshwater_flux` - Precipitation flux from liquid (kg m⁻² s⁻¹).
- `:snow_freshwater_flux` - Precipitation flux from snow/ice (kg m⁻² s⁻¹).
- `:river_freshwater_flux` - River discharge flux (kg m⁻² s⁻¹).
- `:iceberg_freshwater_flux` - Iceberg calving flux (kg m⁻² s⁻¹).

## [Supported variables for ERA5HourlyLand](@id dataset-era5hourlyland-vars)

- `:skin_temperature` - Skin (surface) temperature (K).
- `:soil_temperature_level_1` - Soil temperature, layer 1 (0-7 cm) (K).
- `:soil_temperature_level_2` - Soil temperature, layer 2 (7-28 cm) (K).
- `:soil_temperature_level_3` - Soil temperature, layer 3 (28-100 cm) (K).
- `:soil_temperature_level_4` - Soil temperature, layer 4 (100-289 cm) (K).
- `:volumetric_soil_water_layer_1` - Volumetric soil water, layer 1 (0-7 cm) (m³ m⁻³).
- `:volumetric_soil_water_layer_2` - Volumetric soil water, layer 2 (7-28 cm) (m³ m⁻³).
- `:volumetric_soil_water_layer_3` - Volumetric soil water, layer 3 (28-100 cm) (m³ m⁻³).
- `:volumetric_soil_water_layer_4` - Volumetric soil water, layer 4 (100-289 cm) (m³ m⁻³).
- `:temperature` - 2 m air temperature (K).
- `:dewpoint_temperature` - 2 m dewpoint temperature (K).
- `:snow_water_equivalent` - Snow depth water equivalent (m of water equivalent).
- `:snow_depth` - Instantaneous snow depth (m).

Ocean cells are masked and never inpainted.

## [Supported variables for ERA5MonthlyLand](@id dataset-era5monthlyland-vars)

Same variables as [ERA5HourlyLand](@ref dataset-era5hourlyland-vars), as monthly means.

## [Supported variables for IBCSOv2](@id dataset-ibcsov2-vars)

- `:bottom_height` - Southern Ocean bathymetry at 500 m resolution, south of 50°S (m).

## [Supported variables for GEBCO2026](@id dataset-gebco2024-vars)

- `:bottom_height` - Global bathymetry and topography at 15 arc-second resolution (m).

## [Supported variables for IBCAOv5](@id dataset-ibcaov5-vars)

- `:bottom_height` - Arctic Ocean bathymetry at 100 m resolution, north of 64°N, including Greenland ice sheet surface elevation (m).

## [Supported variables for RACMOAntarcticaMonthly](@id dataset-racmoantarcticamonthly-vars)

- `:surface_mass_balance` - Surface mass balance (kg m⁻² s⁻¹), the monthly total divided by the month length.
- `:temperature` - 2 m air temperature (K).
- `:skin_temperature` - Surface skin temperature (K).

## [Supported variables for RTopo2](@id dataset-rtopo2-vars)

- `:bottom_height` - Global bedrock topography at 30 arc-second resolution, including the bed under grounded and floating ice (m).
- `:ice_draft` - Height of the ice base for the Antarctic and Greenland ice sheets and ice shelves, zero where there is no ice (m). Regrid with `regrid_ice_draft`.
