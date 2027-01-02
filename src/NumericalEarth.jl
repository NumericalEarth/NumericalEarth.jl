module NumericalEarth

# Use the README as the module docs
@doc let
    """Helper function to read the README.md file and convert it to plain Markdown for use as module documentation."""
    function readme_for_module_docs(path::AbstractString)
        readme = read(path, String)

        # Julia docstrings use Base.Markdown, which escapes raw HTML.
        # Translate the HTML-heavy README sections to plain Markdown on the fly.
        readme = replace(readme, r"<!--.*?-->"s => "")
        readme = replace(readme,
                        r"<a\s+href=\"([^\"]+)\"[^>]*>\s*<img\s+src=\"([^\"]+)\"[^>]*?(?:alt=\"([^\"]*)\")?[^>]*>\s*</a>"s =>
                        s"[![\3](\2)](\1)")
        readme = replace(readme,
                        r"<a\s+href=\"([^\"]+)\"[^>]*>([^<]+)</a>"s =>
                        s"[\2](\1)")
        readme = replace(readme, r"<h1[^>]*>\s*([^<]+?)\s*</h1>"s => s"# \1\n")
        readme = replace(readme, r"<pre>\s*<code>"s => "```bibtex\n")
        readme = replace(readme, r"</code>\s*</pre>"s => "\n```")
        readme = replace(readme, r"<code>\s*(.*?)\s*</code>"s => s"```\n\1\n```")
        readme = replace(readme, r"</?p\b[^>]*>" => "")
        readme = replace(readme, r"</?strong\b[^>]*>" => "")
        readme = replace(readme,
                        r"<details>\s*<summary>\s*([^<]+?)\s*</summary>"s =>
                        s"### \1\n")
        readme = replace(readme, "</details>" => "")
        readme = replace(readme, r"\n{3,}" => "\n\n")

        return strip(readme)
    end

    path = joinpath(dirname(@__DIR__), "README.md")
    include_dependency(path)
    readme_for_module_docs(path)
end NumericalEarth

export
    EarthSystemModel,
    OceanOnlyModel,
    OceanSeaIceModel,
    TotalWaterNormalization,
    AtmosphereOceanModel,
    AtmosphereLandModel,
    NestedModel,
    NestedSimulation,
    nested_atmosphere_model,
    nested_ocean_model,
    nested_ocean_simulation,
    nested_sea_ice_boundary_conditions,
    nested_sea_ice_simulation,
    parent_sea_ice,
    set_parent_sea_ice!,
    parent_boundary_conditions,
    # Atmosphere-land interface closures
    BulkHumidity,
    SkinHumidity,
    FractionalHumidity,
    CriticalSaturation,
    PlantAvailableWaterStress,
    DryLayerHumidity,
    StorageBasedDryLayerDepth,
    DryLayerVaporPistonVelocity,
    ConstantTortuosity,
    PowerLawTortuosity,
    CanopyConductanceHumidity,
    CanopyInterface,
    AreaIndexUndercanopyVelocity,
    FrictionVelocityUndercanopyVelocity,
    ExponentialSoilResistance,
    GroundSurfaceResistance,
    TiledLandInterface,
    JarvisConductance,
    AbsorbedPhotosyntheticallyActiveRadiation,
    AltitudeCorrection,
    atmosphere_land_interface,
    SlabOcean,
    PrescribedOcean,
    TwoColorRadiation,
    ChlorophyllOptics,
    absorption_coefficient,
    equivalent_chlorophyll,
    PrescribedRadiation,
    PrescribedAtmosphere,
    BoundaryPrescribedComponent,
    PrescribedLand,
    ECCOPrescribedRadiation,
    JRA55PrescribedRadiation,
    JRA55PrescribedAtmosphere,
    JRA55PrescribedLand,
    GloFASPrescribedLand,
    GloFASReanalysis,
    GEUSPrescribedLand,
    GEUSSolidIceDischarge,
    ERA5PrescribedAtmosphere,
    ERA5PrescribedRadiation,
    FreezingLimitedOceanTemperature,
    SurfaceRadiationProperties,
    InterfaceRadiationFlux,
    LatitudeDependentAlbedo,
    TabulatedAlbedo,
    SeaIceAlbedo,
    SimilarityTheoryFluxes,
    FixedIterations,
    ConvergenceStopCriteria,
    FixedPointSolver,
    NestedFrictionVelocitySolver,
    DefaultInterfaceSolver,
    CoefficientBasedFluxes,
    SimilarityScales,
    MomentumRoughnessLength,
    ScalarRoughnessLength,
    ComponentInterfaces,
    SurfacePartition,
    SkinTemperature,
    BulkTemperature,
    DiffusiveFlux,
    SoilConductiveFlux,
    EnergyBalanceTemperature,
    SoilSkinTemperature,
    InteriorDiffusivity,
    # Land (prognostic SlabLand + closures)
    SlabLand,
    SlabEnergy,
    BucketHydrology,
    WaterCoupledEnergy,
    VariablySaturatedHydrology,
    VanGenuchtenRetention, VanGenuchtenConductivity,
    WaterViscosity, CosbyConductivity, saturated_conductivity,
    NoDeepLiquidWaterFlux, FreeDrainageFlux, DarcyDeepLiquidWaterFlux, LinearReservoirDrainage,
    NoRunoff, InfiltrationCapacityRunoff,
    WeynantsPedotransfer, HYPRESPedotransfer,
    soil_hydraulic_parameters, soil_hydraulic_properties,
    # Urban aerodynamic roughness closures
    MorphometricRoughness,
    IsotropicFrontalArea, EmpiricalFrontalArea,
    UniformHeight, VariableHeight,
    urban_roughness,
    fill_aerodynamic_roughness_gaps!,
    surface_temperature,
    AboveDisplacement,
    surface_layer_diagnostics,
    regrid_bathymetry,
    regrid_topography,
    regrid_ocean_fraction,
    smooth_topography!,
    connect_basins!,
    Metadata, Metadatum, MetadataSet,
    BoundingBox,
    Column, Linear, Nearest,
    ECCOMetadatum,
    EN4Metadatum,
    ETOPO2022,
    GLO30, GLO90,
    ECCO2Daily, ECCO2Monthly, ECCO4Monthly,
    ECCO2DarwinMonthly, ECCO4DarwinMonthly,
    EN4Monthly,
    WOAAnnual, WOAMonthly,
    ASTERGEDv3, ASTERGEDHigh100m, ASTERGEDLow1km,
    CopernicusAlbedo, CopernicusAlbedoClimatology, build_monthly_climatology!,
    ESAWorldCover, WorldCoverV100, WorldCoverV200,
    MCD15A2H, MCD12Q1, MODISLAIClimatology, build_lai_climatology!,
    GLORYSDaily, GLORYSMonthly, GLORYSStatic,
    AVISODaily, AVISOMonthly, AVISOMetadatum,
    TOPAZ4bDaily, TOPAZ4bMonthly, TOPAZECOSMOMonthly,
    RepeatYearJRA55, MultiYearJRA55,
    ERA5HourlySingleLevel, ERA5MonthlySingleLevel, ERA5YearlySingleLevel,
    ERA5HourlyPressureLevels, ERA5MonthlyPressureLevels,
    ERA5HourlyLand, ERA5MonthlyLand,
    CDSAPIClient, CopernicusClimateDataStoreClient,
    ORCAOne, ORCATwo, ORCAQuarter, ORCATwelfth,
    TPXO10Atlas,
    ORCAGrid,
    OpenLandMapSoilDB,
    SoilGrids2,
    GlobalBuildingFootprints3D, building_morphometry,
    GHSBuiltH, GHSBuiltS, GHSBuiltS10m, GHSBuiltS100m, GHSBuilt,
    first_date, last_date, all_dates,
    LinearlyTaperedPolarMask,
    DatasetRestoring,
    atmosphere_model,
    atmosphere_simulation,
    land_model,
    land_simulation,
    breeze_prognostic_state,
    hydrostatic_pressure_from_surface,
    ocean_simulation,
    Frazil,
    river_mouth_vertical_diffusivity,
    earth_tidal_harmonics,
    earth_tidal_constituents,
    sea_ice_simulation,
    default_sea_ice,
    IceShelfOceanInterface,
    VelocityBasedFrictionVelocity,
    compute_ice_shelf_fluxes!,
    ice_shelf_boundary_conditions,
    ice_shelf_tracer_forcing,
    initialize!,
    net_ocean_heat_flux, sea_ice_ocean_heat_flux, atmosphere_ocean_heat_flux,
    net_ocean_freshwater_flux, sea_ice_ocean_freshwater_flux, atmosphere_ocean_freshwater_flux,
    meridional_heat_transport,
    location,
    native_grid,
    natural_earth_lines,
    surface_elevation,
    exchange_state!,
    total_density,
    visualize_nested_domain

using DataDeps: DataDeps
using DocStringExtensions: DocStringExtensions
using Oceananigans: Oceananigans, initialize!, location
using Oceananigans.Architectures: CPU
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid, GridFittedBottom

"""
    natural_earth_lines(name; scale = 50)

Return `(longitudes, latitudes)` for the Natural Earth feature layer `name` (e.g.
`"admin_1_states_provinces_lines"` or `"admin_0_boundary_lines_land"`) as NaN-separated
vectors, ready to draw as disjoint segments with a plotting backend, as in
`lines!(axis, longitudes, latitudes)`. `scale` selects the Natural Earth resolution
(`10`, `50`, or `110`).

Requires `NaturalEarth` and `GeoInterface` to be loaded — the method lives in
`NumericalEarthNaturalEarthExt`.
"""
function natural_earth_lines end

"""
    visualize_nested_domain(grid; parent = nothing, kw...)

Return a `Makie.Figure` mapping the domain of `grid` — a topography/bathymetry basemap
with the domain drawn as a box — for checking a configuration's geography before running.
When `parent` (a `BoundingBox` or another grid) is given, its region is drawn as a second
box, visualizing the nesting; omit it to map a single domain.

Keyword arguments
=================

- `parent`: a `BoundingBox` or grid whose region is drawn as the outer (parent) box. Default: `nothing`.
- `padding`: margin (degrees) between the outermost region and the map edge. Default: `2.5`.
- `resolution`: basemap sampling resolution (degrees). Default: `1/30`.
- `dataset`: relief dataset for the basemap. Default: `ETOPO2022()`.
- `boundaries`: draw Natural Earth state/country boundary lines (requires `NaturalEarth`
  and `GeoInterface` to be loaded). Default: `true`.
- `landmarks`: `label => (λ, φ)` pairs marked with stars, e.g. `tuple("ARM SGP" => (-97.485, 36.605))`.
  Default: `tuple()`.
- `label`, `parent_label`: legend labels for the two domain boxes. Defaults: `"grid"`, `"parent"`.
- `title`: axis title. Default: `""`.

Requires a Makie backend (e.g. `CairoMakie`) to be loaded — the method lives in
`NumericalEarthMakieExt`.
"""
function visualize_nested_domain end

#####
##### Source code
#####

# Oceananigans 0.118 and 0.119 have regional dispatch but no @regional macro.
@static if !isdefined(Oceananigans.Utils, Symbol("@regional"))
    macro regional(types)
        names = Meta.isexpr(types, :tuple) ? types.args : (types,)
        definitions = Expr(:block)
        for name in names
            T = esc(name)
            push!(definitions.args, quote
                @inline Oceananigans.Utils.getregion(x::$T, r) =
                    $T(map(f -> Oceananigans.Utils._getregion(getfield(x, f), r), fieldnames($T))...)
                @inline Oceananigans.Utils._getregion(x::$T, r) =
                    $T(map(f -> Oceananigans.Utils.getregion(getfield(x, f), r), fieldnames($T))...)
            end)
        end
        return definitions
    end
end

include("DataWrangling/DataWrangling.jl")
include("EarthSystemModels/EarthSystemModels.jl")
include("NestedModels/NestedModels.jl")
include("Bathymetry/Bathymetry.jl")
include("Oceans/Oceans.jl")
include("Atmospheres/Atmospheres.jl")
include("Lands/Lands.jl")
include("Radiations/Radiations.jl")
include("SeaIces/SeaIces.jl")
include("IceShelves/IceShelves.jl")
include("Diagnostics/Diagnostics.jl")

using .DataWrangling
using .DataWrangling: ETOPO, ECCO, GLORYS, EN4, WOA, JRA55, TPXO
using .Bathymetry
using .EarthSystemModels
using .Atmospheres
using .Lands
using .Radiations
using .Oceans
using .SeaIces
using .IceShelves
using .Diagnostics
using .EarthSystemModels: ComponentInterfaces, MomentumRoughnessLength, ScalarRoughnessLength, default_sea_ice
using .NestedModels
using .NestedModels: NestedModel, NestedSimulation, nested_atmosphere_model, parent_boundary_conditions
using .Oceans: nested_ocean_model, nested_ocean_simulation
using .SeaIces: nested_sea_ice_boundary_conditions, nested_sea_ice_simulation, parent_sea_ice, set_parent_sea_ice!
using .DataWrangling.ETOPO
using .DataWrangling.TPXO
using .DataWrangling.ECCO
using .DataWrangling.GLORYS
using .DataWrangling.EN4
using .DataWrangling.ORCA
using .DataWrangling.WOA
using .DataWrangling.JRA55
using .DataWrangling.GloFAS
using .DataWrangling.GEUS
using .DataWrangling.ERA5
using .DataWrangling.SoilGrids
using .DataWrangling.ASTERGED
using .DataWrangling.CopernicusDEM
using .DataWrangling.CopernicusLandAlbedo
using .DataWrangling.OpenLandMap
using .DataWrangling.GloBFP3D
using .DataWrangling.GHSL
using .DataWrangling.MODISLand
using .DataWrangling.WorldCover

using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    Nx, Ny, Nz = 32, 32, 10
    @compile_workload begin
        depth = 6000
        z = Oceananigans.Grids.ExponentialDiscretization(Nz, -depth, 0)
        grid = Oceananigans.OrthogonalSphericalShellGrids.TripolarGrid(CPU(); size=(Nx, Ny, Nz), halo=(7, 7, 7), z)
        grid = ImmersedBoundaryGrid(grid, GridFittedBottom((x, y) -> -5000))
        # ocean = ocean_simulation(grid)
        # model = OceanOnlyModel(ocean)
    end
end

end # module
