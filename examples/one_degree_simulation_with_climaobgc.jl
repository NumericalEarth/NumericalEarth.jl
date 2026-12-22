# # [One-degree global ocean--sea ice--biogeochemistry simulation](@id one-degree-ocean-seaice-climaobgc)
#
# This example configures a global ocean--sea ice simulation on the 1ᵒ NEMO eORCA1 grid, in a configuration
# similar to the Ocean Model Intercomparison Project (OMIP) protocol of [griffies2016omip](@citet):
# 100 vertical levels, CATKE vertical mixing over a uniform background diffusivity, Gent-McWilliams and Redi
# isopycnal mixing discretized on Griffies triads, and a biharmonic viscosity.
# The simulation is forced by repeat-year JRA55 atmospheric reanalysis, its surface salinity is restored to the
# World Ocean Atlas monthly climatology, and it is initialized by World Ocean Atlas temperature and salinity and
# by ECCO sea ice concentration and thickness.
#
# This example extends `one_degree_simulation.jl` with the `CarbonAlkalinityNutrients` biogeochemistry of
# ClimaOceanBiogeochemistry. Its carbon, alkalinity, nutrient and iron tracers are initialized from the
# ECCO2 Darwin (LLC270) state of January 1993, aeolian iron is deposited at the surface from the Mahowald
# climatology, and the air-sea CO₂ flux is computed by the `NumericalEarthClimaOceanBiogeochemistryExt`
# extension, which also supplies the photosynthetically active radiation from the shortwave radiation.
#
# For this example, we need Oceananigans, NumericalEarth, ClimaOceanBiogeochemistry, ClimaSeaIce,
# WorldOceanAtlasTools, Dates, CUDA, and CairoMakie to visualize the simulation.

using NumericalEarth
using Oceananigans
using Oceananigans.Units
using ClimaOceanBiogeochemistry: CarbonAlkalinityNutrients
using ClimaSeaIce: IncrementalRemapping, ConductiveFlux, UniformThicknessDistribution
using WorldOceanAtlasTools
using Dates
using Printf
using Statistics
using CUDA
using Adapt: Adapt

# ### Grid and Bathymetry
#
# The horizontal grid and the bathymetry come from the NEMO eORCA1 mesh, of which we keep only the largest
# connected basin. In the vertical we use 100 levels whose spacing grows by 7.49% per level from 1.5 m at
# the surface until it reaches 100 m at about 1400 m depth, so that the 100 levels span 5500 m.

arch = GPU()

# ### Long runs and checkpointing
#
# This simulation is meant to run for 100 years, which takes many jobs on a cluster. The simulation
# writes a checkpoint every four months (120 days) and at the end of every job, so that the same script can be submitted
# repeatedly: if a checkpoint exists, the simulation is picked up from it and the initial condition below
# is skipped. The output writers are told not to overwrite their files when picking up, so the
# snapshots and time averages accumulate across jobs.

#stop_time       = 100 * 365days
stop_time       = 1 * 365days
wall_time_limit = parse(Float64, get(ENV, "WALL_TIME_LIMIT", string(7.5 * 3600))) # s, just under the walltime of a job
pickup          = any(startswith("checkpoint_iteration"), readdir("."))

top_cell_thickness = 1.5          # m

z = ReferenceToStretchedDiscretization(extent = 5500,
                                       constant_spacing = top_cell_thickness,
                                       constant_spacing_extent = top_cell_thickness,
                                       maximum_spacing = 100,
                                       stretching = LinearStretching(0.0749),
                                       rounding_digits = 4,
                                       mutable = true)

grid = ORCAGrid(arch; dataset = ORCAOne(), Nz = 100, z, halo = (8, 8, 8), major_basins = 1)

# ### Closures
#
# Vertical mixing is CATKE [wagner2025catke](@citep), on top of a uniform background
# diffusivity ``κ`` = 10⁻⁵ m² s⁻¹ and viscosity ``ν`` = 3 × 10⁻⁵ m² s⁻¹. The mesoscale eddy fluxes are
# parameterized with a [gent1990isopycnal](@citet) skew diffusivity of 500 m² s⁻¹
# and a [redi1982oceanic](@citet) isopycnal diffusivity of 800 m² s⁻¹, both discretized with the
# triads of [griffies1998isoneutral](@citet) and [griffies1998skew](@citet).
# Finally, a biharmonic viscosity ``ν = A_z^2 / λ`` damps grid-scale motions on a timescale ``λ`` = 50 days
# independently of the cell area ``A_z``.

using Oceananigans.TurbulenceClosures: IsopycnalSkewSymmetricDiffusivity
using Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities: CATKEMixingLength
using Oceananigans.Operators: Az

vertical_mixing = CATKEVerticalDiffusivity(VerticallyImplicitTimeDiscretization();
                                           mixing_length = CATKEMixingLength(Cᵇ = 0.01),
                                           maximum_viscosity = 3,
                                           maximum_tracer_diffusivity = 3,
                                           maximum_tke_diffusivity = 3,
                                           negative_tke_damping_time_scale = 10)

background_mixing = VerticalScalarDiffusivity(κ = 1e-5, ν = 3e-5)

eddy_closure = IsopycnalSkewSymmetricDiffusivity(κ_skew = 500, κ_symmetric = 800)

@inline biharmonic_viscosity(i, j, k, grid, ℓx, ℓy, ℓz, clock, fields, λ) = Az(i, j, k, grid, ℓx, ℓy, ℓz)^2 / λ

horizontal_viscosity = HorizontalScalarBiharmonicDiffusivity(ν = biharmonic_viscosity,
                                                             discrete_form = true,
                                                             parameters = 50days)

# ### Land
#
# The river and iceberg runoff of JRA55-do [tsujino2018jra](@citep) is spread over the eight wet cells closest to each river mouth.
# We build the land before the ocean, so that the ocean can enhance the vertical mixing at the river mouths.

land = JRA55PrescribedLand(grid; spread_radius = nothing, maximum_spread_cells = 8)

# ### Biogeochemistry
#
# The `CarbonAlkalinityNutrients` model carries `DIC`, `ALK`, `PO₄`, `NO₃`, `DOP`, `POP`, `PIC` and `Fe`.
# The atmospheric pCO₂ is held fixed at its value in 1993.

bgc = CarbonAlkalinityNutrients(; grid,
                                rain_ratio_inorganic_to_organic_carbon        = 1e-1,
                                maximum_net_community_production_rate         = 4e-3 / 365.25days,
                                particulate_inorganic_carbon_sinking_velocity = -15 / days,
                                atmospheric_pCO₂                              = 357e-6)

# Aeolian iron is deposited at the surface from the Mahowald et al. (2009) soluble iron dust climatology,
# which is cycled every year. Deposition is a downward flux, hence the minus sign in the top boundary condition
# convention of Oceananigans, where fluxes are positive upward.

struct AeolianIronDeposition{F} <: Function
    deposition :: F
end

Adapt.adapt_structure(to, flux::AeolianIronDeposition) = AeolianIronDeposition(Adapt.adapt(to, flux.deposition))

@inline Oceananigans.BoundaryConditions.getbc(flux::AeolianIronDeposition, i, j, grid, clock, fields) =
    @inbounds - flux.deposition[i, j, 1, Oceananigans.Units.Time(clock.time)]

aeolian_iron_metadata = Metadata(:aeolian_iron_deposition; dataset = ECCO4DarwinClimatology())
aeolian_iron = FieldTimeSeries(aeolian_iron_metadata, grid; time_indices_in_memory = 12)

# ### Ocean simulation
#
# The penetrating shortwave radiation is absorbed in two bands, whose attenuation follows the SeaWiFS
# monthly chlorophyll climatology, cycled every year, as in [manizza2005bio](@citet). The surface salinity is restored to the World Ocean
# Atlas monthly climatology with a piston velocity of 0.254 m day⁻¹, which over the 1.5 m top cell
# corresponds to a restoring rate of 0.254 / 1.5 day⁻¹. The restoring is applied as a surface salt flux
# whose global mean is removed, so that it neither adds nor removes salt.

using NumericalEarth.DataWrangling: SeaWiFSMonthly,
                                    SurfaceFluxRestoring,
                                    ConservativeSurfaceFluxRestoring,
                                    ConservativeSurfaceFluxRestoringCallback

chlorophyll_dates    = (DateTime(2000, 1, 1), DateTime(2000, 12, 1))
chlorophyll_metadata = Metadata(:chlorophyll; dataset = SeaWiFSMonthly(), dates = chlorophyll_dates)
chlorophyll          = FieldTimeSeries(chlorophyll_metadata, grid)
radiative_forcing    = TwoColorRadiation(grid; chlorophyll)

piston_velocity    = 0.254 / days # m s⁻¹

salinity_restoring = DatasetRestoring(Metadata(:salinity; dataset = ECCO4Monthly()), arch;
                                      rate = piston_velocity / top_cell_thickness,
                                      time_indices_in_memory = 12)

salinity_flux = ConservativeSurfaceFluxRestoring(SurfaceFluxRestoring(salinity_restoring), grid)

# We use a split-explicit free surface with 300 barotropic substeps, fifth-order WENO for momentum and
# seventh-order WENO for tracers. Both treat vertical advection implicitly wherever the vertical Courant
# number exceeds one. Near boundaries, where the WENO stencil does not fit, the tracer scheme steps down
# through fifth- and third-order WENO to a first-order `UpwindBiased` scheme. We choose upwind at the
# boundaries because it is conservative, unlike `Centered(order = 2)`, although it is more diffusive.

time_discretization = AdaptiveVerticallyImplicitDiscretization(cfl = 1)

free_surface       = SplitExplicitFreeSurface(grid; substeps = 300)
momentum_advection = WENOVectorInvariant(order = 5; time_discretization)
buffer_scheme      = UpwindBiased(order = 1)
buffer_scheme      = WENO(order = 3; buffer_scheme, time_discretization)
#buffer_scheme      = WENO(order = 5; bounds, buffer_scheme)
tracer_advection   = WENO(order = 5; buffer_scheme, time_discretization)

# WENO is not positivity-preserving, so it can undershoot to negative concentrations at sharp gradients.
# The sinking particulate tracers POP and PIC are therefore advected in the vertical with a monotone
# first-order upwind scheme, while keeping the same WENO scheme as the other tracers in the horizontal.
# Tracers that are not named in a `NamedTuple` fall back to a default scheme, so we list all of them.

monotone_vertical_advection = UpwindBiased(order = 1; time_discretization)
particulate_advection = FluxFormAdvection(tracer_advection, tracer_advection, monotone_vertical_advection)

tracer_names = (:T, :S, :DIC, :ALK, :PO₄, :NO₃, :DOP, :POP, :PIC, :Fe)
tracer_advection = NamedTuple(name => (name in (:POP, :PIC) ? particulate_advection : tracer_advection)
                              for name in tracer_names)

ocean = ocean_simulation(grid; momentum_advection, tracer_advection, free_surface, radiative_forcing,
                         reference_density = 1026,
                         closure = (vertical_mixing, eddy_closure, horizontal_viscosity, background_mixing),
                         river_routing = land.river_routing,
                         biogeochemistry = bgc,
                         additional_surface_fluxes = (; S = salinity_flux, Fe = AeolianIronDeposition(aeolian_iron)))

# ### Sea Ice simulation
#
# The sea ice has the elastic--viscous--plastic (EVP) rheology of [hunke1997elastic](@citet),
# a snow layer over a slab of ice, and is advected by the incremental remapping of
# [lipscomb2004modeling](@citet). The ice--ocean drag is computed against the ocean
# velocity averaged over the top 6 m. Heat is conducted through the snow and the ice as if each were spread
# uniformly over four sub-grid categories, which raises the effective conductivity of both by a factor
# ``1 + 1/3 + 1/5 + 1/7``.

dynamics = NumericalEarth.SeaIces.sea_ice_dynamics(grid, ocean; sea_ice_ocean_drag_reference_depth = 6)

itd_shape = UniformThicknessDistribution(categories = 4)
internal_heat_flux  = ConductiveFlux(; conductivity = 2, itd_shape)
snow_thermodynamics = NumericalEarth.SeaIces.default_snow_thermodynamics(grid; itd_shape)

sea_ice = sea_ice_simulation(grid, ocean; dynamics, internal_heat_flux, snow_thermodynamics,
                             advection = IncrementalRemapping())

# ### Initial condition
#
# We initialize the ocean temperature and salinity with the World Ocean Atlas annual climatology, the
# biogeochemical tracers with the ECCO2 Darwin state of January 1993, and the sea ice with the ECCO
# state estimate of the same month. The ECCO2 Darwin dissolved organic phosphorus is not available for
# this date, so it starts from a low uniform concentration (mol m⁻³).
# When picking up from a checkpoint the state is restored instead, so we skip this.

darwin(name) = Metadatum(name; dataset = ECCO4DarwinMonthly(), date = DateTime(1993, 1, 1))

if !pickup
    set!(ocean.model, MetadataSet((:temperature, :salinity); dataset = ECCO4Monthly(), date = DateTime(1993, 1, 1)))

    set!(ocean.model, DIC = darwin(:dissolved_inorganic_carbon),
                      ALK = darwin(:alkalinity),
                      PO₄ = darwin(:phosphate),
                      NO₃ = darwin(:nitrate),
                      POP = darwin(:particulate_organic_phosphorus),
                      PIC = darwin(:particulate_inorganic_carbon),
                      Fe  = darwin(:dissolved_iron),
                      DOP = darwin(:dissolved_organic_phosphorus),
    )
    set!(sea_ice.model, MetadataSet((:sea_ice_thickness, :sea_ice_concentration);
                        dataset = ECCO4Monthly(),
                        date    = DateTime(1993, 1, 1),
#                        dir     = "/orcd/scratch/orcd/003/jml1/.juliadepot/scratchspaces/904d977b-046a-4731-8b86-9235c0d1ef02/ECCO/v4/",
                        ))
end

# ### JRA55-based atmospheric state and radiation
#
# We force the simulation with the JRA55-do repeat-year atmospheric state and downwelling radiation
# [stewart2020jra55](@citep). The ocean has an albedo of 0.06, and the sea ice albedo
# depends on the ice thickness, the snow thickness, and the surface temperature as in CCSM3
# [briegleb2004scientific](@citep).

atmosphere = JRA55PrescribedAtmosphere(arch)

sea_ice_albedo = SeaIceAlbedo(sea_ice.model.ice_thickness,
                              sea_ice.model.snow_thickness,
                              sea_ice.model.snow_thermodynamics.top_surface_temperature)

ocean_surface   = SurfaceRadiationProperties(0.06, 1)
sea_ice_surface = SurfaceRadiationProperties(sea_ice_albedo, 1)
radiation = JRA55PrescribedRadiation(arch; ocean_surface, sea_ice_surface)

# ### Turbulent fluxes
#
# Over the ocean, the turbulent fluxes follow the OMIP-2 bulk formulae of [large2004diurnal](@citet)
# and [large2009global](@citet), whose transfer coefficients are iterated directly, five times.
# Over the sea ice, Monin-Obukhov similarity uses the SHEBA stability functions of
# [grachev2007sheba](@citet) with roughness lengths fixed at 5 × 10⁻⁴ m for momentum and
# 5 × 10⁻⁵ m for heat and moisture, and a minimum gustiness of 0.2 m s⁻¹. The saturation specific humidity is
# enhanced by the moist-air factor of [gill1982atmosphere](@citet) over both the ocean, where it is
# 98% of the pure-water value, and the sea ice. The ice--ocean heat flux follows the three-equation formulation
# of [holland1999modeling](@citet), with a friction velocity computed from the
# ice--ocean stress.

using NumericalEarth.EarthSystemModels: AtmosphericThermodynamics
using NumericalEarth.EarthSystemModels.InterfaceComputations: LargeYeagerTransferCoefficients,
                                                              COARELogarithmicSimilarityProfile,
                                                              ConvectiveGustiness,
                                                              ImpureSaturationSpecificHumidity,
                                                              GillSaturationEnhancement,
                                                              ThreeEquationHeatFlux,
                                                              MomentumBasedFrictionVelocity,
                                                              atmosphere_sea_ice_stability_functions

saturation_enhancement = GillSaturationEnhancement()

atmosphere_ocean_interface_specific_humidity   = ImpureSaturationSpecificHumidity(AtmosphericThermodynamics.Liquid(), 0.98; saturation_enhancement)
atmosphere_sea_ice_interface_specific_humidity = ImpureSaturationSpecificHumidity(AtmosphericThermodynamics.Ice(); saturation_enhancement)

atmosphere_ocean_fluxes = CoefficientBasedFluxes(transfer_coefficients = LargeYeagerTransferCoefficients(),
                                                 solver_stop_criteria = FixedIterations(5))

atmosphere_sea_ice_fluxes = SimilarityTheoryFluxes(stability_functions = atmosphere_sea_ice_stability_functions(),
                                                   similarity_form = COARELogarithmicSimilarityProfile(),
                                                   subgrid_velocities = ConvectiveGustiness(minimum_gustiness = 0.2),
                                                   momentum_roughness_length = 5e-4,
                                                   temperature_roughness_length = 5e-5,
                                                   water_vapor_roughness_length = 5e-5)

sea_ice_ocean_heat_flux = ThreeEquationHeatFlux(sea_ice; heat_transfer_coefficient = 0.0057, friction_velocity = MomentumBasedFrictionVelocity())

# ### Coupled simulation
#
# Now we are ready to build the coupled ocean--sea ice model and bring everything together into a
# `simulation` with a 90-minute time step. The `stop_time` and `wall_time_limit` are not part of the
# checkpoint, so they are set every time the script runs.

coupled_model = OceanSeaIceModel(ocean, sea_ice; atmosphere, land, radiation,
                                 atmosphere_ocean_fluxes, atmosphere_sea_ice_fluxes, sea_ice_ocean_heat_flux,
                                 atmosphere_ocean_interface_specific_humidity,
                                 atmosphere_sea_ice_interface_specific_humidity)

simulation = Simulation(coupled_model; Δt=90minutes, stop_time, wall_time_limit)

# The checkpointer must be attached to the coupled `simulation`, not to the components. It also saves the
# state of the output writers of the components, including time averages that are partway through their window.
# We keep only the latest checkpoint.

simulation.output_writers[:checkpointer] = Checkpointer(coupled_model;
                                                        schedule = TimeInterval(120days),
                                                        prefix = "checkpoint",
                                                        cleanup = true)

# The salinity restoring flux, and with it its global mean, is recomputed from the ocean state every time step.

add_callback!(simulation, ConservativeSurfaceFluxRestoringCallback(salinity_flux, ocean.model))

# The prescribed precipitation and runoff do not balance the evaporation, so, as in most OMIP-2 models
# [tsujino2020evaluation](@citep), we remove the net freshwater imbalance at every time step and hold the
# total water of the ocean, sea ice, and snow at its initial value.

add_callback!(simulation, TotalWaterNormalization(coupled_model), IterationInterval(1))

# ### A progress messenger
#
# We write a function that prints out a helpful progress message while the simulation runs.

wall_time = Ref(time_ns())

function progress(sim)
    ocean = sim.model.ocean
    tracers = ocean.model.tracers
    Nz = ocean.model.grid.Nz
    T = tracers.T
    Tmin, Tmax = minimum(T), maximum(T)

    # Surface means are taken over wet cells only: land cells are zero in these fields and would
    # otherwise dilute the averages. Salinity is zero on land and positive in the ocean.
    surface(field) = Array(interior(field, :, :, Nz))
    wet = surface(tracers.S) .> 0
    wet_mean(field) = mean(surface(field)[wet])

    Tavg       = wet_mean(T)
    pco2avg    = wet_mean(bgc.ocean_pCO₂)
    NCPavg      = wet_mean(bgc.NCP)
    co2fluxavg = mean(Array(interior(bgc.CO₂_flux, :, :, 1))[wet])
    step_time  = 1e-9 * (time_ns() - wall_time[])

    msg1 = @sprintf("time: %s, iter: %d", prettytime(sim), iteration(sim))
    msg2 = @sprintf(", extrema(To): (%.1f, %.1f) ᵒC, mean(To(z=0)): %.1f ᵒC", Tmin, Tmax, Tavg)
    msg3 = join(@sprintf(", extrema(%s): (%.3e, %.3e) mol m⁻³", name, minimum(surface(tracers[name])[wet]), maximum(surface(tracers[name])[wet]))
                for name in (:DIC, :ALK, :PO₄, :NO₃, :DOP, :POP, :PIC, :Fe))
    msg4 = @sprintf(", mean(pCO₂): %.1f ppm, mean(NCP): %.2f, mean(CO₂ flux): %.2e mol m⁻² s⁻¹", 1e6 * pco2avg, NCPavg, co2fluxavg)
    msg5 = @sprintf(", wall time: %s \n", prettytime(step_time))

    @info msg1 * msg2 * msg3 * msg4 * msg5

    wall_time[] = time_ns()

    return nothing
end

# And add it as a callback to the simulation.
add_callback!(simulation, progress, TimeInterval(5days))

# ### Output
#
# We are almost there! We need to save some output. Below we choose to save _only surface_
# fields using the `indices` keyword argument. We save all the velocity and tracer components.
# Note, that besides temperature and salinity, the CATKE vertical mixing parameterization
# also uses a prognostic turbulent kinetic energy, ``e``, to diagnose the vertical mixing length.

ocean_outputs = merge(ocean.model.tracers, ocean.model.velocities,
                      (; CO₂_flux = bgc.CO₂_flux, pCO₂ = bgc.ocean_pCO₂, pH = bgc.ocean_pH,
                         NCP = bgc.NCP))
free_surface = ocean.model.free_surface.displacement
sea_ice_outputs = merge((h = sea_ice.model.ice_thickness,
                         ℵ = sea_ice.model.ice_concentration,
                         T = sea_ice.model.ice_thermodynamics.top_surface_temperature),
                         sea_ice.model.velocities)

# Over 100 years we save two kinds of output: snapshots, and time means. The surface snapshots are saved every
# 30 days. The means are taken over each 30-day interval, sampling once a day (`stride = 16` time steps of 90 minutes).
# Time means that are partway through their window are saved in the checkpoint, so they continue correctly
# when the simulation is picked up. We do not overwrite output files when picking up.

snapshot_schedule = TimeInterval(30days)
mean_schedule     = AveragedTimeInterval(30days, stride = 16)

ocean.output_writers[:surface] = JLD2Writer(ocean.model, ocean_outputs;
                                            schedule = snapshot_schedule,
                                            filename = "ocean_one_degree_surface_fields",
                                            indices = (:, :, grid.Nz),
                                            overwrite_files = !pickup)

ocean.output_writers[:surface_means] = JLD2Writer(ocean.model, ocean_outputs;
                                                  schedule = mean_schedule,
                                                  filename = "ocean_one_degree_surface_means",
                                                  indices = (:, :, grid.Nz),
                                                  overwrite_files = !pickup)

ocean.output_writers[:free_surface] = JLD2Writer(ocean.model, (; η = free_surface);
                                                 schedule = snapshot_schedule,
                                                 filename = "ocean_one_degree_free_surface",
                                                 overwrite_files = !pickup)

sea_ice.output_writers[:surface] = JLD2Writer(sea_ice.model, sea_ice_outputs;
                                              schedule = snapshot_schedule,
                                              filename = "sea_ice_one_degree_surface_fields",
                                              overwrite_files = !pickup)

sea_ice.output_writers[:surface_means] = JLD2Writer(sea_ice.model, sea_ice_outputs;
                                                    schedule = mean_schedule,
                                                    filename = "sea_ice_one_degree_surface_means",
                                                    overwrite_files = !pickup)

# To visualize ocean sections in the latitude--depth plane, we also save the full three-dimensional
# temperature, salinity and a few biogeochemical fields. These are large, so we save them only once a year,
# together with the annual means.

section_outputs = (; T = ocean.model.tracers.T,
                     S = ocean.model.tracers.S,
                     DIC = ocean.model.tracers.DIC,
                     PO₄ = ocean.model.tracers.PO₄,
                     Fe = ocean.model.tracers.Fe,
                     NCP = bgc.NCP)

ocean.output_writers[:sections] = JLD2Writer(ocean.model, section_outputs;
                                             schedule = TimeInterval(365days),
                                             filename = "ocean_one_degree_three_dimensional_fields",
                                             overwrite_files = !pickup)

ocean.output_writers[:sections_means] = JLD2Writer(ocean.model, section_outputs;
                                                   schedule = AveragedTimeInterval(365days, stride = 16),
                                                   filename = "ocean_one_degree_three_dimensional_means",
                                                   overwrite_files = !pickup)

# ### Ready to run

# We are ready to press the big red button and run the simulation. The simulation is picked up from the
# latest checkpoint if there is one, and it writes a final checkpoint when it stops, which happens either
# at `stop_time` or at `wall_time_limit`. Writing the final checkpoint keeps the output files consistent
# with the checkpoint, so that no output is repeated when the simulation is picked up.

run!(simulation; pickup, checkpoint_at_end = true)

# The plots and movies below are made only once the full 100 years have run. If the simulation stopped at the
# wall time limit instead, resubmit the same script to continue it (the SLURM script does this). The file
# `simulation_complete` tells the SLURM script not to resubmit.

if time(simulation) < stop_time
    @info "The simulation stopped at $(prettytime(simulation)), before its stop time of $(prettytime(stop_time)). " *
          "Run this script again to pick it up from the latest checkpoint."
    exit(0)
end

touch("simulation_complete")

# ### Visualizing the biogeochemistry
#
# We load the surface fields and plot the dissolved inorganic carbon, the oceanic pCO₂, the air-sea
# CO₂ flux, which is positive for outgassing, the phosphate and dissolved iron, and NCP.

using CairoMakie

surface_series(name) = FieldTimeSeries("ocean_one_degree_surface_fields.jld2", name; backend = OnDisk())

DICo = surface_series("DIC")
pCO₂ = surface_series("pCO₂")
JCO₂ = surface_series("CO₂_flux")
PO₄  = surface_series("PO₄")
NCP   = surface_series("NCP")
Fe   = surface_series("Fe")

Nx, Ny, _ = size(grid)
wet = view(DICo.grid.immersed_boundary.bottom_height, 1:Nx, 1:Ny, 1:1) .< 0
surface_field(fts, scale, index) = (a = scale .* Array(interior(fts[index]))[:, :, 1]; a[.!wet[:, :, 1]] .= NaN; a)

# The figure is driven by the observable frame index `n`, which starts at the last saved time so that
# the snapshot shows the end of the simulation and the movie can step through all the saved times.

times = DICo.times
Nt = length(times)
n  = Observable(Nt)

# Each panel is a title, a field, a unit conversion, a colormap and an optional color range.
panels = [("Surface DIC (mol m⁻³)",                    DICo, 1,   :viridis, (1.8, 2.3)),
          ("Surface pCO₂ (ppm)",                       pCO₂, 1e6, :magma,   (250, 500)),
          ("Air-sea CO₂ flux (10⁻⁷ mol m⁻² s⁻¹)",     JCO₂, 1e7,  :balance, (-5, 5)),
          ("Surface PO₄ (mmol m⁻³)",                   PO₄,  1e3, :viridis, (0, 3)),
          ("Surface NCP",                              NCP, 1e10, :viridis, (0, 6)),
          ("Surface dissolved Fe (nmol L⁻¹)",          Fe,   1e6, :algae, (0, 1))]

fig = Figure(size = (1400, 900))

Label(fig[0, 1:4], @lift("Surface biogeochemistry at " * prettytime(times[$n])), fontsize = 20)

for (panel, (title, fts, scale, colormap, colorrange)) in enumerate(panels)
    row, col = fldmod1(panel, 2)
    ax = Axis(fig[row, 2col - 1]; title)
    field = @lift surface_field(fts, scale, $n)
    hm = heatmap!(ax, field; colormap, colorrange, nan_color = :lightgray)
    Colorbar(fig[row, 2col], hm)
    hidedecorations!(ax)
end

save("one_degree_bgc_snapshot.png", fig)
nothing #hide

# ![](one_degree_bgc_snapshot.png)

# The first saved time, at ``t = 0``, is the initial condition: the ECCO2 Darwin state after it has been
# regridded, inpainted and converted to the model units, and before the first time step. The carbon system
# diagnostics (pCO₂ and NCP) are computed from it by the initial state update.

n[] = 1
save("one_degree_bgc_initial.png", fig)
nothing #hide

# ![](one_degree_bgc_initial.png)

# And now a movie:

CairoMakie.record(fig, "one_degree_bgc_surface.mp4", 1:Nt, framerate = 8) do nn
    n[] = nn
end
nothing #hide

# ![](one_degree_bgc_surface.mp4)

# ### Zonally averaged sections
#
# Next we look at the ocean interior in the latitude--depth plane. The rows of the eORCA1 grid do not
# follow latitude circles north of about 20ᵒN, where the grid folds over the two northern poles, so we
# can't simply average along the ``x`` direction. Instead, `zonal_average` averages each depth level over
# latitude bins between 90ᵒS and 90ᵒN, weighting each wet cell by its volume.

section_series(name) = FieldTimeSeries("ocean_one_degree_three_dimensional_fields.jld2", name; backend = OnDisk())

latitude_bins = -90:1:90

weights = ZonalAverageWeights(grid; latitude_bins)

# Each section is a title, a field name, a unit conversion, a colormap and a color range.
sections = [("Temperature (ᵒC)",              "T",   1,   :thermal, (-2, 30)),
            ("Salinity (g kg⁻¹)",             "S",   1,   :haline,  (33, 36)),
            ("DIC (mol m⁻³)",                 "DIC", 1,   :viridis, (1.9, 2.4)),
            ("PO₄ (mmol m⁻³)",                "PO₄", 1e3, :viridis, (0, 3)),
            ("Dissolved Fe (nmol L⁻¹)",       "Fe",  1e6, :viridis, (0, 1)),
            ("Net Community Production (NCP)","NCP", 1e10,:algea, (0, 1))]

section_fields = [section_series(name) for (_, name, _, _, _) in sections]
section_times  = section_fields[1].times
Ns = length(section_times)

# We compute the zonal averages for every saved time once, before plotting, and keep them as arrays.
# The averaged fields live on a latitude--depth grid, from which we take the coordinates for the plot.

zonal_sections = [[scale .* Array(interior(zonal_average(fts[m]; weights), 1, :, :)) for m in 1:Ns]
                  for ((_, _, scale, _, _), fts) in zip(sections, section_fields)]

T̄ = zonal_average(section_fields[1][1]; weights)
φ = Array(φnodes(T̄.grid, Center()))
z = Array(znodes(T̄.grid, Center()))

m = Observable(Ns)

function section_figure(m; maximum_depth = 5500)
    fig = Figure(size = (1400, 1000))

    Label(fig[0, 1:4], @lift("Zonally averaged sections at " * prettytime(section_times[$m])), fontsize = 20)

    for (panel, ((title, _, _, colormap, colorrange), averages)) in enumerate(zip(sections, zonal_sections))
        row, col = fldmod1(panel, 2)
        ax = Axis(fig[row, 2col - 1]; title, xlabel = "Latitude (ᵒ)", ylabel = "z (m)",
                  limits = ((-80, 90), (-maximum_depth, 0)))
        section = @lift averages[$m]
        hm = heatmap!(ax, φ, z, section; colormap, colorrange, nan_color = :lightgray)
        Colorbar(fig[row, 2col], hm)
    end

    return fig
end

fig = section_figure(m)
save("one_degree_bgc_sections.png", fig)
nothing #hide

# ![](one_degree_bgc_sections.png)

# The upper ocean, where most of the changes happen, is clearer when we zoom into the top 1000 m.
upper_ocean_fig = section_figure(m; maximum_depth = 1000)
save("one_degree_bgc_sections_upper_ocean.png", upper_ocean_fig)
nothing #hide

# ![](one_degree_bgc_sections_upper_ocean.png)

# And a movie of the zonally averaged sections:

CairoMakie.record(fig, "one_degree_bgc_sections.mp4", 1:Ns, framerate = 4) do mm
    m[] = mm
end
nothing #hide

# ![](one_degree_bgc_sections.mp4)

# ### Basin sections
#
# Global zonal averages mix together basins with very different water masses. `basin_mask` builds a
# horizontal mask from a rough longitude--latitude outline of each basin (the grid's land mask supplies
# the coastlines), and `zonal_average` uses it to average over that basin only. Here we compare
# the Atlantic with the Indo-Pacific at the final saved time.
weights = ZonalAverageWeights(grid;
                              latitude_bins)

basins = [("Global", nothing),
          ("Atlantic", basin_mask(grid, :atlantic)),
          ("Indo-Pacific", basin_mask(grid, :indo_pacific))]

basin_sections = [[scale .* Array(interior(zonal_average(fts[Ns]; weights, mask), 1, :, :)) for (_, mask) in basins]
                  for ((_, _, scale, _, _), fts) in zip(sections, section_fields)]

fig = Figure(size = (1500, 1800))
Label(fig[0, 1:3], "Basin sections at " * prettytime(section_times[Ns]), fontsize = 20)

for (row, ((title, _, _, colormap, colorrange), averages)) in enumerate(zip(sections, basin_sections))
    for (col, ((basin, _), section)) in enumerate(zip(basins, averages))
        ax = Axis(fig[row, col]; title = basin * " " * title, xlabel = "Latitude (ᵒ)", ylabel = "z (m)",
                  limits = ((-80, 90), (-5500, 0)))
        hm = heatmap!(ax, φ, z, section; colormap, colorrange, nan_color = :lightgray)
        col == 3 && Colorbar(fig[row, 4], hm)
    end
end

save("one_degree_bgc_basin_sections.png", fig)
nothing #hide

# ![](one_degree_bgc_basin_sections.png)