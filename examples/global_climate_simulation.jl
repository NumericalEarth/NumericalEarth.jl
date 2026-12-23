# # Global climate simulation
#
# This example configures a global ocean--sea ice simulation at 1ᵒ horizontal resolution with
# realistic bathymetry and a few closures including the "Gent-McWilliams" `IsopycnalSkewSymmetricDiffusivity`.
# The atmosphere is represented by a 4-layer [SpeedyWeather](https://github.com/SpeedyWeather/SpeedyWeather.jl)
# simulation on the T63 spectral grid (this grid has approximately 1.875ᵒ resolution).
#
# The atmosphere is initialized with the [jablonowski2006baroclinic](@citet) initial conditions,
# which consist of a zonal wind centered at mid-latitudes and higher altitudes and a temperature
# profile that is baroclinically unstable. The surface pressure is adjusted by topography for
# approximately globally constant mean-sea level pressure. The initial specific humidity is
# calculated from temperature for a constant relative humidity everywhere.
# The ocean and sea ice are initialized by ocean temperature, salinity, sea ice concentration,
# and sea ice thickness from the ECCO state estimate.
#
# For this example, we need `Oceananigans.HydrostaticFreeSurfaceModel` (the ocean), `ClimaSeaIce.SeaIceModel` (the sea ice),
# `SpeedyWeather.PrimitiveWetModel` (the atmosphere) and a `Terrarium.LandModel` (the land). All these are coupled and
# orchestrated by the `NumericalEarth.EarthSystemModel` (the coupled system).
#
# The ConservativeRegridding.jl package is used to regrid fields between the atmosphere, the land and the ocean--sea ice
# components. All the components run on a CUDA-enabled GPU.

using Oceananigans, SpeedyWeather, Terrarium, NumericalEarth, ConservativeRegridding
using CUDA
using CopernicusClimateDataStore # activates the ERA5 downloads
using NCDatasets, CairoMakie
using Oceananigans.Units
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Grids: φnode
using Printf, Statistics, Dates

# ## Ocean and sea-ice model configuration
# The ocean and sea-ice are a simplified versions of the [one-degree ocean-sea ice example](@ref one-degree-ocean-seaice).
#
# The first step is to create the grid with realistic bathymetry.

Nx = 360
Ny = 180
Nz = 60
z = ExponentialDiscretization(Nz, -6000, 0; mutable=true)
grid = TripolarGrid(Oceananigans.GPU(); size=(Nx, Ny, Nz), z, halo=(5, 5, 4))
nothing #hide

# We regrid the bathymetry.

bottom_height = regrid_bathymetry(grid; minimum_depth=10, major_basins=2, interpolation_passes=10)
grid = ImmersedBoundaryGrid(grid, GridFittedBottom(bottom_height); active_cells_map=true)
nothing #hide

# Now we can specify the numerical details and the closures for the ocean simulation.
# We use a biharmonic horizontal viscosity with a timescale of 15 days and set a
# background vertical diffusivity following [Henyey1986](@citet).

momentum_advection = WENOVectorInvariant(order=5)
tracer_advection   = WENO(order=5)
free_surface       = SplitExplicitFreeSurface(grid; substeps=70)
catke_closure      = NumericalEarth.Oceans.default_ocean_closure()
eddy_closure       = Oceananigans.TurbulenceClosures.IsopycnalSkewSymmetricDiffusivity(κ_skew=500, κ_symmetric=200)

@inline νhb(i, j, k, grid, timescale) = Oceananigans.Operators.Azᶜᶜᶜ(i, j, k, grid)^2 / timescale
ν = Oceananigans.Field{Center, Center, Center}(grid)
Oceananigans.set!(ν, KernelFunctionOperation{Center, Center, Center}(νhb, grid, 15days))
horizontal_viscosity = HorizontalScalarBiharmonicDiffusivity(; ν)

νz = 1e-5
## κz(φ) = max(2e-6, 3e-5 * |sin(φ)|)
@inline henyey_diffusivity(i, j, k, grid) = max(2e-6, 3e-5 * abs(sind(φnode(i, j, k, grid, Center(), Center(), Center()))))
κz = Oceananigans.Field{Center, Center, Center}(grid)
Oceananigans.set!(κz, KernelFunctionOperation{Center, Center, Center}(henyey_diffusivity, grid))
vertical_diffusivity = VerticalScalarDiffusivity(ν=νz, κ=κz)

closures = (catke_closure, eddy_closure, horizontal_viscosity, vertical_diffusivity)
nothing #hide

# The ocean simulation, complete with initial conditions for temperature and salinity from ECCO on Jan 1st, 1992.

ocean = ocean_simulation(grid;
                         momentum_advection,
                         tracer_advection,
                         free_surface,
                         closure = closures)

ecco_set = MetadataSet(:temperature, :salinity,
                       :sea_ice_thickness, :sea_ice_concentration;
                       dataset = ECCO4Monthly(),
                       date = DateTime(1992, 1, 1))
Oceananigans.set!(ocean.model, ecco_set)   # T, S

# The sea-ice simulation, complete with initial conditions for sea-ice thickness and sea-ice concentration from ECCO.

sea_ice = sea_ice_simulation(grid, ocean; advection=WENO(order=5))

Oceananigans.set!(sea_ice.model, ecco_set)   # h, ℵ

# ## Atmosphere model configuration
# The atmosphere is provided by SpeedyWeather.jl. Here, we configure a T63L4 model with a 3-hour output interval.
# The `atmosphere_simulation` function takes care of building an atmosphere model with appropriate
# hooks so that NumericalEarth can compute inter-component fluxes.
nlayers = 4
output_interval = 3hours
stop_time = 30days
spectral_grid = SpeedyWeather.SpectralGrid(; NF=Float64, truncation=64, nlayers, Grid=FullClenshawGrid, architecture=SpeedyWeather.GPU())
time_stepping = SpeedyWeather.Leapfrog(spectral_grid; Δt_at_T32=Minute(40)) # gives Δt = 20 min at truncation=64
atmosphere = atmosphere_simulation(spectral_grid; output_interval, time_stepping, stop_time)
atmosphere.model.feedback.verbose = false  # disable SpeedyWeather's progress bar in favor of the callback defined below
nothing #hide

# The atmosphere model already includes some initial conditions as described above:

atmosphere.model.initial_conditions

# ## Land model configuration
# The atmosphere feels only the surface fluxes NumericalEarth computes, so a surface lies under every atmosphere cell.
# A Terrarium land on the atmosphere's rings covers the globe: the coupled model gives it the share of each cell that the
# ocean leaves. Its soil starts half saturated, in a quasi-steady thermal state below the ERA5 skin temperature of
# January 1st, 1992, the date of the ECCO initial state of the ocean and the sea ice.

land_grid = ColumnRingGrid(Oceananigans.GPU(), Float64, ExponentialSpacing(N = 10), spectral_grid.grid)

surface_temperature = zeros(land_grid.rings)
Oceananigans.set!(surface_temperature, Metadatum(:skin_temperature; dataset = ERA5HourlySingleLevel(), date = DateTime(1992, 1, 1)))
surface_temperature.data .-= 273.15

inputs      = InputSources(InputSource(land_grid, surface_temperature; name = :initial_surface_temperature, domain = Terrarium.Ground(), units = u"°C"))
initializer = SoilInitializer(Float64; energy = QuasiThermalSteadyState(Float64; Qgeo = 0.05), hydrology = DefaultInitializer(Float64))
land        = land_simulation(land_grid; vegetation = nothing, initializer, inputs, initializers = (; saturation_water_ice = 0.5))
nothing #hide

# ## The coupled model
# We are now ready to blend everything together.
# Here we set the timestep to be the same across all models.

Δt = convert(eltype(grid), atmosphere.model.time_stepping.Δt)
nothing #hide

# We build the complete coupled `earth_model` and the coupled simulation.
# NumericalEarth computes the turbulent (sensible heat, water vapor) and radiative fluxes
# using its own bulk-formula machinery and writes them back to Speedy.
# Speedy presents its own downwelling radiation and gives the ocean, the sea ice and the land
# their albedo and emissivity.

earth_model = EarthSystemModel((; atmosphere, land, sea_ice, ocean))

# ## Building and running the simulation
#
# We are ready to build and run the coupled simulation.
# But before we do, we add callbacks to write outputs to disk every 3 hours.

earth = Oceananigans.Simulation(earth_model; Δt, stop_time)
Oceananigans.Diagnostics.erroring_NaNChecker!(earth) #hide
outputs = merge(ocean.model.velocities, ocean.model.tracers)
sea_ice_fields = merge(sea_ice.model.velocities, sea_ice.model.dynamics.auxiliaries.fields,
                       (; h=sea_ice.model.ice_thickness, ℵ=sea_ice.model.ice_concentration))

ocean.output_writers[:free_surf] = JLD2Writer(ocean.model, (; η=ocean.model.free_surface.displacement);
                                              overwrite_files=true,
                                              schedule=TimeInterval(output_interval),
                                              filename="ocean_free_surface.jld2")

ocean.output_writers[:surface] = JLD2Writer(ocean.model, outputs;
                                            overwrite_files=true,
                                            schedule=TimeInterval(output_interval),
                                            filename="ocean_surface_fields.jld2",
                                            indices=(:, :, grid.Nz))

sea_ice.output_writers[:fields] = JLD2Writer(sea_ice.model, sea_ice_fields;
                                             overwrite_files=true,
                                             schedule=TimeInterval(output_interval),
                                             filename="sea_ice_fields.jld2")

earth.output_writers[:land] = JLD2Writer(earth.model, (; T=land.model.state.temperature);
                                         indices=(:, :, size(land.model.state.temperature, 3)),
                                         overwrite_files=true,
                                         schedule=TimeInterval(output_interval),
                                         filename="land_temperature.jld2")

# The fluxes the ocean and the sea ice receive from the interfaces, on their own grid.

𝒬ᵀᵃᵒ = earth.model.exchanger.boundaries.ocean.atmosphere_ocean.sensible_heat
𝒬ᵛᵃᵒ = earth.model.exchanger.boundaries.ocean.atmosphere_ocean.latent_heat
τˣᵃᵒ = earth.model.exchanger.boundaries.ocean.atmosphere_ocean.x_wind_stress
τʸᵃᵒ = earth.model.exchanger.boundaries.ocean.atmosphere_ocean.y_wind_stress
𝒬ᵀᵃⁱ = earth.model.exchanger.boundaries.sea_ice.atmosphere_sea_ice.sensible_heat
𝒬ᵛᵃⁱ = earth.model.exchanger.boundaries.sea_ice.atmosphere_sea_ice.latent_heat
τˣᵃⁱ = earth.model.exchanger.boundaries.sea_ice.atmosphere_sea_ice.x_wind_stress
τʸᵃⁱ = earth.model.exchanger.boundaries.sea_ice.atmosphere_sea_ice.y_wind_stress
𝒬ⁱᵒ  = sea_ice.model.external_heat_fluxes.bottom
Jˢⁱᵒ  = earth.model.exchanger.boundaries.ocean.sea_ice_ocean.salt
fluxes = (; 𝒬ᵀᵃᵒ, 𝒬ᵛᵃᵒ, τˣᵃᵒ, τʸᵃᵒ, 𝒬ᵀᵃⁱ, 𝒬ᵛᵃⁱ, τˣᵃⁱ, τʸᵃⁱ, 𝒬ⁱᵒ, Jˢⁱᵒ)

ocean.output_writers[:fluxes] = JLD2Writer(earth.model.components.ocean.model, fluxes;
                                           overwrite_files=true,
                                           schedule=TimeInterval(output_interval),
                                           filename="intercomponent_fluxes.jld2")

# We also add a callback function that prints out a helpful progress message while the simulation runs.

wall_time = Ref(time_ns())
model_time = Ref(0.0)

function progress(sim)
    atmos = sim.model.components.atmosphere
    ocean = sim.model.components.ocean

    ua, va     = atmos.variables.dynamics.u_mean_grid, atmos.variables.dynamics.v_mean_grid
    uo, vo, wo = ocean.model.velocities

    ## RingGrids only defines the one-argument `maximum`, so `abs` must be broadcast first to stay on the GPU
    uamax = (maximum(abs.(ua)), maximum(abs.(va)))
    uomax = (maximum(abs, uo), maximum(abs, vo), maximum(abs, wo))

    step_time = 1e-9 * (time_ns() - wall_time[])
    sypd = (time(sim) - model_time[]) / step_time / 365

    msg1 = @sprintf("time: %s, iter: %d", prettytime(sim), iteration(sim))
    msg2 = @sprintf(", max|ua|: (%.1e, %.1e) m s⁻¹", uamax...)
    msg3 = @sprintf(", max|uo|: (%.1e, %.1e, %.1e) m s⁻¹", uomax...)
    msg4 = @sprintf(", wall time: %s", prettytime(step_time))
    msg5 = @sprintf(", SYPD: %.3f \n", sypd)

    @info msg1 * msg2 * msg3 * msg4 * msg5

    wall_time[] = time_ns()
    model_time[] = time(sim)

     return nothing
end

add_callback!(earth, progress, TimeInterval(2days))

# Let's run the coupled model!

Oceananigans.run!(earth)

# ## Visualizing the results
# We can visualize some of the results. Here, we plot the surface speeds in the atmosphere, ocean, and sea-ice
# as well as the 2-meter temperature in the atmosphere, the sea surface temperature, the land temperature, and the sensible
# and latent heat fluxes at the atmosphere-ocean interface. SpeedyWeather outputs are stored in a NetCDF file located in the
# `run_0001` folder, while ocean, sea-ice and land outputs are stored in JLD2 files that can be read by Oceananigans.jl using
# the `FieldTimeSeries` type.

SWO = Dataset("run_0001/output.nc")

Ta = reverse(SWO["temp"][:, :, nlayers, :], dims=2)
ua = reverse(SWO["u"][:, :, nlayers, :],    dims=2)
va = reverse(SWO["v"][:, :, nlayers, :],    dims=2)
sp = sqrt.(ua.^2 + va.^2)

SST = FieldTimeSeries("ocean_surface_fields.jld2", "T")
SSU = FieldTimeSeries("ocean_surface_fields.jld2", "u")
SSV = FieldTimeSeries("ocean_surface_fields.jld2", "v")

SIU = FieldTimeSeries("sea_ice_fields.jld2", "u")
SIV = FieldTimeSeries("sea_ice_fields.jld2", "v")
SIA = FieldTimeSeries("sea_ice_fields.jld2", "ℵ")

LT = FieldTimeSeries("land_temperature.jld2", "T")

𝒬ᵀᵃᵒ = FieldTimeSeries("intercomponent_fluxes.jld2", "𝒬ᵀᵃᵒ")
𝒬ᵛᵃᵒ = FieldTimeSeries("intercomponent_fluxes.jld2", "𝒬ᵛᵃᵒ")

Nt = min(length(sp[1, 1, :]), length(𝒬ᵀᵃᵒ))
times = 𝒬ᵀᵃᵒ.times

uotmp = Oceananigans.Field{Face, Center, Nothing}(SST.grid)
votmp = Oceananigans.Field{Center, Face, Nothing}(SST.grid)

uitmp = Oceananigans.Field{Face,   Center, Nothing}(SST.grid)
vitmp = Oceananigans.Field{Center, Face,   Nothing}(SST.grid)
atmp  = Oceananigans.Field{Center, Center, Nothing}(SST.grid)

sotmp = Oceananigans.Field(sqrt(uotmp^2 + votmp^2))
sitmp = Oceananigans.Field(sqrt(uitmp^2 + vitmp^2) * atmp)

iter = Observable(1)

san = @lift sp[:, :, $iter]
son  = @lift begin
    parent(uotmp) .= parent(SSU[$iter])
    parent(votmp) .= parent(SSV[$iter])
    Oceananigans.compute!(sotmp)
    Oceananigans.interior(sotmp, :, :, 1)
end
ssn  = @lift begin
    Oceananigans.set!(uitmp, SIU[$iter])
    Oceananigans.set!(vitmp, SIV[$iter])
    Oceananigans.set!(atmp,  SIA[$iter])
    Oceananigans.compute!(sitmp)
    Oceananigans.interior(sitmp, :, :, 1)
end

fig = Figure(size = (666, 1000))

ax1 = Axis(fig[1, 1], title = "Surface speed, atmosphere")
ax2 = Axis(fig[2, 1], title = "Surface speed, ocean")
ax3 = Axis(fig[3, 1], title = "Surface speed, sea-ice")

hm1 = heatmap!(ax1, san; colormap = :deep,  nan_color=:lightgray, colorrange = (0, 35))
hm2 = heatmap!(ax2, son; colormap = :magma, nan_color=:lightgray, colorrange = (0, 0.6))
hm3 = heatmap!(ax3, ssn; colormap = :ice,   nan_color=:lightgray, colorrange = (0, 0.6))

Colorbar(fig[1, 2], hm1, label="(m s⁻¹)")
Colorbar(fig[2, 2], hm2, label="(m s⁻¹)")
Colorbar(fig[3, 2], hm3, label="(m s⁻¹)")

for ax in (ax1, ax2, ax3)
    hidedecorations!(ax)
end

title = @lift string(prettytime(times[$iter] - times[1]))
Label(fig[0, :], title, fontsize=18)

CairoMakie.record(fig, "surface_speeds.mp4", 1:Nt, framerate=8) do i
    iter[] = i
end
nothing #hide

# ![](surface_speeds.mp4)

# The land's top soil temperature, saved on its columns, is drawn on its rings where SpeedyWeather's land-sea mask
# is mostly land.

land_rings    = SpeedyWeather.on_architecture(SpeedyWeather.CPU(), land_grid.rings)
land_sea_mask = SpeedyWeather.EarthLandSeaMask(spectral_grid)
SpeedyWeather.load_mask!(land_sea_mask)
is_land = reverse(Matrix(SpeedyWeather.on_architecture(SpeedyWeather.CPU(), land_sea_mask.land_fraction)) .> 1/2, dims=2)

Tan = @lift Ta[:, :, $iter]
Ton = @lift interior(SST[$iter], :, :, 1)
Tln = @lift ifelse.(is_land, reverse(Matrix(RingGrids.Field(vec(interior(LT[$iter])), land_rings)), dims=2), NaN)
𝒬ᵀn = @lift interior(𝒬ᵀᵃᵒ[$iter], :, :, 1)
𝒬ᵛn = @lift interior(𝒬ᵛᵃᵒ[$iter], :, :, 1)

fig = Figure(size = (700, 1750))

ax1 = Axis(fig[1, 1], title = "2m Temperature, atmosphere")
ax2 = Axis(fig[2, 1], title = "Sea Surface Temperature")
ax3 = Axis(fig[3, 1], title = "Land Temperature")
ax4 = Axis(fig[4, 1], title = "Sensible heat flux")
ax5 = Axis(fig[5, 1], title = "Latent heat flux")

hm1 = heatmap!(ax1, Tan; colormap = :plasma, nan_color=:lightgray, colorrange = (-45, 30))
hm2 = heatmap!(ax2, Ton; colormap = :plasma, nan_color=:lightgray, colorrange = (-2, 32))
hm3 = heatmap!(ax3, Tln; colormap = :plasma, nan_color=:lightgray, colorrange = (-45, 30))
hm4 = heatmap!(ax4, 𝒬ᵀn; colormap = :balance, colorrange = (-200, 200),  nan_color=:lightgray)
hm5 = heatmap!(ax5, 𝒬ᵛn; colormap = :balance, colorrange = (-200, 200),  nan_color=:lightgray)

Colorbar(fig[1, 2], hm1, label="(ᵒC)")
Colorbar(fig[2, 2], hm2, label="(ᵒC)")
Colorbar(fig[3, 2], hm3, label="(ᵒC)")
Colorbar(fig[4, 2], hm4, label="(W/m²)")
Colorbar(fig[5, 2], hm5, label="(W/m²)")

for ax in (ax1, ax2, ax3, ax4, ax5)
    hidedecorations!(ax)
end

title = @lift string(prettytime(times[$iter] - times[1]))
Label(fig[0, :], title, fontsize=18)

CairoMakie.record(fig, "surface_temperature_and_heat_flux.mp4", 1:Nt, framerate=8) do i
    iter[] = i
end
nothing #hide

# ![](surface_temperature_and_heat_flux.mp4)
