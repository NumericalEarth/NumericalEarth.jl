# # Surface fluxes from prescribed ocean and atmosphere
#
# NumericalEarth uses bulk formulae to estimate the surface exchange of momentum,
# heat, and water vapor between the atmosphere and the ocean.
#
# This example demonstrates an example of the turbulent surface flux calculations performed in NumericalEarth
# using ECCO2 data for the ocean and JRA55 data for the atmosphere.
#
# For this example, we need NumericalEarth with its DataWrangling modules: ECCO2 and JRA55.
# We also need Oceananigans for the ImmersedBoundaryGrid and Field utilities, and CairoMakie to plot.

using NumericalEarth
using NumericalEarth.ECCO
using NumericalEarth.JRA55
using NumericalEarth.Oceans
using Oceananigans
using Dates
using CairoMakie

# # Computing fluxes on a global grid
#
# We start by building a one-degree global grid on ECCO's vertical levels, and find its bottom height
# with `regrid_bathymetry`.

z = NumericalEarth.DataWrangling.ECCO.ECCO_z
z = z[20:end]

grid = LatitudeLongitudeGrid(; z,
                             size = (360, 160, length(z) - 1),
                             latitude  = (-80, 80),
                             longitude = (0, 360))

bottom_height = regrid_bathymetry(grid; minimum_depth = 10, major_basins = 1)
grid = ImmersedBoundaryGrid(grid, GridFittedBottom(bottom_height))

# We visualize the bottom height using CairoMakie.

fig, ax, hm = heatmap(bottom_height)
Colorbar(fig[1, 2], hm, height = Relative(3/4), label = "Depth (m)")

save("ECCO_continents.png", fig)

# ![](ECCO_continents.png)

# Next, we construct our atmosphere and ocean.
#
# The atmosphere is prescribed, downloaded from the JRA55 dataset.
# It contains:
# - zonal wind `u`
# - meridional wind `v`
# - surface temperature `T`
# - surface relative humidity `q`
# - surface pressure `p`
# - downwelling shortwave radiation
# - downwelling longwave radiation
#
# We load in memory only the first two time indices, corresponding to January 1st
# (at 00:00 AM and 03:00 AM), by using `time_indices_in_memory = 2`.

atmosphere = JRA55PrescribedAtmosphere(; time_indices_in_memory = 2)
ocean = ocean_simulation(grid, closure=nothing)

# Now that we have an atmosphere and ocean, we `set!` the ocean temperature and salinity
# to the ECCO2 data by first creating T, S metadata objects,

ecco_set = MetadataSet(:temperature, :salinity;
                       dataset = ECCO4Monthly(),
                       date    = DateTime(1993, 1, 1))

# Note that if a date is not provided to `Metadata`, then the default Jan 1st, 1992 is used.
# To copy the ECCO state into `ocean.model`, we use `set!`,

set!(ocean.model, ecco_set)

# Finally, we construct a coupled model, which will compute fluxes during construction.
# We omit `sea_ice` so the model is ocean-only.

coupled_model = EarthSystemModel((; atmosphere, ocean))

# Now that the surface fluxes are computed, we can extract and visualize them.
# The turbulent fluxes are stored in `coupled_model.interfaces.atmosphere_ocean.state`.

fluxes = coupled_model.interfaces.atmosphere_ocean.state
λ, φ, z = nodes(fluxes.sensible_heat)

fig = Figure(size = (800, 800), fontsize = 15)

ax = Axis(fig[1, 1], title = "Sensible heat flux (W m⁻²)", ylabel = "Latitude")
heatmap!(ax, λ, φ, interior(fluxes.sensible_heat, :, :, 1); colormap = :bwr)

ax = Axis(fig[1, 2], title = "Latent heat flux (W m⁻²)")
heatmap!(ax, λ, φ, interior(fluxes.latent_heat, :, :, 1); colormap = :bwr)

ax = Axis(fig[2, 1], title = "Zonal wind stress (N m)", ylabel = "Latitude")
heatmap!(ax, λ, φ, interior(fluxes.x_wind_stress, :, :, 1); colormap = :bwr)

ax = Axis(fig[2, 2], title = "Meridional wind stress (N m)", xlabel = "Longitude")
heatmap!(ax, λ, φ, interior(fluxes.y_wind_stress, :, :, 1); colormap = :bwr)

ax = Axis(fig[3, 1], title = "Water vapor flux (kg m⁻² s⁻¹)", xlabel = "Longitude", ylabel = "Latitude")
heatmap!(ax, λ, φ, interior(fluxes.water_vapor, :, :, 1); colormap = :bwr)

save("surface_fluxes.png", fig)

# ![](surface_fluxes.png)
