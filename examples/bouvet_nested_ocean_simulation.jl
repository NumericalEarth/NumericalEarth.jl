# # [Nested regional ocean near Bouvet Island](@id bouvet-nested-ocean)
#
# This example nests a regional ocean around Bouvet Island, from 5ᵒW to 20ᵒE and from 57ᵒS to 50ᵒS at 1/8ᵒ resolution,
# in the GLORYS daily reanalysis, as described in [Nested regional ocean](@ref nested-ocean), and forces it with ERA5.
#
# For this example, we need Oceananigans, NumericalEarth, CopernicusMarine (for GLORYS), CopernicusClimateDataStore
# (for ERA5), CUDA, and CairoMakie to visualize the simulation.

using NumericalEarth
using NumericalEarth.DataWrangling.IBCSO: IBCSOv2
using Oceananigans
using Oceananigans.Units
using CopernicusMarine
using CopernicusClimateDataStore
using Dates
using Printf
using CUDA

# ### Grid and bathymetry
#
# We use a z★ vertical coordinate, which lets the cells stretch with the free surface.

arch = GPU()

λ₁, λ₂ = -5, 20
φ₁, φ₂ = -57, -50

Nx = 8 * (λ₂ - λ₁)
Ny = 8 * (φ₂ - φ₁)
Nz = 40

depth = 5300meters
z = ExponentialDiscretization(Nz, -depth, 0; scale = depth/4, mutable = true)

underlying_grid = LatitudeLongitudeGrid(arch;
                                        size = (Nx, Ny, Nz),
                                        halo = (7, 7, 7),
                                        z,
                                        longitude = (λ₁, λ₂),
                                        latitude = (φ₁, φ₂),
                                        topology = (Open, Open, Bounded))

# The bathymetry comes from IBCSO v2, the International Bathymetric Chart of the Southern Ocean, which covers everything
# south of 50ᵒS. Partial cells represent the seafloor more faithfully than full cells on the steep flanks of the
# Southwest Indian and Mid-Atlantic ridges, and the active cells map skips the cells under the seafloor.

bottom_height = regrid_bathymetry(underlying_grid;
                                  dataset = IBCSOv2(),
                                  minimum_depth = 5,
                                  interpolation_passes = 5,
                                  major_basins = 3)

grid = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(bottom_height; minimum_fractional_cell_height = 0.2);
                            active_cells_map = true)

# ### The nested ocean
#
# We nest in GLORYS over the first half of January 2000.

dates = (DateTime(2000, 1, 1), DateTime(2000, 1, 16))

ocean = nested_ocean_simulation(grid, GLORYSDaily(); dates)

# The simulation's model is a `NestedModel`, whose child is the regional `HydrostaticFreeSurfaceModel` on the bathymetry
# blended toward GLORYS' own at the open sides.

child = ocean.model.child.model

# ### Atmosphere and coupled model
#
# ERA5 hourly single-level fields over the domain force the ocean through bulk formulae.

region = BoundingBox(grid; padding = 1)
start_date, end_date = dates

atmosphere = ERA5PrescribedAtmosphere(arch; start_date, end_date, region)
radiation  = ERA5PrescribedRadiation(arch;  start_date, end_date, region)

# The nested ocean simulation goes into an `OceanOnlyModel` like any other ocean simulation.

coupled_model = OceanOnlyModel(ocean; atmosphere, radiation)
simulation = Simulation(coupled_model; Δt = 10minutes, stop_time = 15days)

# We add a callback to print a message about how the simulation is going.

wall_time = Ref(time_ns())

function progress(sim)
    u, v, w = child.velocities
    T = child.tracers.T
    maximum_speeds = (maximum(abs, u), maximum(abs, v), maximum(abs, w))

    step_time = 1e-9 * (time_ns() - wall_time[])

    message = @sprintf("time: %s, iter: %d", prettytime(sim), iteration(sim))
    message *= @sprintf(", max|u|: (%.1e, %.1e, %.1e) m s⁻¹", maximum_speeds...)
    message *= @sprintf(", extrema(T): (%.1f, %.1f) ᵒC", minimum(T), maximum(T))
    message *= @sprintf(", wall time: %s", prettytime(step_time))

    @info message

    wall_time[] = time_ns()

    return nothing
end

add_callback!(simulation, progress, TimeInterval(1days))

# ### Output
#
# We save the surface velocities, temperature and salinity every 6 hours. The free surface lives on its own level above
# the top cell, so it gets a writer of its own.

outputs = (; u = child.velocities.u, v = child.velocities.v,
             T = child.tracers.T, S = child.tracers.S)

ocean.output_writers[:surface_fields] = JLD2Writer(child, outputs;
                                                   schedule = TimeInterval(6hours),
                                                   filename = "bouvet_nested_surface_fields",
                                                   indices = (:, :, Nz),
                                                   overwrite_files = true)

ocean.output_writers[:free_surface] = JLD2Writer(child, (; η = child.free_surface.displacement);
                                                 schedule = TimeInterval(6hours),
                                                 filename = "bouvet_nested_free_surface",
                                                 overwrite_files = true)

# ### Ready to run

run!(simulation)

# ### A movie
#
# We load the surface fields and plot the surface speed, the temperature and the free surface at the end of the run,
# with color ranges that span that last snapshot.

using CairoMakie

u = FieldTimeSeries("bouvet_nested_surface_fields.jld2", "u"; backend = OnDisk())
v = FieldTimeSeries("bouvet_nested_surface_fields.jld2", "v"; backend = OnDisk())
T = FieldTimeSeries("bouvet_nested_surface_fields.jld2", "T"; backend = OnDisk())
η = FieldTimeSeries("bouvet_nested_free_surface.jld2", "η"; backend = OnDisk())

times = T.times
Nt = length(times)
n = Observable(Nt)

speed = @lift sqrt(u[$n]^2 + v[$n]^2)
temperature = @lift T[$n]
sea_surface_height = @lift η[$n]

fig = Figure(size = (1000, 900))

axs = Axis(fig[1, 1], xlabel = "Longitude (ᵒ)", ylabel = "Latitude (ᵒ)")
axT = Axis(fig[2, 1], xlabel = "Longitude (ᵒ)", ylabel = "Latitude (ᵒ)")
axη = Axis(fig[3, 1], xlabel = "Longitude (ᵒ)", ylabel = "Latitude (ᵒ)")

hms = heatmap!(axs, speed; colorrange = (0, maximum(speed[])), colormap = :deep, nan_color = :lightgray)
hmT = heatmap!(axT, temperature; colorrange = extrema(T[Nt]), colormap = :magma, nan_color = :lightgray)
hmη = heatmap!(axη, sea_surface_height; colorrange = extrema(η[Nt]), colormap = :balance, nan_color = :lightgray)

Colorbar(fig[1, 2], hms, label = "Surface speed (m s⁻¹)")
Colorbar(fig[2, 2], hmT, label = "Surface temperature (ᵒC)")
Colorbar(fig[3, 2], hmη, label = "Free surface (m)")

title = @lift string("Nested in GLORYS, ", prettytime(times[$n]))
Label(fig[0, :], title, fontsize = 18)

fig

# The movie runs through every snapshot.

CairoMakie.record(fig, "bouvet_nested_surface.mp4", 1:Nt, framerate = 8) do frame
    n[] = frame
end
nothing #hide

# ![](bouvet_nested_surface.mp4)
