# # Implementing a Slab Ocean Component
#
# This tutorial demonstrates how to implement a new ocean component for `EarthSystemModel`: a **slab ocean model**.
# A slab ocean represents the ocean as a single well-mixed layer with a fixed depth, making it computationally efficient
# while still capturing the essential thermodynamic coupling between the ocean, atmosphere, and sea ice.
# This approach is commonly used in climate sensitivity studies and is detailed by [Garuba2024Slab](@citet).
#
# ## Overview
#
# A slab ocean model simplifies the full 3D ocean by:
# - Representing the ocean as a single temperature (and optionally salinity) per horizontal grid point
# - Using a fixed "slab depth" that determines the heat capacity
# - Evolving temperature based on net heat fluxes from the atmosphere and sea ice
# - Having no ocean dynamics (no velocities)
#
# To integrate a slab ocean into `EarthSystemModel`, we extend the three functions of the component contract of
# NumericalEarth's `EarthSystemModels.jl` module, the constants the coupler reads, and Oceananigans' `time_step!`:
#
# 1. `surface_state`: what the slab ocean presents to the interfaces and the other components, by name
# 2. `boundaries`: what it receives, by origin (an interface or another component)
# 3. `apply_boundaries!`: how it applies what it receives to its own storage
# 4. `reference_density` and `heat_capacity`: the constants of the ocean component
# 5. `time_step!`: advances the component forward in time
#
# ## Define the Slab Ocean Type
#
# First, we define a struct to hold the slab ocean state and its constructor. We also define a summary and show method for the slab ocean type.

using Oceananigans, Base

struct SlabOcean{G, C, T, F}
    grid :: G
    clock :: C
    temperature :: T
    temperature_flux :: F
end

function SlabOcean(grid; clock =  Clock(time=0))
    temperature = CenterField(grid)
    temperature_flux = CenterField(grid)
    return SlabOcean(grid, clock, temperature, temperature_flux)
end

Base.summary(slab_ocean::SlabOcean) = "SlabOcean with Depth=$(slab_ocean.grid.Lz)"
Base.show(io::IO, slab_ocean::SlabOcean) = print(io, Base.summary(slab_ocean))

# ## What the slab ocean presents
#
# `surface_state` returns, by name, the fields the interfaces read from the slab ocean and its constants. The slab ocean
# lies on the exchange grid, so its fields are read in place: its temperature, a constant salinity and no velocity.
# Its `ComponentExchanger` holds what it presents, with no regridder.

using NumericalEarth.EarthSystemModels
using NumericalEarth.EarthSystemModels: DegreesKelvin, default_latent_heat_of_fusion
using NumericalEarth.EarthSystemModels.InterfaceComputations
using Oceananigans.Fields: ConstantField, ZeroField

EarthSystemModels.reference_density(::SlabOcean) = 1025.0
EarthSystemModels.heat_capacity(::SlabOcean) = 3990.0

EarthSystemModels.surface_state(slab_ocean::SlabOcean) = (temperature              = slab_ocean.temperature,
                                                          conservative_temperature = slab_ocean.temperature,
                                                          salinity                 = ConstantField(35.0),
                                                          x_velocity               = ZeroField(),
                                                          y_velocity               = ZeroField(),
                                                          reference_density        = EarthSystemModels.reference_density(slab_ocean),
                                                          heat_capacity            = EarthSystemModels.heat_capacity(slab_ocean),
                                                          latent_heat_of_fusion    = default_latent_heat_of_fusion,
                                                          temperature_units        = DegreesKelvin())

InterfaceComputations.ComponentExchanger(slab_ocean::SlabOcean, exchange_grid) =
    InterfaceComputations.ComponentExchanger(EarthSystemModels.surface_state(slab_ocean), nothing)

# ## What the slab ocean receives
#
# `boundaries` names what the slab ocean receives: the ocean's declaration, the fluxes of the atmosphere and the sea ice
# above it, the atmosphere's precipitation, the sea ice's concentration and the land's runoff. `apply_boundaries!`
# assembles them into its storage with the ocean's assembly kernel of the Oceans.jl module. `net_fluxes` returns that
# storage: the temperature flux the slab ocean steps with, and `nothing` for the momentum, salinity and freshwater
# fluxes, which it does not have.

using NumericalEarth.Oceans

InterfaceComputations.net_fluxes(slab_ocean::SlabOcean) =
    (T = slab_ocean.temperature_flux, S = nothing, u = nothing, v = nothing, η = nothing, freshwater_heat_content = nothing,
     u_coefficient = nothing, v_coefficient = nothing)

EarthSystemModels.boundaries(::SlabOcean) = Oceans.ocean_boundaries

EarthSystemModels.apply_boundaries!(slab_ocean::SlabOcean, boundaries::NamedTuple) =
    Oceans.update_net_ocean_fluxes!(InterfaceComputations.net_fluxes(slab_ocean),
                                    boundaries,
                                    slab_ocean.grid,
                                    slab_ocean.temperature,
                                    Oceans.ocean_properties(slab_ocean, eltype(slab_ocean.grid)))

# ## Extend the TimeSteppers.jl module
#
# The `time_step!` method is called by the coupled model to advance the component forward in time.
# For a slab ocean, this method advances temperature through the computed flux. Note the convention
# that the fluxes are positive when they are leaving the ocean component (cooling the ocean).

using Oceananigans.TimeSteppers: tick!

function Oceananigans.TimeSteppers.time_step!(slab_ocean::SlabOcean, Δt)
    tick!(slab_ocean.clock, Δt)
    parent(slab_ocean.temperature) .-= parent(slab_ocean.temperature_flux) .* Δt ./ slab_ocean.grid.Lz
    return nothing
end

# ## Complete Example: Coupling Slab Ocean with JRA55 and Sea Ice
#
# Here's a complete example showing how to use the slab ocean in a coupled simulation.
# We use the JRA55 reanalysis for the atmosphere and the ECCO4Monthly dataset to initialize our slab ocean.
# We also initialize the sea ice with climatological data and see how the sea ice evolves.

using CUDA
using NumericalEarth
using Oceananigans
using Oceananigans.Units
using Dates

arch = GPU()
grid = TripolarGrid(arch, size=(720, 720, 1), z=(-50, 0))
bottom_height = regrid_bathymetry(grid; minimum_depth=15, major_basins=1, interpolation_passes=10)
grid = ImmersedBoundaryGrid(grid, GridFittedBottom(bottom_height); active_cells_map=true)

slab_ocean = SlabOcean(grid)
set!(slab_ocean.temperature, Metadatum(:temperature, dataset=ECCO4Monthly()))

atmosphere = NumericalEarth.JRA55PrescribedAtmosphere(arch)

sea_ice = NumericalEarth.sea_ice_simulation(grid, slab_ocean, advection=WENO(order=7))
set!(sea_ice.model, h=Metadatum(:sea_ice_thickness,     dataset=ECCO4Monthly()),
                    ℵ=Metadatum(:sea_ice_concentration, dataset=ECCO4Monthly()))

interfaces = ComponentInterfaces(atmosphere, slab_ocean, sea_ice; exchange_grid=grid)
coupled_model = NumericalEarth.EarthSystemModel(; atmosphere, sea_ice, ocean=slab_ocean, interfaces)

simulation = Simulation(coupled_model, Δt=60minutes, stop_time=120days)
run!(simulation)

# And now visualize.

using CairoMakie

Oceananigans.ImmersedBoundaries.mask_immersed_field!(slab_ocean.temperature, NaN)
Oceananigans.ImmersedBoundaries.mask_immersed_field!(sea_ice.model.ice_thickness, NaN)
Oceananigans.ImmersedBoundaries.mask_immersed_field!(sea_ice.model.ice_concentration, NaN)

fig = Figure(size = (800, 1000), fontsize = 16)
axT = Axis(fig[1, 1], title="Slab Ocean Temperature")
axh = Axis(fig[2, 1], title="Sea Ice Thickness")
axℵ = Axis(fig[3, 1], title="Sea Ice Concentration")

heatmap!(axT, Array(interior(slab_ocean.temperature, :, :, 1)),          colormap=:thermal)
heatmap!(axh, Array(interior(sea_ice.model.ice_thickness, :, :, 1)),     colormap=:ice)
heatmap!(axℵ, Array(interior(sea_ice.model.ice_concentration, :, :, 1)), colormap=:deep)
hidedecorations!(axT)
hidedecorations!(axh)
hidedecorations!(axℵ)

save("slab_ocean.png", fig)
nothing #hide

# ![](slab_ocean.png)

# ## Summary
#
# The slab ocean example demonstrates how a simplified component can be integrated into the coupling framework while
# maintaining compatibility with the existing atmosphere and sea ice components.
# The key insight is that the coupling system handles flux computations generically;
# your component just needs to provide the right interface methods.
