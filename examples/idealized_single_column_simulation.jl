using NumericalEarth
using ClimaSeaIce
using Oceananigans
using Oceananigans.Units
using SeawaterPolynomials
using Dates

# Ocean state parameters
T₀ = 0   # Surface temperature, ᵒC
S₀ = 35   # Surface salinity
N² = 1e-5 # Buoyancy gradient due to temperature stratification
f = 0     # Coriolis parameter

# Atmospheric state parameters
Tᵃᵗ = 273.15 - 10 # Kelvin
u₁₀ = 10 # wind at 10 m, m/s
qᵃᵗ = 0.01 # specific humidity
ℐꜜˢʷ = 400 # shortwave radiation (W m⁻², positive means heating right now)

# Build the atmosphere, with its downwelling radiation on the same grid and times,
# and prescribe a constant shortwave forcing.
atmosphere_grid = RectilinearGrid(size=(), topology=(Flat, Flat, Flat))
atmosphere_times = range(0, 1days, length=3)
downwelling_shortwave = FieldTimeSeries{Center, Center, Nothing}(atmosphere_grid, atmosphere_times)
downwelling_longwave  = FieldTimeSeries{Center, Center, Nothing}(atmosphere_grid, atmosphere_times)
atmosphere = PrescribedAtmosphere(atmosphere_grid, atmosphere_times; downwelling_shortwave, downwelling_longwave)

parent(atmosphere.temperature) .= Tᵃᵗ     # K
parent(atmosphere.velocities.u) .= u₁₀ # m/s
parent(atmosphere.specific_humidity) .= qᵃᵗ     # mass ratio
parent(atmosphere.downwelling_shortwave) .= ℐꜜˢʷ # W

# Build ocean model at rest with initial temperature stratification
grid = RectilinearGrid(size=20, z=(-100, 0), topology=(Flat, Flat, Bounded))
ocean = ocean_simulation(grid, coriolis=FPlane(; f))

eos = ocean.model.buoyancy.formulation.equation_of_state
g = ocean.model.buoyancy.formulation.gravitational_acceleration
α = SeawaterPolynomials.thermal_expansion(T₀, S₀, 0, eos)
dTdz = N² / (α * g)
Tᵢ(z) = T₀ + dTdz * z
set!(ocean.model, T=Tᵢ, S=S₀)

# Override the default ocean albedo (0.05) but keep the default emissivity (0.97).
atmosphere_ocean = (; turbulent_fluxes = SimilarityTheoryFluxes(stability_functions=nothing),
                      radiative_properties = SurfaceRadiationProperties(albedo=0.1))
model = EarthSystemModel((; atmosphere, ocean); interfaces = (; atmosphere_ocean))

𝒬ᵛ  = model.interfaces.atmosphere_ocean.state.latent_heat
𝒬ᵀ  = model.interfaces.atmosphere_ocean.state.sensible_heat
τˣ  = model.interfaces.atmosphere_ocean.state.x_wind_stress
τʸ  = model.interfaces.atmosphere_ocean.state.y_wind_stress
Jᵛ  = model.interfaces.atmosphere_ocean.state.water_vapor

Qo = net_ocean_heat_flux(model)
