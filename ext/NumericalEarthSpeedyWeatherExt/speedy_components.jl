#####
##### A SpeedyWeather simulation as the atmosphere of an Earth system model, and its radiation
#####

function EarthSystemModels.parent_cells(grid::RingGrids.AbstractGrid)
    cells = collect(1:RingGrids.get_npoints(grid))
    return (filled_from = cells, interior = copy(cells), interior_size = (length(cells), 1))
end

# The lowest level of a Speedy variable, at the leapfrog step its surface physics reads.
lowest_level(variable, model) = RingGrids.field_view(SpeedyWeather.get_prognostic_step(variable, model.time_stepping, model.surface_heat_flux), :, model.geometry.nlayers)

function EarthSystemModels.surface_state(atmosphere::SpeedySimulation)
    vars  = atmosphere.variables
    model = atmosphere.model
    return (x_velocity                 = lowest_level(vars.grid.u,           model),
            y_velocity                 = lowest_level(vars.grid.v,           model),
            temperature                = lowest_level(vars.grid.temperature, model),
            specific_humidity          = lowest_level(vars.grid.humidity,    model),
            pressure                   = vars.parameterizations.surface_pressure,
            surface_layer_height       = vars.parameterizations.surface_layer_height,
            boundary_layer_height      = 512,
            thermodynamics_parameters  = AtmosphereThermodynamicsParameters(Float64),
            gravitational_acceleration = model.planet.gravity,
            temperature_units          = DegreesKelvin(),
            rainfall                   = vars.parameterizations.rainfall,
            snowfall                   = vars.parameterizations.snowfall)
end

# What each surface sends Speedy.
const speedy_boundary_names = (:sensible_heat, 
                               :water_vapor, 
                               :x_wind_stress, 
                               :y_wind_stress, 
                               :upwelling_longwave,
                               :absorbed_longwave, 
                               :reflected_shortwave)

EarthSystemModels.boundaries(::SpeedySimulation) = (atmosphere_ocean   = speedy_boundary_names,
                                                    atmosphere_sea_ice = speedy_boundary_names,
                                                    atmosphere_land    = speedy_boundary_names)

# Speedy takes the cell mean of what its surfaces send, the sum of their fluxes per unit area of the cell; its albedo
# reflects the shortwave the surfaces reflect (any albedo reflects nothing at night), and its sea-surface temperature
# emits, as ε σ T⁴, the longwave the surfaces send up: emitted, and reflected (1 − ε) ℐꜜˡʷ = ℐꜜˡʷ + ℐₐˡʷ.
function EarthSystemModels.apply_boundaries!(atmosphere::SpeedySimulation, boundaries)
    vars    = atmosphere.variables
    model   = atmosphere.model
    ocean   = boundaries.atmosphere_ocean
    sea_ice = boundaries.atmosphere_sea_ice
    land    = boundaries.atmosphere_land
    ε       = model.radiation.longwave.radiative_transfer.emissivity_ocean
    σ       = model.atmosphere.stefan_boltzmann
    ℐꜜˢʷ    = vars.parameterizations.surface_shortwave_down
    ℐꜜˡʷ    = vars.parameterizations.surface_longwave_down
    ℐᵣˢʷ    = ocean.reflected_shortwave .+ sea_ice.reflected_shortwave .+ land.reflected_shortwave
    ℐꜛˡʷ    = ocean.upwelling_longwave .+ sea_ice.upwelling_longwave .+ land.upwelling_longwave
    ℐₐˡʷ    = ocean.absorbed_longwave .+ sea_ice.absorbed_longwave .+ land.absorbed_longwave

    vars.prognostic.ocean.sensible_heat_flux      .= ocean.sensible_heat .+ sea_ice.sensible_heat .+ land.sensible_heat
    vars.prognostic.ocean.surface_humidity_flux   .= ocean.water_vapor   .+ sea_ice.water_vapor   .+ land.water_vapor
    vars.prognostic.ocean.x_momentum_flux         .= ocean.x_wind_stress .+ sea_ice.x_wind_stress .+ land.x_wind_stress
    vars.prognostic.ocean.y_momentum_flux         .= ocean.y_wind_stress .+ sea_ice.y_wind_stress .+ land.y_wind_stress
    vars.parameterizations.ocean.albedo           .= ifelse.(ℐꜜˢʷ .> 0, ℐᵣˢʷ ./ ℐꜜˢʷ, 0)
    vars.prognostic.ocean.sea_surface_temperature .= ((ℐꜛˡʷ .+ ℐꜜˡʷ .+ ℐₐˡʷ) ./ (ε * σ)) .^ (1/4)
    return nothing
end

#####
##### Speedy's surface in the Earth system model
#####

"""
    CoupledSurface()

Speedy's surface momentum flux in an Earth system model: it adds the upward momentum flux the coupler writes into
`x_momentum_flux` and `y_momentum_flux` (Pa) to the lowest layer, and keeps the height of the lowest level above the
surface, `surface_layer_height`, with the precipitation, `rainfall` and `snowfall` (kg m⁻² s⁻¹), that Speedy presents.
"""
struct CoupledSurface <: SpeedyWeather.AbstractSurfaceMomentumFlux end

SpeedyWeather.initialize!(::CoupledSurface, ::SpeedyWeather.PrimitiveEquation) = nothing

SpeedyWeather.variables(::CoupledSurface) = (
    SpeedyWeather.PrognosticVariable(:x_momentum_flux, SpeedyWeather.Grid2D(), desc = "Upward x-momentum flux from the coupler", units = "Pa", namespace = :ocean),
    SpeedyWeather.PrognosticVariable(:y_momentum_flux, SpeedyWeather.Grid2D(), desc = "Upward y-momentum flux from the coupler", units = "Pa", namespace = :ocean),
    SpeedyWeather.ParameterizationVariable(:surface_layer_height, SpeedyWeather.Grid2D(), desc = "Height of the lowest level above the surface", units = "m"),
    SpeedyWeather.ParameterizationVariable(:rainfall, SpeedyWeather.Grid2D(), desc = "Rainfall", units = "kg/m^2/s"),
    SpeedyWeather.ParameterizationVariable(:snowfall, SpeedyWeather.Grid2D(), desc = "Snowfall", units = "kg/m^2/s"),
)

@propagate_inbounds function SpeedyWeather.parameterization!(ij, vars, surface::CoupledSurface, model)
    nlayers = model.geometry.nlayers
    pₛ      = vars.parameterizations.surface_pressure[ij]
    Gu      = SpeedyWeather.get_tendency_step(vars.tendencies.grid.u, model.time_stepping, surface)
    Gv      = SpeedyWeather.get_tendency_step(vars.tendencies.grid.v, model.time_stepping, surface)
    Gu[ij, nlayers] += SpeedyWeather.surface_flux_to_tendency(vars.prognostic.ocean.x_momentum_flux[ij], pₛ, model)
    Gv[ij, nlayers] += SpeedyWeather.surface_flux_to_tendency(vars.prognostic.ocean.y_momentum_flux[ij], pₛ, model)
    vars.parameterizations.surface_layer_height[ij] = vars.dynamics.geopotential[ij, nlayers] / model.planet.gravity - model.orography.orography[ij]
    return nothing
end

#####
##### Speedy's radiation
#####

Base.summary(::SpeedyRadiation) = "SpeedyRadiation"

Oceananigans.TimeSteppers.time_step!(::SpeedyRadiation, Δt) = nothing
Oceananigans.Simulations.reset_clock!(::SpeedyRadiation) = nothing

# Downwelling radiation is presented positive downward.
EarthSystemModels.surface_state(radiation::SpeedyRadiation) =
    (downwelling_shortwave     = radiation.atmosphere.variables.parameterizations.surface_shortwave_down,
     downwelling_longwave      = radiation.atmosphere.variables.parameterizations.surface_longwave_down,
     stefan_boltzmann_constant = radiation.atmosphere.model.atmosphere.stefan_boltzmann)

# Speedy's albedos (its ocean, sea-ice and globally constant ones) and the emissivities of its longwave.
function EarthSystemModels.surface_radiative_properties(radiation::SpeedyRadiation, ::WaterSurface)
    model = radiation.atmosphere.model
    return SurfaceRadiationProperties(SpeedyWeather.OceanSeaIceAlbedo(model.spectral_grid).albedo_ocean,
                                      model.radiation.longwave.radiative_transfer.emissivity_ocean)
end

function EarthSystemModels.surface_radiative_properties(radiation::SpeedyRadiation, ::IceSurface)
    model = radiation.atmosphere.model
    return SurfaceRadiationProperties(SpeedyWeather.OceanSeaIceAlbedo(model.spectral_grid).albedo_ice,
                                      model.radiation.longwave.radiative_transfer.emissivity_ocean)
end

function EarthSystemModels.surface_radiative_properties(radiation::SpeedyRadiation, ::LandSurface)
    model = radiation.atmosphere.model
    return SurfaceRadiationProperties(SpeedyWeather.GlobalConstantAlbedo(model.spectral_grid).albedo,
                                      model.radiation.longwave.radiative_transfer.emissivity_land)
end
