const SpeedySimulation = SpeedyWeather.Simulation

Base.summary(::SpeedySimulation) = "SpeedyWeather.Simulation"

# Take one time-step or more depending on the global timestep
function Oceananigans.TimeSteppers.time_step!(atmosphere::SpeedySimulation, Δt)
    speedy_time_step = atmosphere.model.time_stepping.Δt
    number_of_steps  = ceil(Int, Δt / speedy_time_step)

    if (Δt / speedy_time_step) % 1 != 0
        @warn "NumericalEarth only supports atmosphere timesteps that are integer divisors of the ESM timesteps"
    end

    for _ in 1:number_of_steps
        SpeedyWeather.time_step!(atmosphere)
    end

    ρʷ = atmosphere.model.atmosphere.water_density
    atmosphere.variables.parameterizations.rainfall .= ρʷ .* atmosphere.variables.parameterizations.rain_rate
    atmosphere.variables.parameterizations.snowfall .= ρʷ .* atmosphere.variables.parameterizations.snow_rate
    return nothing
end

function initialize_atmospheric_state!(simulation::SpeedyWeather.Simulation)
    vars, model = SpeedyWeather.unpack(simulation)
    (; time) = vars.prognostic.clock  # current time

    # set the tendencies back to zero for accumulation
    SpeedyWeather.reset_tendencies!(vars, model.time_stepping)

    if !model.dynamics_only
        SpeedyWeather.parameterization_tendencies!(vars, model)
    end

    return nothing
end

"""
$(SIGNATURES)

Return an atmosphere simulation using `SpeedyWeather.PrimitiveWetModel` on `spectral_grid`, for an Earth system model whose
surfaces compute every surface flux: Speedy's ocean, sea ice and land step nothing (`PrescribedOcean`, no sea ice, a
`DryLandModel` at a constant temperature under an aquaplanet mask), and the coupler gives it its surface heat, humidity
and momentum fluxes, its albedo, and in its sea-surface temperature the temperature that radiates the longwave the
surfaces send up. Output is written when `output_interval` is provided. `time_stepping` controls SpeedyWeather's
internal timestep (e.g. via its `Δt_at_T32` field); the resulting `Δt` must be an integer divisor of the coupled
`EarthSystemModel` timestep.

`stop_time` should match the `stop_time` later passed to the coupled `Oceananigans.Simulation`. It only synchronizes
SpeedyWeather's internal clock (used for, e.g., `progress.txt` reporting); the actual run length is controlled
by the coupled `Simulation`, not by SpeedyWeather's clock.
"""
function NumericalEarth.Atmospheres.atmosphere_simulation(spectral_grid::SpeedyWeather.SpectralGrid;
                                                          output_interval=nothing,
                                                          stop_time=nothing,
                                                          time_stepping=SpeedyWeather.Leapfrog(spectral_grid))

    land = SpeedyWeather.DryLandModel(spectral_grid; temperature = SpeedyWeather.ConstantLandTemperature(spectral_grid; mask = false))

    surface_heat_flux = SpeedyWeather.SurfaceHeatFlux(spectral_grid; ocean = SpeedyWeather.PrescribedOceanHeatFlux(spectral_grid),
                                                                     land  = SpeedyWeather.PrescribedLandHeatFlux(spectral_grid))

    surface_humidity_flux = SpeedyWeather.SurfaceHumidityFlux(spectral_grid; ocean = SpeedyWeather.PrescribedOceanHumidityFlux(spectral_grid),
                                                                             land  = SpeedyWeather.PrescribedLandHumidityFlux(spectral_grid))

    atmosphere_model = SpeedyWeather.PrimitiveWetModel(spectral_grid;
                                                       time_stepping,
                                                       ocean = SpeedyWeather.PrescribedOcean(spectral_grid),
                                                       sea_ice = nothing,
                                                       land,
                                                       land_sea_mask = SpeedyWeather.AquaPlanetMask(spectral_grid),
                                                       surface_heat_flux,
                                                       surface_humidity_flux,
                                                       surface_momentum_flux = CoupledSurface(),
                                                       albedo = SpeedyWeather.PrescribedAlbedo(spectral_grid))

    output = !isnothing(output_interval)
    if output
        atmosphere_model.output.interval = SpeedyWeather.Second(output_interval)
    end

    # Construct the simulation
    atmosphere = SpeedyWeather.initialize!(atmosphere_model)

    # Initialize the simulation, syncing SpeedyWeather's internal clock with the
    # coupled simulation's intended stop time so progress.txt reports the correct
    # run duration.
    if isnothing(stop_time)
        SpeedyWeather.initialize!(atmosphere; output)
    else
        SpeedyWeather.initialize!(atmosphere; output, period = SpeedyWeather.Second(stop_time))
    end

    # Fill in prognostic fields
    initialize_atmospheric_state!(atmosphere)

    ρʷ = atmosphere_model.atmosphere.water_density
    atmosphere.variables.parameterizations.rainfall .= ρʷ .* atmosphere.variables.parameterizations.rain_rate
    atmosphere.variables.parameterizations.snowfall .= ρʷ .* atmosphere.variables.parameterizations.snow_rate

    return atmosphere
end

Oceananigans.Simulations.reset_clock!(atmos::SpeedyWeather.Simulation) = SpeedyWeather.initialize!(atmos.variables.prognostic.clock)
