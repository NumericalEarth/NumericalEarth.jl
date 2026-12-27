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
`EarthSystemModel` timestep. `geometry` holds Speedy's vertical coordinates (e.g.
`SpeedyWeather.Geometry(spectral_grid; vertical_coordinates = SpeedyWeather.SigmaCoordinates(spectral_grid, σ_half))`),
and `radiation` its shortwave and longwave (e.g. `SpeedyWeather.Radiation(spectral_grid; longwave)`).

`stop_time` should match the `stop_time` later passed to the coupled `Oceananigans.Simulation`. It only synchronizes
SpeedyWeather's internal clock (used for, e.g., `progress.txt` reporting); the actual run length is controlled
by the coupled `Simulation`, not by SpeedyWeather's clock.
"""
function NumericalEarth.Atmospheres.atmosphere_simulation(spectral_grid::SpeedyWeather.SpectralGrid;
                                                          output_interval=nothing,
                                                          stop_time=nothing,
                                                          time_stepping=SpeedyWeather.Leapfrog(spectral_grid),
                                                          geometry=SpeedyWeather.Geometry(spectral_grid),
                                                          radiation=SpeedyWeather.Radiation(spectral_grid))

    land = SpeedyWeather.DryLandModel(spectral_grid; temperature = SpeedyWeather.ConstantLandTemperature(spectral_grid; mask = false))

    surface_heat_flux = SpeedyWeather.SurfaceHeatFlux(spectral_grid; ocean = SpeedyWeather.PrescribedOceanHeatFlux(spectral_grid),
                                                                     land  = SpeedyWeather.PrescribedLandHeatFlux(spectral_grid))

    surface_humidity_flux = SpeedyWeather.SurfaceHumidityFlux(spectral_grid; ocean = SpeedyWeather.PrescribedOceanHumidityFlux(spectral_grid),
                                                                             land  = SpeedyWeather.PrescribedLandHumidityFlux(spectral_grid))

    atmosphere_model = SpeedyWeather.PrimitiveWetModel(spectral_grid;
                                                       time_stepping,
                                                       geometry,
                                                       radiation,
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

#####
##### The temperature and the humidity of a dataset on pressure levels
#####

Oceananigans.Fields.set!(atmosphere::SpeedySimulation, metadata::MetadataSet) = Oceananigans.Fields.set!(atmosphere, metadata, (:temperature, :specific_humidity))

"""
$(SIGNATURES)

Set the temperature `T` and the specific humidity `qᵛ` of `atmosphere` from `Metadatum`s of a dataset on pressure levels
"""
function Oceananigans.Fields.set!(atmosphere::SpeedySimulation; T = nothing, qᵛ = nothing)
    variables = atmosphere.variables
    model     = atmosphere.model

    if !isnothing(T)
        SpeedyWeather.set!(variables, model.geometry; temperature = sigma_level_field(atmosphere, T),
                           spectral_transform = model.spectral_transform)
    end

    if !isnothing(qᵛ)
        SpeedyWeather.set!(variables, model.geometry; humidity = sigma_level_field(atmosphere, qᵛ),
                           spectral_transform = model.spectral_transform)
    end

    # `set!` writes the first leapfrog step and the grid follows the second: the first is copied to the second
    SpeedyWeather.transform!(variables, model; initialize = true)

    return atmosphere
end

# `metadatum`, a dataset on pressure levels that decrease upward, at the points and σ levels of `atmosphere`
function sigma_level_field(atmosphere, metadatum)
    spectral_grid         = atmosphere.model.spectral_grid
    surface_pressure      = atmosphere.variables.parameterizations.surface_pressure.data
    arch                  = architecture(surface_pressure)
    pressure_levels       = metadatum.dataset.pressure_levels
    # The interpolation reads only the values on the pressure levels: a fixed vertical coordinate spares the geopotential
    dataset               = ERA5._with_z(metadatum.dataset, standard_atmosphere_z_interfaces(pressure_levels))
    source                = Field(Metadatum(metadatum.name; dataset, date = metadatum.dates, region = metadatum.region,
                                            dir = metadatum.dir), arch)
    from_location         = Tuple(L() for L in location(source))
    longitudes, latitudes = RingGrids.get_londlatds(spectral_grid.grid)
    sigma_levels          = atmosphere.model.geometry.σ_levels_full
    data                  = similar(surface_pressure, length(longitudes), length(sigma_levels))

    kernel! = _interpolate_on_sigma_levels!(device(arch), (16, 16))
    kernel!(data, on_architecture(arch, longitudes), on_architecture(arch, latitudes), sigma_levels, surface_pressure,
            on_architecture(arch, pressure_levels), source, from_location, source.grid; ndrange = size(data))

    return RingGrids.Field(data, spectral_grid.grid)
end

@kernel function _interpolate_on_sigma_levels!(data, λ, φ, σ, pˢ, pᵈ, source, from_location, from_grid)
    ij, k = @index(Global, NTuple)

    @inbounds begin
        p  = σ[k] * pˢ[ij]
        Nᵈ = length(pᵈ)

        # The last dataset level at a pressure above p, or the first when none is
        m = 1
        for n in 1:Nᵈ
            m = ifelse(pᵈ[n] ≥ p, n, m)
        end
        m⁺ = min(m + 1, Nᵈ)

        horizontal = FractionalIndices((λ[ij], φ[ij]), from_grid, from_location[1], from_location[2], nothing)
        ψ⁻ = interpolate(FractionalIndices(horizontal.i, horizontal.j, m),  source, from_location, from_grid)
        ψ⁺ = interpolate(FractionalIndices(horizontal.i, horizontal.j, m⁺), source, from_location, from_grid)

        # Linear in log p between the two levels, constant beyond the dataset's levels
        w = clamp(log(pᵈ[m] / p) / log(pᵈ[m] / pᵈ[m⁺]), 0, 1)
        data[ij, k] = ψ⁻ + ifelse(m == Nᵈ, zero(p), w) * (ψ⁺ - ψ⁻)
    end
end

#####
##### Checkpointing
#####

# Speedy's variables at the end of its last step, on the host: the prognostic ones its restart file holds, and the grid,
# dynamics and parameterization ones its next step and the coupler read.
function Oceananigans.prognostic_state(atmosphere::SpeedySimulation)
    (; prognostic, grid, dynamics, parameterizations) = atmosphere.variables
    variables = (; prognostic, grid, dynamics, parameterizations)
    return SpeedyWeather.on_architecture(SpeedyWeather.CPU(), SpeedyWeather.materialize_views(variables))
end

# The checkpoint holds plain arrays, and on the GPU a `RingGrids.Field` copies only from a `Field`: `from` is copied into
# a host copy of Speedy's variables, which moves to the atmosphere's architecture with their types.
function Oceananigans.restore_prognostic_state!(atmosphere::SpeedySimulation, from)
    host = Oceananigans.prognostic_state(atmosphere)
    SpeedyWeather.copy_variables!(host, from)
    state = SpeedyWeather.on_architecture(atmosphere.model.architecture, host)
    SpeedyWeather.copy_variables!(atmosphere.variables.prognostic,        state.prognostic)
    SpeedyWeather.copy_variables!(atmosphere.variables.grid,              state.grid)
    SpeedyWeather.copy_variables!(atmosphere.variables.dynamics,          state.dynamics)
    SpeedyWeather.copy_variables!(atmosphere.variables.parameterizations, state.parameterizations)
    return atmosphere
end
