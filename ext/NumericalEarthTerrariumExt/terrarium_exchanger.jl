#####
##### Atmosphere <-> Terrarium-land state exchange.
#####
##### Land -> exchange grid (`interpolate_state!`): publish the land surface
##### temperature (uppermost soil layer) and top-layer saturation so
##### NumericalEarth's `compute_atmosphere_land_fluxes!` can evaluate the
##### Monin-Obukhov turbulent fluxes.
#####
##### Exchange grid -> land (`update_net_fluxes!`): push the computed skin
##### temperature and turbulent fluxes, together with the near-surface
##### atmospheric forcing and precipitation, into the Terrarium input fields.
#####
##### No regridding: the exchange grid is the Terrarium field grid, so lateral
##### points map one-to-one onto columns (direct copy).
#####

using Oceananigans: Field, Center, architecture
using Oceananigans.Fields: ZeroField, interior
using Oceananigans.Utils: launch!

using NumericalEarth.EarthSystemModels: DegreesCelsius, convert_to_kelvin, convert_from_kelvin
using NumericalEarth.EarthSystemModels.InterfaceComputations: ComponentExchanger, land_surface_fluxes

# The exchange grid is the Terrarium land's (flattened) Oceananigans field grid, on which all
# state/flux `Field`s live. `land` is an Oceananigans `Simulation` wrapping the `ModelIntegrator`
# (`land.model`), which forwards `.grid` to the underlying field grid; the generic
# `exchange_grid(..., land) = land.grid` accessor does not resolve on a bare `Simulation`, so
# specialize it here.
NumericalEarth.EarthSystemModels.exchange_grid(atmosphere, ::Nothing, ::Nothing, land::TerrariumSimulation) = land.model.grid

# Land exchanger: expose the land temperature (K) and surface saturation, the land state
# the default atmosphere-land interface formulations read. No regridder (exchange grid == land grid).
function NumericalEarth.EarthSystemModels.InterfaceComputations.ComponentExchanger(land::TerrariumSimulation, exchange_grid; kw...)
    state = (temperature = Field{Center, Center, Nothing}(exchange_grid),
             saturation  = Field{Center, Center, Nothing}(exchange_grid))
    return ComponentExchanger(state, nothing)
end

#####
##### Land -> exchange grid
#####

@kernel function _terrarium_surface_to_exchange!(T, saturation, soil_T, soil_saturation, Nz)
    i, j = @index(Global, NTuple)
    @inbounds begin
        # The uppermost soil layer gives the land surface temperature and saturation.
        # `soil_T` and `soil_saturation` are full ground fields, not slices, so index the top
        # cell explicitly.
        T[i, j, 1] = convert_to_kelvin(DegreesCelsius(), soil_T[i, j, Nz])
        saturation[i, j, 1] = soil_saturation[i, j, Nz]
    end
end

function NumericalEarth.EarthSystemModels.interpolate_state!(exchanger, exchange_grid, land::TerrariumSimulation, coupled_model)
    state = land.model.state
    arch = architecture(exchange_grid)
    Nz = size(exchange_grid, 3)
    launch!(arch, exchange_grid, :xy,
            _terrarium_surface_to_exchange!,
            exchanger.state.temperature,
            exchanger.state.saturation,
            state.temperature,
            state.saturation_water_ice,
            Nz)
    return nothing
end

#####
##### Exchange grid -> land
#####

@kernel function _terrarium_push_forcing!(skin_temperature, sensible_heat_flux, latent_heat_flux,
                                          ground_heat_flux, shortwave_up, longwave_up,
                                          air_temperature, specific_humidity, air_pressure,
                                          windspeed, rainfall, snowfall,
                                          interface_temperature, sensible_heat, latent_heat, surface_energy,
                                          reflected_shortwave, upwelling_longwave,
                                          atmos_u, atmos_v, atmos_T, atmos_q, atmos_p, Jʳⁿ, Jˢⁿ)
    i, j = @index(Global, NTuple)
    @inbounds begin
        # Prescribed skin temperature and turbulent fluxes from the atmosphere-land interface.
        # Note that the skin/flux variable here are 2D *sliced* Fields so we must select the last index
        skin_temperature[i, j, end]   = convert_from_kelvin(DegreesCelsius(), interface_temperature[i, j, 1])
        sensible_heat_flux[i, j, end] = sensible_heat[i, j, 1]
        latent_heat_flux[i, j, end]   = latent_heat[i, j, 1]
        ground_heat_flux[i, j, end]   = surface_energy[i, j, 1]
        shortwave_up[i, j, end]       = reflected_shortwave[i, j, 1]
        longwave_up[i, j, end]        = upwelling_longwave[i, j, 1]
        # Near-surface atmospheric forcing for Terrarium's hydrology / evapotranspiration.
        air_temperature[i, j, 1]      = convert_from_kelvin(DegreesCelsius(), atmos_T[i, j, 1])
        specific_humidity[i, j, 1]    = atmos_q[i, j, 1]
        air_pressure[i, j, 1]         = atmos_p[i, j, 1]
        windspeed[i, j, 1]            = sqrt(atmos_u[i, j, 1]^2 + atmos_v[i, j, 1]^2)
        rainfall[i, j, 1]             = Jʳⁿ[i, j, 1]
        snowfall[i, j, 1]             = Jˢⁿ[i, j, 1]
    end
end

# Terrarium takes positive-downward magnitudes; the exchanged fluxes are positive upward.
@kernel function _terrarium_push_downwelling!(shortwave_down, longwave_down, ℐꜜˢʷ, ℐꜜˡʷ)
    i, j = @index(Global, NTuple)
    @inbounds begin
        shortwave_down[i, j, end] = - ℐꜜˢʷ[i, j, 1]
        longwave_down[i, j, end] = - ℐꜜˡʷ[i, j, 1]
    end
end

function NumericalEarth.EarthSystemModels.update_net_fluxes!(coupled_model, land::TerrariumSimulation)
    atmosphere_land_interface = coupled_model.interfaces.atmosphere_land_interface
    isnothing(atmosphere_land_interface) && return nothing

    state = land.model.state
    grid = land.model.grid
    arch = architecture(grid)

    interface_fluxes = atmosphere_land_interface.fluxes
    atmos_state = coupled_model.interfaces.exchanger.atmosphere.state
    surface_energy = land_surface_fluxes(atmosphere_land_interface, coupled_model.interfaces.exchanger.land.state.temperature).energy
    Jʳⁿ = hasproperty(atmos_state, :Jʳⁿ) ? atmos_state.Jʳⁿ : ZeroField()
    Jˢⁿ = hasproperty(atmos_state, :Jˢⁿ) ? atmos_state.Jˢⁿ : ZeroField()

    launch!(arch, grid, :xy,
            _terrarium_push_forcing!,
            state.skin_temperature,
            state.sensible_heat_flux,
            state.latent_heat_flux,
            state.ground_heat_flux,
            state.surface_shortwave_up,
            state.surface_longwave_up,
            state.air_temperature,
            state.specific_humidity,
            state.air_pressure,
            state.windspeed,
            state.rainfall,
            state.snowfall,
            atmosphere_land_interface.state.temperature,
            interface_fluxes.sensible_heat,
            interface_fluxes.latent_heat,
            surface_energy,
            interface_fluxes.reflected_shortwave,
            interface_fluxes.upwelling_longwave,
            atmos_state.u,
            atmos_state.v,
            atmos_state.T,
            atmos_state.q,
            atmos_state.p,
            Jʳⁿ, Jˢⁿ)

    launch!(arch, grid, :xy,
            _terrarium_push_downwelling!,
            state.surface_shortwave_down,
            state.surface_longwave_down,
            atmos_state.ℐꜜˢʷ,
            atmos_state.ℐꜜˡʷ)

    return nothing
end
