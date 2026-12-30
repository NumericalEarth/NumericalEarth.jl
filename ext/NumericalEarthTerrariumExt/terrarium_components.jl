#####
##### A Terrarium land simulation as the land of an Earth system model
#####
##### No regridding: the exchange grid is the Terrarium field grid, so lateral
##### points map one-to-one onto columns.
#####

using Oceananigans: Center, architecture
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Fields: ZeroField, interior
using Oceananigans.Utils: launch!

using NumericalEarth.EarthSystemModels: DegreesCelsius, convert_to_kelvin, convert_from_kelvin
using NumericalEarth.EarthSystemModels.InterfaceComputations: ComponentExchanger

# The exchange grid is the Terrarium land's (flattened) Oceananigans field grid, on which all
# state/flux `Field`s live. `land` is an Oceananigans `Simulation` wrapping the `ModelIntegrator`
# (`land.model`), which forwards `.grid` to the underlying field grid; the generic
# `exchange_grid(..., land) = land.grid` accessor does not resolve on a bare `Simulation`, so
# specialize it here.
NumericalEarth.EarthSystemModels.exchange_grid(atmosphere, ::Nothing, ::Nothing, land::TerrariumSimulation) = land.model.grid

# The coupler writes these at `[i, j, 1]`, but `ground_heat_flux` is a z-windowed `Ground(Top())`
# field whose absolute index is the top face. `interior` aliases the same memory with 1-based
# indexing, so the returned views are 2D from the coupler's point of view.
# TODO: Figure out how to handle the case where snow is present
NumericalEarth.EarthSystemModels.InterfaceComputations.land_surface_energy_flux(land::TerrariumSimulation) = interior(land.model.state.ground_heat_flux)

# Targets for the upwelling radiation `PrescribedRadiativeFluxes` declares as inputs.
NumericalEarth.EarthSystemModels.InterfaceComputations.land_surface_shortwave_up(land::TerrariumSimulation) = interior(land.model.state.surface_shortwave_up)
NumericalEarth.EarthSystemModels.InterfaceComputations.land_surface_longwave_up(land::TerrariumSimulation) = interior(land.model.state.surface_longwave_up)

# Land exchanger: expose the land temperature (K) and surface saturation, the land state
# the default atmosphere-land interface formulations read. No regridder (exchange grid == land grid).
NumericalEarth.EarthSystemModels.InterfaceComputations.ComponentExchanger(land::TerrariumSimulation, exchange_grid; kw...) =
    ComponentExchanger(NumericalEarth.EarthSystemModels.surface_state(land), nothing)

#####
##### Land -> exchange grid
#####

# The uppermost soil layer of a Terrarium field, and its temperature in kelvin
@inline top_layer(i, j, k, grid, c) = @inbounds c[i, j, size(grid, 3)]
@inline top_layer_temperature(i, j, k, grid, T) = @inbounds convert_to_kelvin(DegreesCelsius(), T[i, j, size(grid, 3)])

function NumericalEarth.EarthSystemModels.surface_state(land::TerrariumSimulation)
    state = land.model.state
    grid  = land.model.grid
    return (temperature = KernelFunctionOperation{Center, Center, Nothing}(top_layer_temperature, grid, state.temperature),
            saturation  = KernelFunctionOperation{Center, Center, Nothing}(top_layer, grid, state.saturation_water_ice))
end

#####
##### Exchange grid -> land
#####

# The land receives the skin temperature and turbulent fluxes of the atmosphere-land interface, the near-surface
# atmosphere and its precipitation, and the downwelling radiation.
NumericalEarth.EarthSystemModels.boundaries(::TerrariumSimulation) =
    (atmosphere_land_interface = (:temperature, :sensible_heat, :latent_heat),
     atmosphere                = (:u, :v, :T, :q, :p, :Jʳⁿ, :Jˢⁿ),
     radiation                 = (:ℐꜜˢʷ, :ℐꜜˡʷ))

@kernel function _terrarium_push_forcing!(skin_temperature, sensible_heat_flux, latent_heat_flux,
                                          ground_heat_flux,
                                          air_temperature, specific_humidity, air_pressure,
                                          windspeed, rainfall, snowfall,
                                          interface_temperature, sensible_heat, latent_heat,
                                          atmos_u, atmos_v, atmos_T, atmos_q, atmos_p, Jʳⁿ, Jˢⁿ)
    i, j = @index(Global, NTuple)
    @inbounds begin
        # Prescribed skin temperature and turbulent fluxes from the atmosphere-land interface.
        # Note that the skin/flux variable here are 2D *sliced* Fields so we must select the last index
        skin_temperature[i, j, end]   = convert_from_kelvin(DegreesCelsius(), interface_temperature[i, j, 1])
        sensible_heat_flux[i, j, end] = sensible_heat[i, j, 1]
        latent_heat_flux[i, j, end]   = latent_heat[i, j, 1]
        # Turbulent part of `G`; `apply_air_land_radiative_fluxes!` adds the radiative part.
        ground_heat_flux[i, j, end]   = sensible_heat[i, j, 1] + latent_heat[i, j, 1]
        # Near-surface atmospheric forcing for Terrarium's hydrology / evapotranspiration.
        air_temperature[i, j, 1]      = convert_from_kelvin(DegreesCelsius(), atmos_T[i, j, 1])
        specific_humidity[i, j, 1]    = atmos_q[i, j, 1]
        air_pressure[i, j, 1]         = atmos_p[i, j, 1]
        windspeed[i, j, 1]            = sqrt(atmos_u[i, j, 1]^2 + atmos_v[i, j, 1]^2)
        rainfall[i, j, 1]             = Jʳⁿ[i, j, 1]
        snowfall[i, j, 1]             = Jˢⁿ[i, j, 1]
    end
end

# Push the downwelling shortwave/longwave radiation from the radiation exchanger into
# Terrarium's radiation input fields. Skipped when no radiation is configured.
# Terrarium takes positive-downward magnitudes; the exchanged fluxes are positive upward.
@kernel function _terrarium_push_downwelling!(shortwave_down, longwave_down, ℐꜜˢʷ, ℐꜜˡʷ)
    i, j = @index(Global, NTuple)
    @inbounds begin
        shortwave_down[i, j, end] = - ℐꜜˢʷ[i, j, 1]
        longwave_down[i, j, end] = - ℐꜜˡʷ[i, j, 1]
    end
end

function NumericalEarth.EarthSystemModels.apply_boundaries!(land::TerrariumSimulation, boundaries::NamedTuple)
    state = land.model.state
    grid = land.model.grid
    arch = architecture(grid)

    interface  = boundaries.atmosphere_land_interface
    atmosphere = boundaries.atmosphere
    radiation  = boundaries.radiation

    launch!(arch, grid, :xy,
            _terrarium_push_forcing!,
            state.skin_temperature,
            state.sensible_heat_flux,
            state.latent_heat_flux,
            state.ground_heat_flux,
            state.air_temperature,
            state.specific_humidity,
            state.air_pressure,
            state.windspeed,
            state.rainfall,
            state.snowfall,
            interface.temperature,
            interface.sensible_heat,
            interface.latent_heat,
            atmosphere.u,
            atmosphere.v,
            atmosphere.T,
            atmosphere.q,
            atmosphere.p,
            atmosphere.Jʳⁿ,
            atmosphere.Jˢⁿ)

    # Downwelling radiation (when a radiation component is configured).
    if !(radiation.ℐꜜˢʷ isa ZeroField)
        launch!(arch, grid, :xy,
                _terrarium_push_downwelling!,
                state.surface_shortwave_down,
                state.surface_longwave_down,
                radiation.ℐꜜˢʷ,
                radiation.ℐꜜˡʷ)
    end
    return nothing
end
