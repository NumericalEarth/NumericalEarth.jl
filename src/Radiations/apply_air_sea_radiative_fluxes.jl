using Oceananigans.Grids: inactive_node

using ..EarthSystemModels: EarthSystemModel, sea_ice_concentration
using ..EarthSystemModels.InterfaceComputations: kernel_radiation_properties, convert_to_kelvin, maybe_write!
using ..Oceans: shortwave_radiative_forcing, get_radiative_forcing, compute_absorption_coefficient!

"""
    apply_air_sea_radiative_fluxes!(coupled_model)

Add the radiative contribution to the net ocean heat flux `Jᵀ` and, for a radiation
that keeps them, write the diagnostic radiative fluxes (upwelling LW, absorbed LW,
transmitted SW) into `coupled_model.radiation.interface_fluxes.ocean`.

When `coupled_model.radiation === nothing`, this is a no-op.
"""
EarthSystemModels.apply_air_sea_radiative_fluxes!(::EarthSystemModel{<:Nothing}) = nothing

function EarthSystemModels.apply_air_sea_radiative_fluxes!(coupled_model::EarthSystemModel)
    ocean = coupled_model.ocean
    isnothing(ocean) && return nothing

    # No atmosphere--ocean interface (no atmosphere or no ocean): nothing to do.
    ao_interface = coupled_model.interfaces.atmosphere_ocean_interface
    isnothing(ao_interface) && return nothing

    # An ocean without net fluxes (prescribed sea surface temperature) is not heated.
    net_ocean_fluxes = coupled_model.interfaces.net_fluxes.ocean
    isnothing(net_ocean_fluxes) && return nothing

    # Skip when the radiation was not configured with an ocean surface.
    radiation = coupled_model.radiation
    rk = kernel_radiation_properties(radiation, coupled_model.interfaces.exchanger.radiation)
    haskey(rk.surface_properties, :ocean) || return nothing

    grid = coupled_model.interfaces.exchanger.grid
    arch = architecture(grid)
    clock = coupled_model.clock

    radiation_state = coupled_model.interfaces.exchanger.radiation.state

    sea_ice = coupled_model.sea_ice
    ice_concentration = sea_ice_concentration(sea_ice)

    interface_temperature = ao_interface.state.temperature
    ocean_properties = coupled_model.interfaces.ocean_properties
    penetrating_radiation = get_radiative_forcing(ocean)
    compute_absorption_coefficient!(penetrating_radiation, Time(clock.time))

    @apply_regionally launch!(arch, grid, :xy,
                              _apply_air_sea_radiative_fluxes!,
                              net_ocean_fluxes,
                              ocean_interface_radiation_flux(radiation),
                              penetrating_radiation,
                              grid,
                              clock,
                              rk,
                              radiation_state,
                              ice_concentration,
                              interface_temperature,
                              ocean_properties)

    apply_air_sea_biogeochemical_radiative_fluxes!(coupled_model, ocean)

    return nothing
end

# Diagnostic radiative fluxes at the ocean surface; a radiation that keeps none gets empty slots.
ocean_interface_radiation_flux(radiation) = interface_radiation_flux(radiation, :ocean)
ocean_interface_radiation_flux(radiation::PrescribedRadiation) = radiation.interface_fluxes.ocean

apply_air_sea_biogeochemical_radiative_fluxes!(coupled_model, biogeochemistry) = nothing
apply_air_sea_biogeochemical_radiative_fluxes!(coupled_model, ocean::Simulation) =
    apply_air_sea_biogeochemical_radiative_fluxes!(coupled_model, prognostic_model(ocean).biogeochemistry)

@kernel function _apply_air_sea_radiative_fluxes!(net_ocean_fluxes,
                                                  interface_radiative_flux,
                                                  penetrating_radiation,
                                                  grid,
                                                  clock,
                                                  rk,
                                                  radiation_state,
                                                  ice_concentration,
                                                  ocean_surface_temperature,
                                                  ocean_properties)

    i, j = @index(Global, NTuple)
    kᴺ = size(grid, 3)
    time = Time(clock.time)

    @inbounds begin
        ℵˢⁱ = ice_concentration[i, j, 1]
        Tⁱⁿ = ocean_surface_temperature[i, j, 1]
    end
    Tⁱⁿ = convert_to_kelvin(ocean_properties.temperature_units, Tⁱⁿ)

    rs = air_sea_interface_radiation_state(rk, radiation_state, i, j, kᴺ, grid, time)

    ℐꜛˡʷ = emitted_longwave_radiation(Tⁱⁿ, rs.σ, rs.ϵ)
    ℐₐˡʷ = absorbed_longwave_radiation(rs.ϵ, rs.ℐꜜˡʷ)
    ℐₜˢʷ = transmitted_shortwave_radiation(rs.α, rs.ℐꜜˢʷ)

    # Multiply by ocean fraction (only the parts not blocked by ice)
    ℐₐˡʷ *= (1 - ℵˢⁱ)
    ℐₜˢʷ *= (1 - ℵˢⁱ)
    ℐꜛˡʷ_ocean = ℐꜛˡʷ * (1 - ℵˢⁱ)

    Qss = shortwave_radiative_forcing(i, j, grid, penetrating_radiation, ℐₜˢʷ, ocean_properties)

    # Total radiative contribution to surface heat flux
    ΣQ_rad = ℐꜛˡʷ_ocean + ℐₐˡʷ + Qss

    ρᵒᶜ⁻¹ = 1 / ocean_properties.reference_density
    cᵒᶜ⁻¹ = 1 / ocean_properties.heat_capacity
    Jᵀ_rad = ΣQ_rad * ρᵒᶜ⁻¹ * cᵒᶜ⁻¹

    inactive = inactive_node(i, j, kᴺ, grid, Center(), Center(), Center())

    @inbounds net_ocean_fluxes.T[i, j, 1] += ifelse(inactive, zero(grid), Jᵀ_rad)

    maybe_write!(interface_radiative_flux.upwelling_longwave,    i, j, ℐꜛˡʷ)
    maybe_write!(interface_radiative_flux.downwelling_longwave,  i, j, ℐₐˡʷ)
    maybe_write!(interface_radiative_flux.downwelling_shortwave, i, j, ℐₜˢʷ)
end
