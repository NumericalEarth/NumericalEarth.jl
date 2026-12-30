using ClimaSeaIce: SeaIceThermodynamics
using Oceananigans.TimeSteppers: maybe_prepare_first_time_step!

using .InterfaceComputations: compute_atmosphere_ocean_fluxes!,
                              compute_atmosphere_land_fluxes!,
                              compute_atmosphere_land_radiative_fluxes!,
                              compute_sea_ice_ocean_fluxes!,
                              update_surface_temperature!,
                              step_atmosphere_land_interface!,
                              initialize_atmosphere_land_state!,
                              has_prognostic_state

function Oceananigans.TimeSteppers.time_step!(coupled_model::EarthSystemModel, Δt; callbacks=[])
    maybe_prepare_first_time_step!(coupled_model, Δt, callbacks)

    atmosphere = coupled_model.atmosphere
    land       = coupled_model.land
    sea_ice    = coupled_model.sea_ice
    ocean      = coupled_model.ocean

    step_interface!(coupled_model, Δt)

    !isnothing(atmosphere) && time_step!(atmosphere, Δt)
    !isnothing(land)       && time_step!(land, Δt)
    # Ocean before sea ice: the ice-ocean drag is evaluated against the just-updated ocean velocity.
    !isnothing(ocean)      && time_step!(ocean, Δt)
    !isnothing(sea_ice)    && time_step!(sea_ice, Δt)

    # TODO:
    # - Store fractional ice-free / ice-covered _time_ for more
    #   accurate flux computation?
    tick!(coupled_model.clock, Δt)
    update_state!(coupled_model)

    return nothing
end

"""
$(TYPEDSIGNATURES)

Advance the prognostic state of the interfaces over `Δt`, and assemble the step-mean land and
atmosphere fluxes the components are stepped with. A diagnostic interface has no state to
advance, so the components step with the fluxes assembled by `update_state!`.
"""
function step_interface!(coupled_model, Δt)
    interfaces = coupled_model.interfaces
    if has_prognostic_state(interfaces.atmosphere_land_interface)
        step_atmosphere_land_interface!(coupled_model, interfaces.atmosphere_land_interface, Δt)
        compute_atmosphere_land_radiative_fluxes!(coupled_model, interfaces.atmosphere_land_interface)
        apply_boundaries!(coupled_model.land, interfaces.boundaries.land)
        update_net_fluxes!(coupled_model, coupled_model.land)
        apply_boundaries!(coupled_model.atmosphere, interfaces.boundaries.atmosphere)
        update_net_fluxes!(coupled_model, coupled_model.atmosphere)
    end
    return nothing
end

function Oceananigans.TimeSteppers.update_state!(coupled_model::EarthSystemModel, callbacks=[])

    atmosphere = coupled_model.atmosphere
    land       = coupled_model.land
    sea_ice    = coupled_model.sea_ice
    ocean      = coupled_model.ocean

    exchanger = coupled_model.interfaces.exchanger
    grid      = exchanger.grid

    # Phase 1: bring all component states onto the exchange grid
    interpolate_state!(exchanger.atmosphere, grid, atmosphere, coupled_model)
    interpolate_state!(exchanger.land,       grid, land,       coupled_model)
    interpolate_state!(exchanger.sea_ice,    grid, sea_ice,    coupled_model)
    interpolate_state!(exchanger.ocean,      grid, ocean,      coupled_model)

    # Phase 1.5: apply each component's optional post-regrid correction
    # (no-op when the component carries no correction).
    InterfaceComputations.correct_state!(exchanger.atmosphere, grid)
    InterfaceComputations.correct_state!(exchanger.land,       grid)
    InterfaceComputations.correct_state!(exchanger.sea_ice,    grid)
    InterfaceComputations.correct_state!(exchanger.ocean,      grid)

    # Phase 2: compute interface fluxes
    compute_atmosphere_ocean_fluxes!(coupled_model)
    compute_atmosphere_sea_ice_fluxes!(coupled_model)
    compute_sea_ice_ocean_fluxes!(coupled_model)

    # Until it is set, restored or stepped, prognostic interface state is the solution of a massless interface.
    land_interface = coupled_model.interfaces.atmosphere_land_interface
    if !coupled_model.interfaces.initialized && has_prognostic_state(land_interface)
        initialize_atmosphere_land_state!(coupled_model.clock, coupled_model, land_interface)
    end
    compute_atmosphere_land_fluxes!(coupled_model)
    compute_atmosphere_land_radiative_fluxes!(coupled_model, land_interface)

    # Phase 2.5: blend the per-surface skin temperatures over the surface partition
    # (no-op unless the model has both land and ocean interfaces)
    update_surface_temperature!(coupled_model)

    # Phase 3: assemble net component fluxes: the components apply what they receive
    received = coupled_model.interfaces.boundaries

    apply_boundaries!(atmosphere, received.atmosphere)
    update_net_fluxes!(coupled_model, atmosphere)
    apply_boundaries!(land, received.land)
    update_net_fluxes!(coupled_model, land)
    apply_boundaries!(sea_ice, received.sea_ice)
    update_net_fluxes!(coupled_model, sea_ice)
    apply_boundaries!(ocean, received.ocean)
    update_net_fluxes!(coupled_model, ocean)

    return nothing
end
