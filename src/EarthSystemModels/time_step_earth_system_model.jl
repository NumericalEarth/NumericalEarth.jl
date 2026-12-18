using ClimaSeaIce: SeaIceThermodynamics
using Oceananigans.TimeSteppers: maybe_prepare_first_time_step!

using .InterfaceComputations: realize_implicit_surface_fluxes!,
                              compute_atmosphere_ocean_fluxes!,
                              compute_atmosphere_land_fluxes!,
                              compute_sea_ice_ocean_fluxes!,
                              update_surface_temperature!

# Hooks called from `update_state!` to apply radiative contributions on top of
# turbulent fluxes. Concrete radiation types overload these (no-op when
# `coupled_model.radiation === nothing`).
apply_air_sea_radiative_fluxes!(::Any) = nothing
apply_air_sea_ice_radiative_fluxes!(::Any) = nothing

"""
    update_radiative_surface!(coupled_model)

Publish the surface that an interactive radiation sees (skin temperature, emissivity and albedo of the
mosaic of land, open ocean and sea ice in each cell) once the interface states are known. Called after
the land fluxes at the start of a time step, before the radiation of that step is solved, and when the
model is initialized. Radiations that compute their own fluxes (for example a Breeze
`RadiativeTransferModel`) overload this; the default is a no-op.

`update_state!` does not publish, except with the land fluxes it computes at iteration 0. The interface
kernels read the published albedos, so that a surface absorbs the downwelling shortwave with the albedo
that the radiation reflected it with; publishing again at the end of `update_state!` would make a second
`update_state!` from the same state, such as the one that follows a restore from a checkpoint, absorb with
other albedos than the first.
"""
update_radiative_surface!(::Any) = nothing

function Oceananigans.TimeSteppers.time_step!(coupled_model::EarthSystemModel, Δt; callbacks=[])
    maybe_prepare_first_time_step!(coupled_model, Δt, callbacks)

    radiation  = coupled_model.radiation
    atmosphere = coupled_model.atmosphere
    land       = coupled_model.land
    sea_ice    = coupled_model.sea_ice
    ocean      = coupled_model.ocean

    # An atmosphere that takes the surface fluxes implicitly needs them realized over this step: on the first step, or
    # when the step changes, the coupling step the fluxes were realized with (the clock's last_Δt) is not Δt
    if InterfaceComputations.implicit_surface_fluxes(atmosphere) && coupled_model.clock.last_Δt != Δt
        coupled_model.clock.last_Δt = Δt
        update_state!(coupled_model)
    end

    compute_land_fluxes!(coupled_model, Δt)

    !isnothing(radiation)  && time_step!(radiation, Δt)
    !isnothing(atmosphere) && time_step!(atmosphere, Δt)
    !isnothing(land)       && time_step!(land, Δt)
    # Ocean before sea ice: the ice-ocean drag is evaluated against the just-updated ocean velocity.
    !isnothing(ocean)      && time_step!(ocean, Δt)
    !isnothing(sea_ice)    && time_step!(sea_ice, Δt)

    # TODO:
    # - Store fractional ice-free / ice-covered _time_ for more
    #   accurate flux computation?
    tick!(coupled_model.clock, Δt)
    update_state!(coupled_model; atmosphere_net_fluxes = end_of_step_net_fluxes(atmosphere))

    return nothing
end

initialize_land_surface!(land) = nothing

function compute_land_fluxes!(coupled_model, Δt)
    compute_atmosphere_land_fluxes!(coupled_model, Δt)
    realize_implicit_surface_fluxes!(coupled_model, coupled_model.interfaces.atmosphere_land_interface)
    update_net_fluxes!(coupled_model, coupled_model.land)
    update_net_fluxes!(coupled_model, coupled_model.atmosphere)
    apply_air_land_radiative_fluxes!(coupled_model)
    update_radiative_surface!(coupled_model)
    return nothing
end

"""
    end_of_step_net_fluxes(atmosphere)

Whether `time_step!` of the coupled model assembles the net fluxes of `atmosphere` from the state at the end
of the step. `compute_land_fluxes!` assembles them again at the start of the next step, before the atmosphere
reads them, so an atmosphere for which the assembly is expensive may return `false`: between two steps its net
fluxes are then those that the last step applied. `update_state!(coupled_model)` and
`update_net_fluxes!(coupled_model, atmosphere)` assemble them from the current state in any case.
"""
end_of_step_net_fluxes(atmosphere) = true

function Oceananigans.TimeSteppers.update_state!(coupled_model::EarthSystemModel, callbacks=[]; atmosphere_net_fluxes = true)

    radiation  = coupled_model.radiation
    atmosphere = coupled_model.atmosphere
    land       = coupled_model.land
    sea_ice    = coupled_model.sea_ice
    ocean      = coupled_model.ocean

    exchanger = coupled_model.interfaces.exchanger
    grid      = exchanger.grid

    # Phase 1: bring all component states onto the exchange grid
    interpolate_state!(exchanger.radiation,  grid, radiation,  coupled_model)
    interpolate_state!(exchanger.atmosphere, grid, atmosphere, coupled_model)
    interpolate_state!(exchanger.land,       grid, land,       coupled_model)
    interpolate_state!(exchanger.sea_ice,    grid, sea_ice,    coupled_model)
    interpolate_state!(exchanger.ocean,      grid, ocean,      coupled_model)

    # Phase 1.5: apply each component's optional post-regrid correction
    # (no-op when the component carries no correction).
    InterfaceComputations.correct_state!(exchanger.radiation,  grid)
    InterfaceComputations.correct_state!(exchanger.atmosphere, grid)
    InterfaceComputations.correct_state!(exchanger.land,       grid)
    InterfaceComputations.correct_state!(exchanger.sea_ice,    grid)
    InterfaceComputations.correct_state!(exchanger.ocean,      grid)

    # Phase 2: compute interface turbulent fluxes
    compute_atmosphere_ocean_fluxes!(coupled_model)
    compute_atmosphere_sea_ice_fluxes!(coupled_model)
    compute_sea_ice_ocean_fluxes!(coupled_model)

    # Phase 2.25: the atmosphere-surface fluxes realized by an implicit lowest atmospheric layer
    # (no-op for an atmosphere that takes them explicitly)
    realize_implicit_surface_fluxes!(coupled_model, coupled_model.interfaces.atmosphere_ocean_interface)
    realize_implicit_surface_fluxes!(coupled_model, coupled_model.interfaces.atmosphere_sea_ice_interface)

    # Phase 2.5: blend the per-surface skin temperatures over the surface partition
    # (no-op unless the model has both land and ocean interfaces)
    update_surface_temperature!(coupled_model)

    # Phase 3: assemble net component fluxes (turbulent only)
    update_net_fluxes!(coupled_model, radiation)
    atmosphere_net_fluxes && update_net_fluxes!(coupled_model, atmosphere)
    update_net_fluxes!(coupled_model, sea_ice)
    update_net_fluxes!(coupled_model, ocean)

    # Phase 4: add radiative contributions on top
    apply_air_sea_radiative_fluxes!(coupled_model)
    apply_air_sea_ice_radiative_fluxes!(coupled_model)

    maybe_initialize_land_surface!(coupled_model)

    return nothing
end

function maybe_initialize_land_surface!(coupled_model)
    if coupled_model.clock.iteration == 0
        compute_land_fluxes!(coupled_model, 0)
        initialize_land_surface!(coupled_model.land)
    end
    return nothing
end
