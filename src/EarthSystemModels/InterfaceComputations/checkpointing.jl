# Only prognostic interface state is checkpointed, plus the atmosphere-ocean and atmosphere-sea-ice fluxes and skin states,
# which are solved iteratively and would only be reproduced to the solver tolerance if re-solved on restore.
Oceananigans.prognostic_state(interfaces::ComponentInterfaces) =
    (; atmosphere_land_interface=prognostic_state(interfaces.atmosphere_land_interface),
       atmosphere_ocean_interface=prognostic_state(solved_fields(interfaces.atmosphere_ocean_interface)),
       atmosphere_sea_ice_interface=prognostic_state(solved_fields(interfaces.atmosphere_sea_ice_interface)))

Oceananigans.prognostic_state(interface::AtmosphereInterface) = prognostic_state(prognostic_fields(interface))

Oceananigans.prognostic_state(interface::TiledLandInterface) =
    (; vegetated=prognostic_state(interface.vegetated), bare=prognostic_state(interface.bare))

solved_fields(::Nothing) = nothing
solved_fields(interface::AtmosphereInterface) = (; fluxes=named_fields(interface.fluxes), state=named_fields(interface.state))

function named_fields(container)
    names = fieldnames(typeof(container))
    return NamedTuple{names}(map(name -> getfield(container, name), names))
end

function Oceananigans.restore_prognostic_state!(interfaces::ComponentInterfaces, state::NamedTuple)
    restore_prognostic_state!(interfaces.atmosphere_land_interface, state.atmosphere_land_interface)
    # Older checkpoints do not have the atmosphere-ocean and atmosphere-sea-ice interfaces
    restore_prognostic_state!(solved_fields(interfaces.atmosphere_ocean_interface), get(state, :atmosphere_ocean_interface, nothing))
    restore_prognostic_state!(solved_fields(interfaces.atmosphere_sea_ice_interface), get(state, :atmosphere_sea_ice_interface, nothing))
    interfaces.initialized = true
    return interfaces
end

Oceananigans.restore_prognostic_state!(interface::AtmosphereInterface, state::NamedTuple) =
    restore_prognostic_state!(prognostic_fields(interface), state)

Oceananigans.restore_prognostic_state!(interface::TiledLandInterface, state::NamedTuple) =
    restore_prognostic_state!((; interface.vegetated, interface.bare), state)
