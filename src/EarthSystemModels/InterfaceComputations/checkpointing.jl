# Only prognostic interface state is checkpointed.
Oceananigans.prognostic_state(interfaces::ComponentInterfaces) =
    (; atmosphere_land_interface=prognostic_state(interfaces.atmosphere_land_interface))

Oceananigans.prognostic_state(interface::AtmosphereInterface) = prognostic_state(prognostic_fields(interface))

Oceananigans.prognostic_state(interface::TiledLandInterface) =
    (; vegetated=prognostic_state(interface.vegetated), bare=prognostic_state(interface.bare))

function Oceananigans.restore_prognostic_state!(interfaces::ComponentInterfaces, state::NamedTuple)
    restore_prognostic_state!(interfaces.atmosphere_land_interface, state.atmosphere_land_interface)
    interfaces.initialized = true
    return interfaces
end

Oceananigans.restore_prognostic_state!(interface::AtmosphereInterface, state::NamedTuple) =
    restore_prognostic_state!(prognostic_fields(interface), state)

Oceananigans.restore_prognostic_state!(interface::TiledLandInterface, state::NamedTuple) =
    restore_prognostic_state!((; interface.vegetated, interface.bare), state)
