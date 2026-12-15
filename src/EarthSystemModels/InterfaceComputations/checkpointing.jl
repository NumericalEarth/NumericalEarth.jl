# The prognostic interface state; a restored model diagnoses the rest in `update_state!`.
Oceananigans.prognostic_state(interfaces::ComponentInterfaces) =
    (; atmosphere_land_interface=prognostic_state(interfaces.atmosphere_land_interface))

Oceananigans.prognostic_state(interface::Union{AtmosphereInterface, TiledLandInterface}) =
    prognostic_state(prognostic_fields(interface))

# A restored state replaces the massless initial state, also at iteration 0.
function Oceananigans.restore_prognostic_state!(interfaces::ComponentInterfaces, state::NamedTuple)
    for name in keys(state)
        restore_prognostic_state!(getproperty(interfaces, name), state[name])
    end
    interfaces.state_is_set = true
    return interfaces
end

Oceananigans.restore_prognostic_state!(interface::Union{AtmosphereInterface, TiledLandInterface}, state::NamedTuple) =
    restore_prognostic_state!(prognostic_fields(interface), state)
