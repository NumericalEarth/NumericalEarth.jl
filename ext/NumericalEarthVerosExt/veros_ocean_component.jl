#####
##### A Veros ocean as a component of an Earth system model
#####

using NumericalEarth.EarthSystemModels: EarthSystemModels, DegreesCelsius
using NumericalEarth.EarthSystemModels.InterfaceComputations: InterfaceComputations, SeaIceOceanFluxes, ThreeEquationHeatFlux
using NumericalEarth.Oceans: assemble_ocean_fluxes!, ocean_boundaries, ocean_constants, reference_density, frazil_state,
                             surface_potential_temperature
using NumericalEarth.SeaIces: SeaIceSimulation

# Veros' `temp` is conservative temperature and its `salt` Absolute Salinity: its potential temperature is lazy.
function EarthSystemModels.surface_state(ocean::VerosOceanSimulation)
    θ = KernelFunctionOperation{Center, Center, Nothing}(surface_potential_temperature, ocean.grid, ocean.surface.T, ocean.surface.S)
    return merge((temperature              = θ,
                  conservative_temperature = ocean.surface.T,
                  salinity                 = ocean.surface.S,
                  x_velocity               = ocean.surface.u,
                  y_velocity               = ocean.surface.v),
                 ocean_constants(ocean),
                 (; temperature_units = DegreesCelsius()),
                 frazil_state(ocean.frazil, ocean.grid),
                 (; area_fraction = ocean.area_fraction))
end

EarthSystemModels.boundaries(::VerosOceanSimulation) = ocean_boundaries

EarthSystemModels.default_formulation(::Val{:sea_ice_ocean}, sea_ice::SeaIceSimulation, ::VerosOceanSimulation) =
    SeaIceOceanFluxes(ThreeEquationHeatFlux(sea_ice))

# The ice's drag reads Veros' top level, the only level Veros presents.
function InterfaceComputations.derived_state(formulation::SeaIceOceanFluxes, ocean::VerosOceanSimulation)
    isnothing(formulation.drag_reference_depth) ||
        throw(ArgumentError("a Veros ocean presents only its top level, so its ice drag has no drag_reference_depth"))
    return (surface_layer_x_velocity = ocean.surface.u, surface_layer_y_velocity = ocean.surface.v)
end

"""
$(SIGNATURES)

Assemble the ocean's surface fluxes from its `boundaries` and hand them to Veros, positive downward: the wind and ice
stress, the ice's drag on Veros' top velocity included, the temperature flux, and the salinity flux of the ice's salt
and of the freshwater, which dilutes Veros' top salinity (Veros' rigid lid exchanges no volume).
"""
function EarthSystemModels.apply_boundaries!(ocean::VerosOceanSimulation, boundaries)
    J = ocean.fluxes
    storage = (u                       = J.u,
               v                       = J.v,
               u_coefficient           = J.u_coefficient,
               v_coefficient           = J.v_coefficient,
               T                       = J.T,
               S                       = J.S,
               η                       = J.η,
               freshwater_heat_content = nothing)

    assemble_ocean_fluxes!(storage, boundaries, ocean.area_fraction, ocean.grid, ocean.surface.T, nothing, ocean_constants(ocean))

    interior(J.u) .+= interior(J.u_coefficient) .* interior(ocean.surface.u)
    interior(J.v) .+= interior(J.v_coefficient) .* interior(ocean.surface.v)
    interior(J.S) .+= interior(ocean.surface.S) .* interior(J.η)

    ρᵒᶜ   = reference_density(ocean)
    state = ocean.setup.state
    ocean.coupling.set_surface_variable(state, "surface_taux",      - ρᵒᶜ .* veros_surface_array(J.u))
    ocean.coupling.set_surface_variable(state, "surface_tauy",      - ρᵒᶜ .* veros_surface_array(J.v))
    ocean.coupling.set_surface_variable(state, "forc_temp_surface", - veros_surface_array(J.T))
    ocean.coupling.set_surface_variable(state, "forc_salt_surface", - veros_surface_array(J.S))

    return nothing
end
