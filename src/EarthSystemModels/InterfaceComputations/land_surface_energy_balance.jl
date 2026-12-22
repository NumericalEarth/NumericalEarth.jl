#####
##### A land that closes its own surface energy balance
#####

"""
    LandSurfaceEnergyBalance()

The interface state of a land that closes its own surface energy balance. The interface is at the skin temperature
the land presents as its `temperature`; its sensible heat, latent heat and vapor (kg m⁻² s⁻¹) are the land's
`sensible_heat`, `latent_heat` and `water_vapor`, and its radiation is that of the skin temperature, the land's
`albedo` and `emissivity`, and the current downwelling. The similarity solve, at the skin temperature and the air's
specific humidity, gives the friction velocity, the wind stress, and the `temperature_transfer_coefficient` the land
receives.
"""
struct LandSurfaceEnergyBalance end

@inline temperature_formulation(state::LandSurfaceEnergyBalance)       = state
@inline specific_humidity_formulation(state::LandSurfaceEnergyBalance) = state

# The phase of the solve's first humidity, which the air's then replaces.
@inline interface_phase(::LandSurfaceEnergyBalance) = AtmosphericThermodynamics.Liquid()

# The air's humidity at the interface: the buoyancy has no vapor term.
@inline interface_temperature_and_humidity(::LandSurfaceEnergyBalance, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙⁱⁿ, ℙₐ, ℙᵢ) =
    (Ψⁱⁿ.temperature, Ψₐ.q)

@inline radiating_surface(::LandSurfaceEnergyBalance, land, T, Ψᵣ) = (T, land.albedo, land.emissivity)

land_flux_names(::LandSurfaceEnergyBalance)   = ()
land_output_names(::LandSurfaceEnergyBalance) = (:temperature_transfer_coefficient,)

@inline land_outputs(::LandSurfaceEnergyBalance, Ψⁱⁿ, land, fluxes) =
    (sensible_heat                    = land.sensible_heat,
     latent_heat                      = land.latent_heat,
     water_vapor                      = land.water_vapor,
     temperature_transfer_coefficient = Ψⁱⁿ.fluxes.Ξθ)

interface_inputs(::AtmosphereSurfaceFluxes{<:LandSurface, <:Any, <:LandSurfaceEnergyBalance}) =
    (upper = upper_inputs,
     lower = (land_inputs..., 
              :sensible_heat, 
              :latent_heat, 
              :water_vapor, 
              :albedo, 
              :emissivity))
