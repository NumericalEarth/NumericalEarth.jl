#####
##### Column interface solve shared by sea ice and ice shelves
#####

# Returns 𝒬, melt rate, Tᵦ and Sᵦ; with no melt physics the melt rate is 𝒬 / ℰ
@inline ice_ocean_interface_fluxes(::Nothing, i, j, flux_formulation, ocean_state, ice_state,
                                   liquidus, z, properties, ℰ, u★) =
    default_ice_ocean_interface_fluxes(flux_formulation, ocean_state, ice_state, liquidus, z, properties, ℰ, u★)

@inline function default_ice_ocean_interface_fluxes(flux_formulation, ocean_state, ice_state, liquidus, z, properties, ℰ, u★)
    𝒬, Tᵦ, Sᵦ, _ = ice_ocean_interface_heat_flux(flux_formulation, ocean_state, ice_state,
                                                 liquidus, z, properties, ℰ, u★)
    return 𝒬, 𝒬 / ℰ, Tᵦ, Sᵦ
end

@inline ice_ocean_interface_heat_flux(flux_formulation, ocean_state, ice_state, liquidus, z, properties, ℰ, u★) =
    compute_interface_heat_flux(flux_formulation, ocean_state, ice_state, at_depth(liquidus, z), properties, ℰ, u★)

@inline at_depth(liquidus, z) = liquidus

# The interface solve reads only the surface intercept and salinity slope, so fold the depth term into the intercept
@inline at_depth(liquidus::LinearLiquidus, z) =
    LinearLiquidus(melting_temperature(liquidus, zero(z), z), liquidus.salinity_slope, zero(liquidus.depth_slope))
