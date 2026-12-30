using ..EarthSystemModels.InterfaceComputations: interface_kernel_parameters, maybe_write!, net_fluxes

# What a sea ice receives: the turbulent and radiative fluxes and the solved surface temperature of the atmosphere above
# it, the interface heat of the ocean below it, the atmosphere's snowfall and the ocean's frazil heat.
EarthSystemModels.boundaries(::Simulation{<:SeaIceModel}) = (atmosphere_sea_ice_interface = (:sensible_heat,
                                                                                              :latent_heat,
                                                                                              :x_momentum,
                                                                                              :y_momentum,
                                                                                              :temperature,
                                                                                              :upwelling_longwave,
                                                                                              :absorbed_longwave,
                                                                                              :transmitted_shortwave),
                                                             sea_ice_ocean_interface      = (:interface_heat,),
                                                             atmosphere                   = (:Jˢⁿ,),
                                                             ocean                        = (:frazil_heat,))

function EarthSystemModels.apply_boundaries!(sea_ice::Simulation{<:SeaIceModel}, boundaries::NamedTuple)
    model = sea_ice.model
    grid  = model.grid
    arch  = architecture(grid)
    fluxes = net_fluxes(sea_ice)

    launch!(arch, grid, :xy,
            _assemble_net_sea_ice_fluxes!,
            fluxes.top,
            fluxes.bottom.heat,
            grid,
            boundaries.atmosphere_sea_ice_interface,
            boundaries.sea_ice_ocean_interface,
            boundaries.ocean.frazil_heat,
            boundaries.atmosphere.Jˢⁿ,
            model.ice_concentration)

    set_top_surface_temperature!(top_thermodynamics(model).top_surface_temperature,
                                 boundaries.atmosphere_sea_ice_interface.temperature,
                                 grid)

    return nothing
end

@kernel function _assemble_net_sea_ice_fluxes!(top_fluxes,
                                               bottom_heat_flux,
                                               grid,
                                               atmosphere_sea_ice_fluxes,
                                               sea_ice_ocean_fluxes,
                                               frazil_heat_flux,
                                               snowfall_flux,
                                               ice_concentration)

    i, j = @index(Global, NTuple)
    kᴺ = size(grid, 3)

    @inbounds begin
        ℵˢⁱ  = ice_concentration[i, j, 1]
        𝒬ᵀ   = atmosphere_sea_ice_fluxes.sensible_heat[i, j, 1]   # sensible heat flux
        𝒬ᵛ   = atmosphere_sea_ice_fluxes.latent_heat[i, j, 1]     # latent heat flux
        𝒬ᶠʳᶻ = frazil_heat_flux[i, j, 1]                         # the ocean's frazil heat flux
        𝒬ⁱⁿ  = sea_ice_ocean_fluxes.interface_heat[i, j, 1]       # interfacial heat flux
        Jˢⁿ  = snowfall_flux[i, j, 1]
        ℐꜛˡʷ = atmosphere_sea_ice_fluxes.upwelling_longwave[i, j, 1]
        ℐₐˡʷ = atmosphere_sea_ice_fluxes.absorbed_longwave[i, j, 1]
        ℐₜˢʷ = atmosphere_sea_ice_fluxes.transmitted_shortwave[i, j, 1]
    end

    ρτˣ = atmosphere_sea_ice_fluxes.x_momentum # zonal momentum flux
    ρτʸ = atmosphere_sea_ice_fluxes.y_momentum # meridional momentum flux

    ΣQt = (𝒬ᵀ + 𝒬ᵛ) * ℵˢⁱ
    ΣQʳᵃᵈ = (ℐꜛˡʷ + ℐₐˡʷ + ℐₜˢʷ) * ℵˢⁱ

    # Frazil heat is per unit cell area, interface heat per unit ice area
    ΣQb = 𝒬ᶠʳᶻ + 𝒬ⁱⁿ * ℵˢⁱ

    # Mask fluxes over land for convenience
    inactive = inactive_node(i, j, kᴺ, grid, Center(), Center(), Center())

    @inbounds top_fluxes.heat[i, j, 1]     = ifelse(inactive, zero(grid), ΣQt) + ifelse(inactive, zero(grid), ΣQʳᵃᵈ)
    @inbounds top_fluxes.snowfall[i, j, 1] = ifelse(inactive, zero(grid), Jˢⁿ)
    @inbounds bottom_heat_flux[i, j, 1]    = ifelse(inactive, zero(grid), ΣQb)

    # An ice without dynamics has no top stress
    maybe_write!(top_fluxes.u, i, j, ifelse(inactive, zero(grid), ℑxᶠᵃᵃ(i, j, 1, grid, ρτˣ)))
    maybe_write!(top_fluxes.v, i, j, ifelse(inactive, zero(grid), ℑyᵃᶠᵃ(i, j, 1, grid, ρτʸ)))
end

# The ice keeps the surface temperature the atmosphere–sea ice interface solved, on every cell the interface computes;
# without that interface nothing sets it.
set_top_surface_temperature!(T, ::ZeroField, grid) = nothing
set_top_surface_temperature!(T, Tⁱⁿ, grid) =
    launch!(architecture(grid), grid, interface_kernel_parameters(grid), _set_top_surface_temperature!, T, Tⁱⁿ)

@kernel function _set_top_surface_temperature!(T, Tⁱⁿ)
    i, j = @index(Global, NTuple)
    @inbounds T[i, j, 1] = Tⁱⁿ[i, j, 1]
end
