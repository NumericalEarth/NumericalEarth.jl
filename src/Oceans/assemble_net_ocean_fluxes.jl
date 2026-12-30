using ..EarthSystemModels: NoOceanInterfaceModel, NoInterfaceModel, ocean_surface_temperature
using ..EarthSystemModels.InterfaceComputations: maybe_write!, net_fluxes

@inline τᶜᶜᶜ(i, j, k, grid, ρᵒᶜ⁻¹, ℵˢⁱ, ρτᶜᶜᶜ) = @inbounds ρᵒᶜ⁻¹ * (1 - ℵˢⁱ[i, j, k]) * ρτᶜᶜᶜ[i, j, k]

# What an ocean receives: the turbulent and radiative fluxes of the atmosphere and the fluxes of the sea ice above it,
# the atmosphere's precipitation, the sea ice's concentration and the snowfall it intercepts, and the land's runoff and
# icebergs.
const ocean_boundaries = (atmosphere_ocean_interface = (:sensible_heat,
                                                        :latent_heat,
                                                        :water_vapor,
                                                        :x_momentum,
                                                        :y_momentum,
                                                        :upwelling_longwave,
                                                        :absorbed_longwave,
                                                        :transmitted_shortwave),
                          sea_ice_ocean_interface    = (:interface_heat,
                                                        :salt,
                                                        :freshwater,
                                                        :freshwater_heat_content,
                                                        :x_momentum,
                                                        :y_momentum,
                                                        :x_momentum_coefficient,
                                                        :y_momentum_coefficient),
                          atmosphere                 = (:Jʳⁿ,
                                                        :Jˢⁿ),
                          sea_ice                    = (:area_fraction,
                                                        :intercepted_snowfall),
                          land                       = (:runoff_freshwater_flux,
                                                        :iceberg_freshwater_flux))

EarthSystemModels.boundaries(::OceananigansModelSimulations) = ocean_boundaries

function EarthSystemModels.apply_boundaries!(ocean::OceananigansModelSimulations, boundaries::NamedTuple)
    grid = ocean.model.grid
    penetrating_radiation = get_radiative_forcing(ocean)
    compute_absorption_coefficient!(penetrating_radiation, Time(ocean.model.clock.time))
    update_net_ocean_fluxes!(net_fluxes(ocean),
                             boundaries,
                             grid,
                             ocean_surface_temperature(ocean),
                             ocean_properties(ocean, eltype(grid)),
                             penetrating_radiation)
    return nothing
end

# The ocean's biogeochemical tracers exchange gases with the atmosphere and take their light after the ocean's fluxes are
# assembled; an ocean-only model has no interfaces.
EarthSystemModels.update_net_fluxes!(coupled_model::Union{NoOceanInterfaceModel, NoInterfaceModel}, ocean::OceananigansModelSimulations) = nothing

function EarthSystemModels.update_net_fluxes!(coupled_model, ocean::OceananigansModelSimulations)
    update_net_ocean_biogeochemical_fluxes!(coupled_model, ocean.model.biogeochemistry, ocean, ocean.model.grid)
    apply_air_sea_biogeochemical_radiative_fluxes!(coupled_model, ocean.model.biogeochemistry)
    return nothing
end

update_net_ocean_biogeochemical_fluxes!(coupled_model, biogeochemistry, ocean, grid) = nothing
apply_air_sea_biogeochemical_radiative_fluxes!(coupled_model, biogeochemistry) = nothing

# The constants an ocean's assembly reads, in the float type `FT` of its grid.
ocean_properties(ocean, FT) = (reference_density     = convert(FT, reference_density(ocean)),
                               heat_capacity         = convert(FT, heat_capacity(ocean)),
                               latent_heat_of_fusion = convert(FT, default_latent_heat_of_fusion))

function update_net_ocean_fluxes!(net_ocean_fluxes, received, grid, ocean_surface_temperature, ocean_properties,
                                  penetrating_radiation)
    launch!(architecture(grid), grid, :xy,
            _assemble_net_ocean_fluxes!,
            net_ocean_fluxes,
            grid,
            received.atmosphere_ocean_interface,
            received.sea_ice_ocean_interface,
            ocean_surface_temperature,
            received.sea_ice.area_fraction,
            received.atmosphere.Jʳⁿ,
            received.atmosphere.Jˢⁿ,
            received.sea_ice.intercepted_snowfall,
            received.land.runoff_freshwater_flux,
            received.land.iceberg_freshwater_flux,
            ocean_properties,
            penetrating_radiation)

    if grid isa MutableGridOfSomeKind
        fill_halo_regions!(net_ocean_fluxes.η)
    end

    return nothing
end

@kernel function _assemble_net_ocean_fluxes!(net_ocean_fluxes,
                                             grid,
                                             atmos_ocean_fluxes,
                                             sea_ice_ocean_fluxes,
                                             ocean_surface_temperature,
                                             sea_ice_concentration,
                                             rainfall_flux,
                                             snowfall_flux,
                                             intercepted_snowfall_flux,
                                             runoff_freshwater_flux,
                                             iceberg_freshwater_flux,
                                             ocean_properties,
                                             penetrating_radiation)

    i, j = @index(Global, NTuple)
    kᴺ = size(grid, 3)
    ρτˣᵃᵒ = atmos_ocean_fluxes.x_momentum   # atmosphere - ocean zonal momentum flux
    ρτʸᵃᵒ = atmos_ocean_fluxes.y_momentum   # atmosphere - ocean meridional momentum flux
    ρτˣⁱᵒ = sea_ice_ocean_fluxes.x_momentum             # sea_ice - ocean zonal momentum flux (explicit part)
    ρτʸⁱᵒ = sea_ice_ocean_fluxes.y_momentum             # sea_ice - ocean meridional momentum flux (explicit part)
    ρλˣⁱᵒ = sea_ice_ocean_fluxes.x_momentum_coefficient # implicit ice-ocean drag coefficient (zonal)
    ρλʸⁱᵒ = sea_ice_ocean_fluxes.y_momentum_coefficient # implicit ice-ocean drag coefficient (meridional)

    @inbounds begin
        ℵˢⁱ = sea_ice_concentration[i, j, 1]
        Tᵒᶜ = ocean_surface_temperature[i, j, 1]

        Jʳⁿ = rainfall_flux[i, j, 1]
        Jˢⁿ = snowfall_flux[i, j, 1]
        Pˢⁿ = intercepted_snowfall_flux[i, j, 1]
        Jˡⁿ = runoff_freshwater_flux[i, j, 1]
        Jⁱᵇ = iceberg_freshwater_flux[i, j, 1]
        𝒬ᵀ = atmos_ocean_fluxes.sensible_heat[i, j, 1]
        𝒬ᵛ = atmos_ocean_fluxes.latent_heat[i, j, 1]
        Jᵛ = atmos_ocean_fluxes.water_vapor[i, j, 1]
        ℐꜛˡʷ = atmos_ocean_fluxes.upwelling_longwave[i, j, 1]
        ℐₐˡʷ = atmos_ocean_fluxes.absorbed_longwave[i, j, 1]
        ℐₜˢʷ = atmos_ocean_fluxes.transmitted_shortwave[i, j, 1]
    end

    # Turbulent contributions to surface heat flux,
    # plus the fusion enthalpy the ocean supplies to melt the snowfall and icebergs
    ℒᶠ = ocean_properties.latent_heat_of_fusion
    ΣQao = (𝒬ᵀ + 𝒬ᵛ) * (1 - ℵˢⁱ) + ℒᶠ * (Jˢⁿ - Pˢⁿ + Jⁱᵇ)

    # Radiative contributions over the open water; a penetrating radiation takes the transmitted shortwave below the surface
    Qss   = shortwave_radiative_forcing(i, j, grid, penetrating_radiation, ℐₜˢʷ * (1 - ℵˢⁱ), ocean_properties)
    ΣQʳᵃᵈ = ℐꜛˡʷ * (1 - ℵˢⁱ) + ℐₐˡʷ * (1 - ℵˢⁱ) + Qss

    # Freshwater flux to the ocean per unit cell area (volume flux, positive up = leaving ocean):
    # - rain, land runoff, and icebergs reach the ocean everywhere (rain runs through cracks in ice)
    # - snowfall reaches the ocean except the part the sea ice reports having intercepted (Pˢⁿ)
    # - evaporation acts only over the open-water fraction (1 - ℵˢⁱ)
    # The atmospheric mass-flux convention is positive down; Jᵛ is positive up.
    ρᵒᶜ⁻¹ = 1 / ocean_properties.reference_density
    ΣFao  = - (Jʳⁿ + Jˡⁿ + Jⁱᵇ + Jˢⁿ - Pˢⁿ) * ρᵒᶜ⁻¹ + (1 - ℵˢⁱ) * Jᵛ * ρᵒᶜ⁻¹
    Jʷao  = - ΣFao # Freshwater flux (positive increases the volume)

    τˣ = net_ocean_fluxes.u
    τʸ = net_ocean_fluxes.v
    λˣ = net_ocean_fluxes.u_coefficient
    λʸ = net_ocean_fluxes.v_coefficient
    Jᵀ = net_ocean_fluxes.T
    Jˢ = net_ocean_fluxes.S
    Jʷ = net_ocean_fluxes.η
    Jᴴ = net_ocean_fluxes.freshwater_heat_content # Σᵢ Tᵢ Jʷᵢ — atmosphere freshwater enters at SST, ice meltwater at Tb
    cᵒᶜ⁻¹ = 1 / ocean_properties.heat_capacity
    inactive = inactive_node(i, j, kᴺ, grid, Center(), Center(), Center())

    @inbounds begin
        𝒬ⁱⁿ = sea_ice_ocean_fluxes.interface_heat[i, j, 1]
        Jˢio = sea_ice_ocean_fluxes.salt[i, j, 1]
        Jʷio = sea_ice_ocean_fluxes.freshwater[i, j, 1]
        Jᴴio = sea_ice_ocean_fluxes.freshwater_heat_content[i, j, 1]
        Jᵀao = ΣQao * ρᵒᶜ⁻¹ * cᵒᶜ⁻¹
        Jᵀio = ℵˢⁱ * 𝒬ⁱⁿ * ρᵒᶜ⁻¹ * cᵒᶜ⁻¹
        Jᵀʳᵃᵈ = ΣQʳᵃᵈ * ρᵒᶜ⁻¹ * cᵒᶜ⁻¹

        τˣᵃᵒ = ℑxᶠᵃᵃ(i, j, 1, grid, τᶜᶜᶜ, ρᵒᶜ⁻¹, sea_ice_concentration, ρτˣᵃᵒ)
        τʸᵃᵒ = ℑyᵃᶠᵃ(i, j, 1, grid, τᶜᶜᶜ, ρᵒᶜ⁻¹, sea_ice_concentration, ρτʸᵃᵒ)
        τˣⁱᵒ = ρτˣⁱᵒ[i, j, 1] * ρᵒᶜ⁻¹ * ℑxᶠᵃᵃ(i, j, 1, grid, sea_ice_concentration)
        τʸⁱᵒ = ρτʸⁱᵒ[i, j, 1] * ρᵒᶜ⁻¹ * ℑyᵃᶠᵃ(i, j, 1, grid, sea_ice_concentration)
        λˣⁱᵒ = ρλˣⁱᵒ[i, j, 1] * ρᵒᶜ⁻¹ * ℑxᶠᵃᵃ(i, j, 1, grid, sea_ice_concentration)
        λʸⁱᵒ = ρλʸⁱᵒ[i, j, 1] * ρᵒᶜ⁻¹ * ℑyᵃᶠᵃ(i, j, 1, grid, sea_ice_concentration)

        # A branch rather than one `ifelse` per store: with CUDA.jl's external NVPTX back-end
        # (NVPTX_LLVM_Backend_jll 23.1.1 and 23.1.2), the eight `ifelse`-guarded stores
        # segfault the PTX instruction selector (`NVPTXDAGToDAGISel::tryLDG`).
        # A slab ocean stores no momentum or salinity, and a stress without an implicit part no coefficient
        if inactive
            maybe_write!(τˣ, i, j, zero(grid))
            maybe_write!(τʸ, i, j, zero(grid))
            maybe_write!(λˣ, i, j, zero(grid))
            maybe_write!(λʸ, i, j, zero(grid))
            maybe_write!(Jᵀ, i, j, zero(grid))
            maybe_write!(Jˢ, i, j, zero(grid))
            maybe_write!(Jʷ, i, j, zero(grid))
            maybe_write!(Jᴴ, i, j, zero(grid))
        else
            maybe_write!(τˣ, i, j, τˣᵃᵒ + τˣⁱᵒ)
            maybe_write!(τʸ, i, j, τʸᵃᵒ + τʸⁱᵒ)
            maybe_write!(λˣ, i, j, λˣⁱᵒ)
            maybe_write!(λʸ, i, j, λʸⁱᵒ)

            # Tracer fluxes. The atmosphere-ocean virtual salt flux (Sᴺ Jʷ) and the surface-value heat exchange
            # (Tᴺ Jʷ) are applied live in the salinity/temperature top BCs, so Jˢ holds only the
            # sea-ice contribution and Jᴴ the freshwater enthalpy (rain − evaporation at SST).
            maybe_write!(Jᵀ, i, j, Jᵀao + Jᵀio + Jᵀʳᵃᵈ)
            maybe_write!(Jˢ, i, j, Jˢio)
            maybe_write!(Jʷ, i, j, Jʷao + Jʷio)
            maybe_write!(Jᴴ, i, j, Tᵒᶜ * Jʷao + Jᴴio)
        end
    end
end
