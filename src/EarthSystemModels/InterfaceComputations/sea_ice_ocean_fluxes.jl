using Oceananigans.Grids: inactive_node, znode, rnode
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid, immersed_cell
using Oceananigans.Operators: Δzᶜᶜᶜ, Δrᶜᶜᶜ
using ClimaSeaIce.SeaIceThermodynamics: melting_temperature
using ClimaSeaIce.SeaIceDynamics: implicit_τx_coefficient, implicit_τy_coefficient, update_external_stress!

using ..EarthSystemModels: ocean_temperature, ocean_salinity

"""
    compute_sea_ice_ocean_fluxes!(coupled_model)

Compute heat, salt, and momentum fluxes at the sea ice-ocean interface.

This function computes:
- Frazil heat flux: heat released when ocean temperature drops below freezing (all formulations)
- Interface heat flux: heat flux from ocean to ice, computed using the specified formulation
- Salt flux: salt exchange due to ice growth/melt
- Momentum stresses: ice-ocean momentum transfer

The interface heat flux formulation is determined by `coupled_model.interfaces.sea_ice_ocean_interface.flux_formulation`.
"""
function compute_sea_ice_ocean_fluxes!(coupled_model)
    interface = coupled_model.interfaces.sea_ice_ocean_interface
    isnothing(interface) && return nothing

    ocean = coupled_model.ocean
    sea_ice = coupled_model.sea_ice
    ocean_properties = coupled_model.interfaces.ocean_properties

    compute_sea_ice_ocean_fluxes!(interface, ocean, sea_ice, ocean_properties)

    return nothing
end

function compute_sea_ice_ocean_fluxes!(interface, ocean, sea_ice, ocean_properties)
    Δt = sea_ice.Δt
    Tᵒᶜ = ocean_temperature(ocean)
    Sᵒᶜ = ocean_salinity(ocean)
    Sˢⁱ = sea_ice.model.tracers.S
    ℵˢⁱ = sea_ice.model.ice_concentration
    hˢⁱ = sea_ice.model.ice_thickness
    hc = sea_ice.model.ice_consolidation_thickness

    phase_transitions = sea_ice.model.phase_transitions
    liquidus = phase_transitions.liquidus
    L = phase_transitions.reference_latent_heat

    grid = sea_ice.model.grid
    clock = sea_ice.model.clock
    arch = architecture(grid)

    uˢⁱ, vˢⁱ = sea_ice.model.velocities
    dynamics = sea_ice.model.dynamics

    # Get interface data
    fluxes = interface.fluxes
    flux_formulation = interface.flux_formulation
    Tⁱⁿ = interface.temperature
    Sⁱⁿ = interface.salinity

    # Mass the ice/snow exchanged with the ocean during the previous sea-ice step
    mass_fluxes = sea_ice.model.mass_fluxes.thermodynamics

    if !isnothing(dynamics)
        kernel_parameters = interface_kernel_parameters(grid)
        τₛ = dynamics.external_momentum_stresses.bottom
        update_external_stress!(τₛ, grid)
        launch!(arch, grid, kernel_parameters, _compute_sea_ice_ocean_stress!,
                fluxes, grid, clock, hˢⁱ, ℵˢⁱ, uˢⁱ, vˢⁱ, τₛ)
    else
        τₛ = nothing
    end

    launch!(arch, grid, :xy, _compute_sea_ice_ocean_fluxes!,
            flux_formulation, fluxes, Tⁱⁿ, Sⁱⁿ, grid, clock,
            hˢⁱ, hc, ℵˢⁱ, Sˢⁱ, Tᵒᶜ, Sᵒᶜ, uˢⁱ, vˢⁱ, τₛ,
            liquidus, ocean_properties, L, Δt, mass_fluxes.ice, mass_fluxes.snow)

    return nothing
end

@kernel function _compute_sea_ice_ocean_stress!(fluxes,
                                                grid,
                                                clock,
                                                ice_thickness,
                                                ice_concentration,
                                                sea_ice_u_velocity,
                                                sea_ice_v_velocity,
                                                sea_ice_ocean_stress)
    i, j = @index(Global, NTuple)

    τˣ = fluxes.x_momentum
    τʸ = fluxes.y_momentum
    λˣ = fluxes.x_momentum_coefficient
    λʸ = fluxes.y_momentum_coefficient
    Nz = size(grid, 3)

    uˢⁱ = sea_ice_u_velocity
    vˢⁱ = sea_ice_v_velocity
    hˢⁱ = ice_thickness
    ℵˢⁱ = ice_concentration
    sea_ice_fields = (; u = uˢⁱ, v = vˢⁱ, h = hˢⁱ, ℵ = ℵˢⁱ)
    τₛ = sea_ice_ocean_stress

    # The drag ρₑ Cᴰ |Δu| (uᵒ - uⁱ) split into the implicit coefficient λ = ρₑ Cᴰ |Δu| and the explicit remainder Fₑ = -λ uⁱ.
    @inbounds begin
        λˣ[i, j, 1] = implicit_τx_coefficient(i, j, Nz, grid, τₛ, clock, sea_ice_fields)
        λʸ[i, j, 1] = implicit_τy_coefficient(i, j, Nz, grid, τₛ, clock, sea_ice_fields)
        τˣ[i, j, 1] = - λˣ[i, j, 1] * uˢⁱ[i, j, Nz]
        τʸ[i, j, 1] = - λʸ[i, j, 1] * vˢⁱ[i, j, Nz]
    end
end

@kernel function _compute_sea_ice_ocean_fluxes!(flux_formulation,
                                                fluxes,
                                                interface_temperature,
                                                interface_salinity,
                                                grid,
                                                clock,
                                                ice_thickness,
                                                ice_consolidation_thickness,
                                                ice_concentration,
                                                ice_salinity,
                                                ocean_temperature,
                                                ocean_salinity,
                                                sea_ice_u_velocity,
                                                sea_ice_v_velocity,
                                                sea_ice_ocean_stresses,
                                                liquidus,
                                                ocean_properties,
                                                latent_heat,
                                                Δt,
                                                ice_ocean_mass_flux,
                                                snow_ocean_mass_flux)

    i, j = @index(Global, NTuple)

    Nz = size(grid, 3)
    𝒬ᶠʳᶻ = fluxes.frazil_heat
    𝒬ⁱⁿ = fluxes.interface_heat
    Jˢ = fluxes.salt
    Jʷ = fluxes.freshwater
    Jᴴ = fluxes.freshwater_heat_content
    T★ = interface_temperature
    S★ = interface_salinity
    Tᵒᶜ = ocean_temperature
    Sᵒᶜ = ocean_salinity
    hc = ice_consolidation_thickness
    ℰ  = latent_heat

    ρᵒᶜ = ocean_properties.reference_density
    cᵒᶜ = ocean_properties.heat_capacity

    # =============================================
    # Part 1: Frazil ice formation (all formulations)
    # =============================================
    # When ocean temperature drops below freezing, frazil ice forms
    # and heat is released to the ice component.

    δ𝒬ᶠʳᶻ = zero(grid)

    # No frazil under an ice shelf, where the surface liquidus is wrong
    covered = inactive_node(i, j, Nz, grid, Center(), Center(), Center()) |
              (ice_base_height(i, j, Nz, grid) < rnode(i, j, Nz+1, grid, Center(), Center(), Face()))

    for k = Nz:-1:1
        @inbounds begin
            Δz = Δzᶜᶜᶜ(i, j, k, grid)
            Tᵏ = Tᵒᶜ[i, j, k]
            Sᵏ = Sᵒᶜ[i, j, k]
        end

        # Melting/freezing temperature at this depth
        z  = znode(i, j, k, grid, Center(), Center(), Center())
        Tₘ = melting_temperature(liquidus, Sᵏ, z)
        freezing = !covered & (Tᵏ < Tₘ)

        # Compute change in ocean heat energy due to freezing.
        # When Tᵏ < Tₘ, we heat the ocean back to melting temperature
        # by extracting heat from the ice.
        δE = freezing * ρᵒᶜ * cᵒᶜ * (Tₘ - Tᵏ)

        # Perform temperature adjustment
        @inbounds Tᵒᶜ[i, j, k] = ifelse(freezing, Tₘ, Tᵏ)

        # Compute the heat flux from ocean into ice during frazil formation.
        # A negative value δ𝒬ᶠʳᶻ < 0 implies heat is fluxed from the ice into
        # the ocean (frazil ice formation).
        δ𝒬ᶠʳᶻ -= δE * Δz / Δt
    end

    # Store frazil heat flux
    @inbounds 𝒬ᶠʳᶻ[i, j, 1] = δ𝒬ᶠʳᶻ

    @inbounds begin
        Tᴺ  = Tᵒᶜ[i, j, Nz]
        Sᴺ  = Sᵒᶜ[i, j, Nz]
        Sˢⁱ = ice_salinity[i, j, 1]
        hˢⁱ = ice_thickness[i, j, 1]
        ℵˢⁱ = ice_concentration[i, j, 1]
        hc  = ice_consolidation_thickness[i, j, 1]
    end

    # Extract internal temperature (for ConductiveFluxTEF, zero otherwise)
    Tˢⁱ = extract_internal_temperature(flux_formulation, i, j)

    # Package states
    ocean_surface_state = (; T = Tᴺ, S = Sᴺ)
    ice_state = (; S = Sˢⁱ, h = hˢⁱ, hc = hc, ℵ = ℵˢⁱ, T = Tˢⁱ)

    sea_ice_fields = (; u = sea_ice_u_velocity, v = sea_ice_v_velocity, h = ice_thickness, ℵ = ice_concentration)
    u★ = get_friction_velocity(flux_formulation.friction_velocity, i, j, Nz, grid,
                               sea_ice_ocean_stresses, clock, sea_ice_fields, ρᵒᶜ)

    # =============================================
    # Part 3: Interface heat flux (formulation-specific)
    # =============================================
    # Returns interfacial heat flux, interface T, S, and the implied ocean-driven melt rate q
    zᵈ = znode(i, j, Nz + 1, grid, Center(), Center(), Face())
    𝒬ⁱᵒ, Tb, Sb, q = ice_ocean_interface_heat_flux(flux_formulation, ocean_surface_state, ice_state,
                                                   liquidus, zᵈ, ocean_properties, ℰ, u★)

    # Store interface values and heat flux
    @inbounds 𝒬ⁱⁿ[i, j, 1] = 𝒬ⁱᵒ
    store_interface_state!(flux_formulation, T★, S★, i, j, Tb, Sb)

    # =============================================
    # Part 4: Freshwater and salt fluxes
    # =============================================
    # Jʷ is the total ice+snow mass lost to the ocean (top + bottom + any flooding). 
    # Jˢ the salinity flux carried by the ice-share of the total meltwater Jʷ (the snow does not carry salinity), 
    # while Jᴴ the heat content associated with Jʷ, where the bottom (ice-ocean) share of Jʷ has a 
    # temperature equal to the ice-ocean interface temperature and the remaining share is at 0 degrees Celsius
    @inbounds begin
        Eᵢ = ice_ocean_mass_flux[i, j, 1]
        Eₛ = snow_ocean_mass_flux[i, j, 1]
        Jʷ[i, j, 1] = - (Eᵢ + Eₛ) / ρᵒᶜ
        Jˢ[i, j, 1] = Eᵢ * Sˢⁱ / ρᵒᶜ # the snow term Sˢⁿ * Eₛ drops since Sˢⁿ == 0
        Eᵢᵒ = - q # bottom-only (ocean-driven) ice mass tendency, self-consistent with Tb/Sb
        Jᴴ[i, j, 1] = - Tb * Eᵢᵒ / ρᵒᶜ # ice meltwater enters at the interface temperature, snow melts at 0
    end
end

"""
$(TYPEDSIGNATURES)

Return the height of the top of wet cell `k` in column `(i, j)`, which lies below the top face
of `k` when an immersed top cuts the cell partially.
"""
@inline function ice_base_height(i, j, k, grid)
    rᵏ  = rnode(i, j, k,   grid, Center(), Center(), Face())
    rᵏ⁺ = rnode(i, j, k+1, grid, Center(), Center(), Face())
    Δr  = Δrᶜᶜᶜ(i, j, k, grid)
    # A partial cell over a wet cell is cut from above; over an immersed cell it is cut from below
    top_cut = (Δr < full_Δrᶜᶜᶜ(i, j, k, grid)) & !immersed_cell(i, j, k-1, grid)
    return ifelse(top_cut, rᵏ + Δr, rᵏ⁺)
end

@inline full_Δrᶜᶜᶜ(i, j, k, grid) = Δrᶜᶜᶜ(i, j, k, grid)
@inline full_Δrᶜᶜᶜ(i, j, k, ibg::ImmersedBoundaryGrid) = Δrᶜᶜᶜ(i, j, k, ibg.underlying_grid)
