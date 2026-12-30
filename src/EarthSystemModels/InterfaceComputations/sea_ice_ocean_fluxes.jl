using Oceananigans.Operators: Δzᶜᶜᶜ
using Oceananigans.Grids: znode
using Oceananigans.RoundingTreatments: rounding_error
using ClimaSeaIce.SeaIceThermodynamics: melting_temperature
using ClimaSeaIce.SeaIceDynamics: implicit_τx_coefficient, implicit_τy_coefficient

using ..EarthSystemModels: ocean_temperature, ocean_salinity, ocean_temperature_residual

#####
##### The temperature the ice meltwater carries into the ocean
#####

"""
    ZeroHeatContentMeltwater()

Ice meltwater joins the ocean carrying no heat content, that is, at Conservative Temperature 0.

This is the energy-conserving choice for `ClimaSeaIce`, which melts and grows ice with a constant
latent heat measured at 0 (`ℰ = ρⁱ reference_latent_heat`, since ClimaSeaIce.jl#186). The heat the
ocean gives the ice, `𝒬ⁱᵒ`, is exactly what turns the ice into water at 0, so the water must arrive
at 0 for the total heat of ocean plus ice to stay the same.
"""
struct ZeroHeatContentMeltwater end

"""
    InterfaceTemperatureMeltwater()

Ice meltwater joins the ocean at the interface temperature `Tᵦ`. This matches a sea-ice model whose
latent heat is evaluated at the interface temperature, so that basal melt produces liquid at `Tᵦ`
rather than at 0. The same holds when freezing: water leaving the ocean to form ice leaves at `Tᵦ`.

`ClimaSeaIce` now uses a constant latent heat measured at 0 (ClimaSeaIce.jl#186). With that model,
this option does not conserve energy: the ocean loses an extra `ρᵒᶜ cᵒᶜ |Tᵦ|` per unit volume of basal
melt, about 0.23 W m⁻² per m yr⁻¹. Use [`ZeroHeatContentMeltwater`](@ref) with `ClimaSeaIce`.

Only the ocean-driven basal melt rate `q` of the interface heat balance is affected. Top melt forms at
the surface melting temperature, near 0.
"""
struct InterfaceTemperatureMeltwater end

"""
$(TYPEDSIGNATURES)

The ocean-side heat-content flux carried by ice meltwater, given the interface temperature `Tᵦ` and the
ice-only volume flux `Jʷⁱ`. Enters `Jᴴ`, which the temperature boundary condition subtracts from the
ambient carry `Tᴺ Jʷ`, so returning `Tᵦ Jʷⁱ` delivers the ice water at `Tᵦ` and returning zero delivers
it at Conservative Temperature 0.
"""
@inline meltwater_heat_content(::ZeroHeatContentMeltwater, Tᵦ, Jʷⁱ) = zero(Jʷⁱ)
@inline meltwater_heat_content(::InterfaceTemperatureMeltwater, Tᵦ, Jʷⁱ) = Tᵦ * Jʷⁱ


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
    rᵒᶜ = ocean_temperature_residual(ocean)
    Sˢⁱ = sea_ice.model.tracers.S
    ℵˢⁱ = sea_ice.model.ice_concentration
    hˢⁱ = sea_ice.model.ice_thickness
    hc = sea_ice.model.ice_consolidation_thickness
    ρˢⁱ = sea_ice.model.sea_ice_density

    phase_transitions = sea_ice.model.phase_transitions
    liquidus = phase_transitions.liquidus
    L = phase_transitions.reference_latent_heat

    grid = interface.fluxes.interface_heat.grid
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
        launch!(arch, grid, kernel_parameters, _compute_sea_ice_ocean_stress!,
                fluxes, grid, clock, hˢⁱ, ℵˢⁱ, uˢⁱ, vˢⁱ, τₛ)
    else
        τₛ = nothing
    end

    launch!(arch, grid, :xy, _compute_sea_ice_ocean_fluxes!,
            flux_formulation, fluxes, Tⁱⁿ, Sⁱⁿ, grid, clock,
            hˢⁱ, hc, ℵˢⁱ, Sˢⁱ, Tᵒᶜ, Sᵒᶜ, uˢⁱ, vˢⁱ, τₛ,
            liquidus, ocean_properties, L, Δt, mass_fluxes.ice, mass_fluxes.snow,
            interface.meltwater_enthalpy, rᵒᶜ, ρˢⁱ)

    return nothing
end

"""
$(TYPEDSIGNATURES)

Return whether the ocean temperature at `i, j, k` lies below the melting temperature `Tₘ`, and the warming
`Tₘ - T` that brings it there.

The ocean holds the stored temperature `Tᵏ` plus the `residual` of its `Compensated` sums, when it has one. The
warming is then `Tₘ - Tᵏ - residual`, and where the ocean freezes the residual is left with the rounding error of
that difference, so that the stored `Tₘ` plus the new residual is the old temperature plus the returned warming:
the ocean gains the heat that the ice gives, to the rounding of `Tₘ - Tᵏ`, which is exact for temperatures within
a factor two of `Tₘ`.
"""
@inline frazil_warming(i, j, k, ::Nothing, Tᵏ, Tₘ) = Tᵏ < Tₘ, Tₘ - Tᵏ

@inline function frazil_warming(i, j, k, residual, Tᵏ, Tₘ)
    @inbounds rᵏ = residual[i, j, k]
    δ = Tₘ - Tᵏ
    δT = δ - rᵏ
    freezing = δT > 0
    @inbounds residual[i, j, k] = ifelse(freezing, - rounding_error(δ, - rᵏ, δT), rᵏ)
    return freezing, δT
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
                                                snow_ocean_mass_flux,
                                                meltwater_enthalpy,
                                                ocean_temperature_residual,
                                                ice_density)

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

    for k = Nz:-1:1
        @inbounds begin
            Δz = Δzᶜᶜᶜ(i, j, k, grid)
            Tᵏ = Tᵒᶜ[i, j, k]
            Sᵏ = Sᵒᶜ[i, j, k]
        end

        # Melting/freezing temperature at this depth
        z  = znode(i, j, k, grid, Center(), Center(), Center())
        Tₘ = melting_temperature(liquidus, Sᵏ, z)
        freezing, δT = frazil_warming(i, j, k, ocean_temperature_residual, Tᵏ, Tₘ)

        # Compute change in ocean heat energy due to freezing.
        # When Tᵏ < Tₘ, we heat the ocean back to melting temperature
        # by extracting heat from the ice.
        δE = freezing * ρᵒᶜ * cᵒᶜ * δT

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
    𝒬ⁱᵒ, Tb, Sb, q = compute_interface_heat_flux(flux_formulation,
                                                 ocean_surface_state, ice_state,
                                                 liquidus, ocean_properties, ℰ, u★)

    # The ocean melts no more ice than the cell holds: the sea ice model stops at an empty cell, and the heat
    # of a larger flux would leave the ocean without melting anything
    @inbounds 𝒬ᵐᵃˣ = ice_density[i, j, 1] * ℰ * hˢⁱ * ℵˢⁱ / Δt
    limited = 𝒬ⁱᵒ > 𝒬ᵐᵃˣ
    q = ifelse(limited, q * 𝒬ᵐᵃˣ / 𝒬ⁱᵒ, q)
    𝒬ⁱᵒ = ifelse(limited, 𝒬ᵐᵃˣ, 𝒬ⁱᵒ)

    # Store interface values and heat flux
    @inbounds 𝒬ⁱⁿ[i, j, 1] = 𝒬ⁱᵒ
    store_interface_state!(flux_formulation, T★, S★, i, j, Tb, Sb)

    # =============================================
    # Part 4: Freshwater and salt fluxes
    # =============================================
    # Jʷ is the total ice+snow mass lost to the ocean (top + bottom + any flooding). 
    # Jˢ the salinity flux carried by the ice-share of the total meltwater Jʷ (the snow does not carry salinity), 
    # while Jᴴ the heat content associated with Jʷ. All of Jʷ arrives at 0 except, with
    # InterfaceTemperatureMeltwater, the bottom (ice-ocean) share, which arrives at the interface temperature.
    @inbounds begin
        Eᵢ = ice_ocean_mass_flux[i, j, 1]
        Eₛ = snow_ocean_mass_flux[i, j, 1]
        Jʷ[i, j, 1] = - (Eᵢ + Eₛ) / ρᵒᶜ
        Jˢ[i, j, 1] = Eᵢ * Sˢⁱ / ρᵒᶜ # the snow term Sˢⁿ * Eₛ drops since Sˢⁿ == 0
        # q is a melt rate per unit area of ice. Multiply by the ice concentration to get a rate
        # per unit area of the grid cell, matching 𝒬ⁱᵒ. In open water (ℵ = 0) there is no melt.
        Eᵢᵒ = - ℵˢⁱ * q # bottom-only (ocean-driven) ice mass tendency, self-consistent with Tb/Sb
        Jᴴ[i, j, 1] = meltwater_heat_content(meltwater_enthalpy, Tb, - Eᵢᵒ / ρᵒᶜ)
    end
end
