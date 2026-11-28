#####
##### Shared pieces of the atmosphere-ocean, atmosphere-sea-ice and atmosphere-land flux kernels
#####

"""
$(TYPEDSIGNATURES)

Atmospheric state at cell `(i, j)`: the surface-layer velocities, temperature, pressure and specific
humidity, with the elevation `z` at which they are taken and the boundary-layer height `h_bℓ`.
"""
@inline function local_atmosphere_state(i, j, atmosphere_state, atmosphere_properties)
    @inbounds begin
        uᵃᵗ = atmosphere_state.u[i, j, 1]
        vᵃᵗ = atmosphere_state.v[i, j, 1]
        Tᵃᵗ = atmosphere_state.T[i, j, 1]
        pᵃᵗ = atmosphere_state.p[i, j, 1]
        qᵃᵗ = atmosphere_state.q[i, j, 1]
    end

    return (z = state2dindex(atmosphere_properties.surface_layer_height, i, j),
            u = uᵃᵗ,
            v = vᵃᵗ,
            T = Tᵃᵗ,
            p = pᵃᵗ,
            q = qᵃᵗ,
            h_bℓ = state2dindex(atmosphere_state.h_bℓ, i, j))
end

"""
$(TYPEDSIGNATURES)

Write the turbulent fluxes and characteristic scales carried by the converged interface state `Ψⁱⁿ` into
`interface_fluxes` at cell `(i, j)`, the interface temperature `Tⁱⁿ` into `interface_temperature`, and the
converged interface specific humidity into `interface_specific_humidity`. `ℒ` is the latent heat of the
phase change at this interface — vaporization over water and land, sublimation over ice.

The sign convention is `+` for cooling of the interface and `-` for heating.
"""
@inline function store_interface_fluxes!(interface_fluxes, interface_temperature,
                                         interface_specific_humidity, i, j,
                                         Ψⁱⁿ, Ψₐ, ℂᵃᵗ, ℒ, Tⁱⁿ, interface_formulation)
    @inbounds interface_temperature[i, j, 1] = Tⁱⁿ
    @inbounds interface_specific_humidity[i, j, 1] = Ψⁱⁿ.specific_humidity
    return store_interface_fluxes!(interface_fluxes, i, j, Ψⁱⁿ, Ψₐ, ℂᵃᵗ, ℒ, interface_formulation)
end

@inline function store_interface_fluxes!(interface_fluxes, i, j, Ψⁱⁿ, Ψₐ, ℂᵃᵗ, ℒ, interface_formulation)

    u★ = Ψⁱⁿ.fluxes.u★
    θ★ = Ψⁱⁿ.fluxes.θ★
    q★ = Ψⁱⁿ.fluxes.q★

    Δu, Δv = velocity_difference(interface_formulation.velocity_difference, Ψₐ, Ψⁱⁿ)
    ΔU = sqrt(Δu^2 + Δv^2)

    τˣ = ifelse(ΔU == 0, zero(ΔU), - u★^2 * Δu / ΔU)
    τʸ = ifelse(ΔU == 0, zero(ΔU), - u★^2 * Δv / ΔU)

    ρᵃᵗ = AtmosphericThermodynamics.air_density(ℂᵃᵗ, Ψₐ.T, Ψₐ.p, Ψₐ.q)
    cᵖᵐ = AtmosphericThermodynamics.cp_m(ℂᵃᵗ, Ψₐ.q) # moist heat capacity

    @inbounds begin
        interface_fluxes.latent_heat[i, j, 1]   = - ρᵃᵗ * ℒ * u★ * q★
        interface_fluxes.sensible_heat[i, j, 1] = - ρᵃᵗ * cᵖᵐ * u★ * θ★
        interface_fluxes.water_vapor[i, j, 1]   = - ρᵃᵗ * u★ * q★
        interface_fluxes.x_momentum[i, j, 1]    = + ρᵃᵗ * τˣ
        interface_fluxes.y_momentum[i, j, 1]    = + ρᵃᵗ * τʸ

        interface_fluxes.friction_velocity[i, j, 1] = u★
        interface_fluxes.temperature_scale[i, j, 1] = θ★
        interface_fluxes.water_vapor_scale[i, j, 1] = q★

        # The exchange conductances of the same solve, for an implicit application of the fluxes
        interface_fluxes.momentum_conductance[i, j, 1] = ifelse(ΔU == 0, zero(ΔU), ρᵃᵗ * u★^2 / ΔU)
        interface_fluxes.heat_conductance[i, j, 1]     = ρᵃᵗ * cᵖᵐ * u★ * Ψⁱⁿ.fluxes.Ξθ
        interface_fluxes.vapor_conductance[i, j, 1]    = ρᵃᵗ * u★ * Ψⁱⁿ.fluxes.Ξq
    end

    return nothing
end
