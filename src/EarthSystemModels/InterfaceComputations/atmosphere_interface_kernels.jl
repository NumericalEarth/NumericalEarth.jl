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

Write the turbulent fluxes and characteristic scales of the converged interface state `Ψⁱⁿ` into `fluxes` at cell
`(i, j)`, the interface temperature `Tⁱⁿ` into `interface_temperature`, and the converged interface specific humidity
into `interface_specific_humidity`.
"""
@inline function store_interface_fluxes!(fluxes, interface_temperature, interface_specific_humidity, i, j,
                                         Ψⁱⁿ, Ψₐ, ℙₐ, Tⁱⁿ, formulation)
    @inbounds interface_temperature[i, j, 1] = Tⁱⁿ
    @inbounds interface_specific_humidity[i, j, 1] = Ψⁱⁿ.specific_humidity
    return store_interface_fluxes!(fluxes, i, j, Ψⁱⁿ, Ψₐ, ℙₐ, formulation)
end

@inline function store_interface_fluxes!(fluxes, i, j, Ψⁱⁿ, Ψₐ, ℙₐ, formulation)
    outputs = interface_fluxes(formulation, Ψⁱⁿ, Ψₐ, ℙₐ)

    @inbounds begin
        fluxes.latent_heat[i, j, 1]   = outputs.latent_heat
        fluxes.sensible_heat[i, j, 1] = outputs.sensible_heat
        fluxes.water_vapor[i, j, 1]   = outputs.water_vapor
        fluxes.x_momentum[i, j, 1]    = outputs.x_wind_stress
        fluxes.y_momentum[i, j, 1]    = outputs.y_wind_stress

        fluxes.friction_velocity[i, j, 1] = outputs.friction_velocity
        fluxes.temperature_scale[i, j, 1] = outputs.temperature_scale
        fluxes.water_vapor_scale[i, j, 1] = outputs.water_vapor_scale
        fluxes.temperature_transfer_coefficient[i, j, 1] = outputs.temperature_transfer_coefficient
        fluxes.water_vapor_transfer_coefficient[i, j, 1] = outputs.water_vapor_transfer_coefficient
    end

    return nothing
end
