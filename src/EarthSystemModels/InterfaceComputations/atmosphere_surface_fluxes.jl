#####
##### Fluxes between an atmosphere and the surface below it, at one point
#####

""" Open water, the surface of an ocean. """
struct WaterSurface end

""" The top of sea ice. """
struct IceSurface end

""" Bare or vegetated land. """
struct LandSurface end

@inline latent_heat(surface, ℂᵃᵗ, Tᵃᵗ)      = AtmosphericThermodynamics.latent_heat_vapor(ℂᵃᵗ, Tᵃᵗ)
@inline latent_heat(::IceSurface, ℂᵃᵗ, Tᵃᵗ) = AtmosphericThermodynamics.latent_heat_sublim(ℂᵃᵗ, Tᵃᵗ)

"""
$(TYPEDSIGNATURES)

The turbulent fluxes of the converged interface state `Ψⁱⁿ` under the atmosphere state `Ψₐ` with properties `ℙₐ`,
with the similarity scales and the transfer coefficients they come from. The sign convention is `+` for cooling of
the interface and `-` for heating.
"""
@inline function interface_fluxes(f::InterfaceFormulation, Ψⁱⁿ, Ψₐ, ℙₐ)
    ℂᵃᵗ = ℙₐ.thermodynamics_parameters
    u★  = Ψⁱⁿ.fluxes.u★
    θ★  = Ψⁱⁿ.fluxes.θ★
    q★  = Ψⁱⁿ.fluxes.q★

    Δu, Δv = velocity_difference(f.velocity_difference, Ψₐ, Ψⁱⁿ)
    ΔU     = sqrt(Δu^2 + Δv^2)
    τˣ     = ifelse(ΔU == 0, zero(ΔU), - u★^2 * Δu / ΔU)
    τʸ     = ifelse(ΔU == 0, zero(ΔU), - u★^2 * Δv / ΔU)

    ρᵃᵗ = AtmosphericThermodynamics.air_density(ℂᵃᵗ, Ψₐ.T, Ψₐ.p, Ψₐ.q)
    cᵖᵐ = AtmosphericThermodynamics.cp_m(ℂᵃᵗ, Ψₐ.q)
    ℒ   = latent_heat(f.surface, ℂᵃᵗ, Ψₐ.T)

    return (sensible_heat                    = - ρᵃᵗ * cᵖᵐ * u★ * θ★,
            latent_heat                      = - ρᵃᵗ * ℒ * u★ * q★,
            water_vapor                      = - ρᵃᵗ * u★ * q★,
            x_wind_stress                    = + ρᵃᵗ * τˣ,
            y_wind_stress                    = + ρᵃᵗ * τʸ,
            friction_velocity                = u★,
            temperature_scale                = θ★,
            water_vapor_scale                = q★,
            temperature_transfer_coefficient = Ψⁱⁿ.fluxes.Ξθ,
            water_vapor_transfer_coefficient = Ψⁱⁿ.fluxes.Ξq)
end

#####
##### The radiation of a surface
#####

"""
    surface_albedo(albedo, point, T, inputs)

The albedo of the model `albedo` at `point` (`λ, φ, t`) for a surface at temperature `T` (K), given the `inputs` of the
coupling there.
"""
@inline surface_albedo(α::Number, point, T, inputs) = α

"""
    surface_emissivity(emissivity, point, inputs)

The emissivity of the model `emissivity` at `point`, given the `inputs` of the coupling there.
"""
@inline surface_emissivity(ϵ::Number, point, inputs) = ϵ

# The Stefan–Boltzmann constant, the surface's albedo and emissivity, and the downwelling radiation (positive upward)
@inline radiation_state(::Nothing, T, point, inputs) = (σ = zero(T), α = zero(T), ϵ = zero(T), ℐꜜˢʷ = zero(T), ℐꜜˡʷ = zero(T))

@inline function radiation_state(properties, T, point, inputs)
    radiation = inputs.radiation
    return (σ    = radiation.σ,
            α    = surface_albedo(properties.albedo, point, T, inputs),
            ϵ    = surface_emissivity(properties.emissivity, point, inputs),
            ℐꜜˢʷ = radiation.ℐꜜˢʷ,
            ℐꜜˡʷ = radiation.ℐꜜˡʷ)
end

# The radiative balance of a surface at temperature `T` of albedo `α` and emissivity `ϵ`, positive upward.
@inline radiative_outputs(Ψᵣ, T, α, ϵ) = (upwelling_longwave    = Ψᵣ.σ * ϵ * T^4,
                                          absorbed_longwave     = ϵ * Ψᵣ.ℐꜜˡʷ,
                                          transmitted_shortwave = (1 - α) * Ψᵣ.ℐꜜˢʷ,
                                          reflected_shortwave   = - α * Ψᵣ.ℐꜜˢʷ)

#####
##### The interface state of each surface
#####

"""
$(TYPEDSIGNATURES)

The converged interface state over `surface` under the atmosphere state `Ψₐ`, from the `inputs` at `point` (`λ, φ, t`):
the atmosphere's properties (`upper`), the surface's values (`lower`), the ocean below sea ice (`base`), and the
Stefan–Boltzmann constant and the downwelling radiation (`radiation`).
"""
@inline function interface_state(::WaterSurface, f, Ψₐ, inputs, point)
    ℙₐ    = inputs.upper
    ocean = inputs.lower
    T     = convert_to_kelvin(ocean.temperature_units, ocean.temperature)
    S     = ocean.salinity
    FT    = typeof(T)

    ℂᵃᵗ = ℙₐ.thermodynamics_parameters
    u★  = convert(FT, 1e-4)
    q   = surface_specific_humidity(specific_humidity_formulation(f.state), ℂᵃᵗ, Ψₐ.p, T, S)
    Ψ₀  = AirSeaInterfaceState(u★, u★, u★, ocean.x_velocity, ocean.y_velocity, T, S, q)
    Ψᵢ  = merge(ocean, (; T, S))
    Ψᵣ  = radiation_state(f.radiative_properties, T, point, inputs)

    return compute_interface_state(f, Ψ₀, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ocean)
end

@inline function interface_state(::IceSurface, f, Ψₐ, inputs, point)
    ℙₐ    = inputs.upper
    ice   = inputs.lower
    ocean = inputs.base
    Tⁱⁿ   = convert_to_kelvin(ice.temperature_units, ice.temperature)
    Tᵒᶜ   = convert_to_kelvin(ocean.temperature_units, ocean.temperature)
    Sᵒᶜ   = ocean.salinity
    FT    = typeof(Tⁱⁿ)

    if ice.area_fraction == 0
        # No ice: the interface is at rest at the freezing point of the ocean below
        Tᶠ  = convert_to_kelvin(ice.temperature_units, melting_temperature(ice.liquidus, Sᵒᶜ))
        Ψⁱⁿ = AirIceInterfaceState(zero(FT), zero(FT), zero(FT), zero(FT), zero(FT), Tᶠ, zero(FT))
    else
        # Ice: the balance starts from the stored surface temperature of the ice
        ℂᵃᵗ = ℙₐ.thermodynamics_parameters
        u★  = convert(FT, 1f-4)
        q   = surface_specific_humidity(specific_humidity_formulation(f.state), ℂᵃᵗ, Ψₐ.p, Tⁱⁿ, Sᵒᶜ)
        Ψ₀  = AirIceInterfaceState(u★, u★, u★, zero(FT), zero(FT), Tⁱⁿ, convert(FT, q))
        Ψᵢ  = (u  = zero(FT),
               v  = zero(FT),
               T  = Tᵒᶜ,
               S  = Sᵒᶜ,
               hi = ice.ice_thickness,
               hs = ice.snow_thickness,
               hc = ice.ice_consolidation_thickness)
        Ψᵣ  = radiation_state(f.radiative_properties, Tⁱⁿ, point, inputs)
        Ψⁱⁿ = compute_interface_state(f, Ψ₀, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ice)
    end

    return Ψⁱⁿ
end
