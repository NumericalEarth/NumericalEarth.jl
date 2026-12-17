#####
##### The altitude correction of the atmosphere state a surface sees, at one point
#####

"""
    AltitudeCorrection(surface_elevation, atmosphere_elevation; lapse_rate = 6.5e-3)

A moist-environmental lapse-rate correction of the near-surface atmosphere state for the difference between the
elevation of the surface (`surface_elevation`) and the elevation the atmosphere data assumes (`atmosphere_elevation`),
both numbers, fields or `FieldTimeSeries` on the exchange grid. A parameter of `AtmosphereSurfaceFluxes`
(`altitude_correction`), it lifts the atmosphere state the surface sees before the flux solve,

```math
T ← T − Γ\\,δz, \\qquad p ← p\\,\\exp\\!\\left(\\frac{-g\\,δz}{Rᵈ\\,\\bar{T}}\\right), \\qquad \\bar{T} = T − Γ\\,δz/2,
```

with `δz = surface_elevation − atmosphere_elevation`, `Γ = lapse_rate`, `g` and `Rᵈ` the atmosphere's, and the
specific humidity conserved (adiabatic lifting conserves `q`).
"""
struct AltitudeCorrection{S, A, FT}
    surface_elevation    :: S
    atmosphere_elevation :: A
    lapse_rate           :: FT
end

AltitudeCorrection(surface_elevation, atmosphere_elevation; lapse_rate = 6.5e-3) =
    AltitudeCorrection(surface_elevation, atmosphere_elevation, lapse_rate)

Adapt.@adapt_structure AltitudeCorrection

@inline local_interface_formulation(c::AltitudeCorrection, i, j, grid, time) =
    AltitudeCorrection(state2dindex(c.surface_elevation,    i, j, grid, time),
                       state2dindex(c.atmosphere_elevation, i, j, grid, time),
                       c.lapse_rate)

@inline lifted_atmosphere_state(::Nothing, Ψₐ, ℙₐ) = Ψₐ

@inline function lifted_atmosphere_state(c::AltitudeCorrection, Ψₐ, ℙₐ)
    FT = typeof(Ψₐ.T)
    δz = convert(FT, c.surface_elevation) - convert(FT, c.atmosphere_elevation)
    ΔT = convert(FT, c.lapse_rate) * δz
    T₀ = Ψₐ.T
    T̄  = T₀ - ΔT / 2
    g  = convert(FT, ℙₐ.gravitational_acceleration)
    Rᵈ = convert(FT, AtmosphericThermodynamics.Parameters.R_d(ℙₐ.thermodynamics_parameters))
    p  = Ψₐ.p * exp(- g * δz / (Rᵈ * T̄))
    return merge(Ψₐ, (T = T₀ - ΔT, p = p))
end
