#####
##### The interface state as one root in the friction velocity
#####
##### A stationary surface layer satisfies the momentum relation u★ = Ξu(ζ, ℓ(u★, U)) U(u★, ζ), with the
##### roughness lengths ℓ and the bulk speed U, which includes gustiness, functions of u★ and ζ. At a given u★
##### the mismatch 1 − Ξu U / u★ rises with ζ, because Ξu and the gustiness both fall with ζ, so one stability
##### Z(u★) satisfies the relation whatever the roughness and gustiness. At a given ζ the relation is an equation
##### for u★ with u★ on both sides, which in still air, where U is all gustiness and ℓ depends on u★, has several
##### roots or none: u★ is not a function of ζ. So the unknown is x = log u★:
#####
#####   1. Z(u★) is the root of the momentum mismatch, which involves no interface temperature or humidity.
#####   2. The interface at u★ and the scalar transfer coefficients at Z(u★) has the temperature that closes the
#####      skin energy budget, found by Newton iteration, or the bulk temperature.
#####   3. Its fluxes imply the stability ζ★ = ϰ Δhᵈ b★ / u★².
#####
##### The interface state is the root of asinh(ζ★) − asinh(Z) in x. Stabilities are compared and searched as
##### ξ = asinh(ζ), which is ζ near neutral and logarithmic in the free-convective and very stable limits.
#####
##### The residuals are callable structs and the state of the outer search is passed through the root finder,
##### so that nothing is captured or allocated.
#####

struct FrictionVelocityRootSolver{S}
    stop_criteria :: S
end

"""
$(TYPEDSIGNATURES)

Return a solver for the interface state that searches for the friction velocity `u★` at which the stability of
the surface layer is the stability that the interface fluxes imply, with every search stopped by
`ConvergenceStopCriteria(tolerance, maxiter)`. `FrictionVelocityRootSolver(stop_criteria)` wraps other stop
criteria. Select it by passing it as the `solver_stop_criteria` of `SimilarityTheoryFluxes`.

At each `u★`, an interface with a sea-ice `SkinTemperature` or with a massless `EnergyBalanceTemperature` over
land has the temperature that closes its surface energy budget, and an interface with a `BulkTemperature` has
that temperature. Interfaces with any other state, such as a prognostic skin or a `CanopyInterface`, are solved
by fixed-point iteration, with the same stop criteria.

A massless `EnergyBalanceTemperature` over land is solved by this search whatever the stop criteria of its
`SimilarityTheoryFluxes`, because the fixed point does not close its energy budget in calm air.

Example
========

```jldoctest
using NumericalEarth
using NumericalEarth.EarthSystemModels.InterfaceComputations: FrictionVelocityRootSolver

fluxes = SimilarityTheoryFluxes(solver_stop_criteria = FrictionVelocityRootSolver(maxiter=50))
fluxes.solver_stop_criteria

# output
FrictionVelocityRootSolver(ConvergenceStopCriteria{Float64})
```
"""
FrictionVelocityRootSolver(FT::DataType = Oceananigans.defaults.FloatType; tolerance = 1e-8, maxiter = 100) =
    FrictionVelocityRootSolver(ConvergenceStopCriteria(convert(FT, tolerance), maxiter))

Base.summary(s::FrictionVelocityRootSolver) = string("FrictionVelocityRootSolver(", summary(s.stop_criteria), ")")
Base.show(io::IO, s::FrictionVelocityRootSolver) = print(io, summary(s))

@inline bracketing(xᵃ, xᵇ, iteration, s::FrictionVelocityRootSolver) = bracketing(xᵃ, xᵇ, iteration, s.stop_criteria)
@inline iterating(Ψⁿ, Ψ⁻, iteration, s::FrictionVelocityRootSolver) = iterating(Ψⁿ, Ψ⁻, iteration, s.stop_criteria)
@inline converges_to_tolerance(s::FrictionVelocityRootSolver) = converges_to_tolerance(s.stop_criteria)

const RootSolvedFluxes = SimilarityTheoryFluxes{<:Any, <:Any, <:Any, <:Any, <:Any, <:FrictionVelocityRootSolver}

#####
##### The range of stability parameters
#####

# The stability parameters between which a stability function changes: `BoundedStabilityFunction`s are constant
# outside finite bounds.
@inline stability_parameter_bounds(ψ, FT) = convert(FT, -Inf), convert(FT, Inf)

@inline stability_parameter_bounds(ψ::BoundedStabilityFunction, FT) =
    - convert(FT, ψ.unstable.maximum_stability_parameter), convert(FT, ψ.stable.maximum_stability_parameter)

# Whether the bulk speed changes with the surface buoyancy flux.
@inline depends_on_buoyancy_flux(::Union{Nothing, Number}) = false
@inline depends_on_buoyancy_flux(subgrid_velocities) = true
@inline depends_on_buoyancy_flux(sv::SubgridVelocityCorrection) = depends_on_buoyancy_flux(sv.convective)

# The stability parameters between which the momentum relation changes, no wider than ±10⁶. Past the bounds of
# the stability functions it changes only through a gustiness that depends on the buoyancy flux, which is
# positive past the unstable bound.
@inline function stability_search_limits(fluxes, FT)
    ζᵐⁱⁿ, ζᵐᵃˣ = stability_parameter_bounds(fluxes.stability_functions.momentum, FT)
    ζʷ = convert(FT, 1e6)
    gusty = depends_on_buoyancy_flux(fluxes.subgrid_velocities)
    return ifelse(gusty, -ζʷ, max(ζᵐⁱⁿ, -ζʷ)), min(ζᵐᵃˣ, ζʷ)
end

#####
##### Root finder
#####

# Whether a residual, a difference of quantities of order one, is above both the tolerance and its rounding error.
@inline unconverged(fx, stop_criteria) = (abs(fx) > 16 * eps(typeof(fx))) & bracketing(zero(fx), fx, 0, stop_criteria)

# Whether the secant point of the last two trials can be returned unevaluated: the product of their residuals
# is within the tolerance, which bounds the residual of the secant point of a converging search, and the secant
# step is no longer than the last step.
@inline polishable(x, fx, x⁻, f⁻, slope, stop_criteria) =
    !unconverged(fx * f⁻, stop_criteria) & (slope > 0) & (abs(fx) ≤ slope * abs(x - x⁻))

# Root of f, which is negative below its root and positive above it, on [xᵐⁱⁿ, xᵐᵃˣ]. `f(x, state)` returns the
# residual and the next state, and `first_step(f(x), state)` the distance from the first trial x to the second.
# Each further trial is the secant point of the last two. Before two trials bracket the root it moves by at most
# `growth` times their distance. Inside a bracket [a, b], a secant point that leaves the bracket or does not
# halve the step of two trials ago is replaced by the midpoint, as in Dekker's and Brent's methods. Returns the
# last trial, its residual, the slope of the last secant, and the state. A limit that does not bracket the root
# is returned with its residual. With `polish`, the search stops once the last two trials are `polishable`, and
# returns their secant point unevaluated.
@inline function bracketed_root(f::F, x, state, first_step::D, xᵐⁱⁿ, xᵐᵃˣ, growth, stop_criteria, polish) where {F, D}
    fx, state = f(x, state)
    slope = oftype(fx, NaN)
    unconverged(fx, stop_criteria) || return x, fx, slope, state
    x⁻, f⁻ = x, fx
    x = clamp(x⁻ + first_step(f⁻, state), xᵐⁱⁿ, xᵐᵃˣ)
    x == x⁻ && return x, fx, slope, state
    fx, state = f(x, state)
    slope = (fx - f⁻) / (x - x⁻)
    a = ifelse(f⁻ < 0, x⁻, ifelse(fx < 0, x, oftype(x, -Inf))) # the largest trial below the root
    b = ifelse(f⁻ > 0, x⁻, ifelse(fx > 0, x, oftype(x, Inf)))  # the smallest trial above it
    Δ⁻ = oftype(x, Inf) # the step before the last
    n = 2
    while unconverged(fx, stop_criteria) & !(polish & polishable(x, fx, x⁻, f⁻, slope, stop_criteria)) &
          bracketing(x⁻, x, n, stop_criteria) & (!isfinite(b - a) | bracketing(a, b, n, stop_criteria))
        Δ  = abs(x - x⁻)
        xˢ = x - fx / slope
        bracketed = isfinite(a) & isfinite(b)
        safe = (xˢ > a) & (xˢ < b) & (abs(xˢ - x) < Δ⁻ / 2)
        d  = - sign(fx) # without a bracket the last trial is the nearest to the root
        Δˢ = ifelse(d * (xˢ - x) > 0, clamp(d * (xˢ - x), Δ / 8, growth * Δ), Δ)
        xⁿ = ifelse(bracketed, ifelse(safe, xˢ, (a + b) / 2), clamp(x + d * Δˢ, xᵐⁱⁿ, xᵐᵃˣ))
        (!bracketed & (xⁿ == x)) && return x, fx, slope, state
        fⁿ, state = f(xⁿ, state)
        slope = (fⁿ - fx) / (xⁿ - x)
        x⁻, f⁻, x, fx, Δ⁻ = x, fx, xⁿ, fⁿ, Δ
        a = ifelse((fx < 0) & (x > a), x, a)
        b = ifelse((fx > 0) & (x < b), x, b)
        n += 1
    end
    polished = polish & unconverged(fx, stop_criteria) & polishable(x, fx, x⁻, f⁻, slope, stop_criteria)
    xᵖ = clamp(x - fx / slope, max(a, xᵐⁱⁿ), min(b, xᵐᵃˣ))
    return ifelse(polished, xᵖ, x), ifelse(polished, zero(fx), fx), slope, state
end

#####
##### Transfer coefficients, momentum and scalars apart
#####

@inline function momentum_transfer_coefficient(fluxes, u★, U, L, Tⁱⁿ, Δh, ℂᵃᵗ)
    ψ   = fluxes.stability_functions.momentum
    ℓu₀ = roughness_length(fluxes.roughness_lengths.momentum, u★, U, ℂᵃᵗ, Tⁱⁿ)
    Δhᵈ = Δh - fluxes.zero_plane_displacement
    L   = bounded_obukhov_length(ψ, Δhᵈ, L)
    return fluxes.von_karman_constant / similarity_profile(fluxes.similarity_form, ψ, Δhᵈ, ℓu₀, L)
end

@inline function scalar_transfer_coefficients(fluxes, u★, U, L, Tⁱⁿ, Δh, ℂᵃᵗ)
    ψ   = fluxes.stability_functions
    ℓ   = fluxes.roughness_lengths
    ℓu₀ = roughness_length(ℓ.momentum, u★, U, ℂᵃᵗ, Tⁱⁿ)
    ℓq₀ = roughness_length(ℓ.water_vapor, ℓu₀, u★, U, ℂᵃᵗ, Tⁱⁿ)
    ℓθ₀ = roughness_length(ℓ.temperature, ℓu₀, u★, U, ℂᵃᵗ, Tⁱⁿ)
    Δhᵈ = Δh - fluxes.zero_plane_displacement
    L   = bounded_obukhov_length(ψ.momentum, Δhᵈ, L)
    ϰ   = fluxes.von_karman_constant
    return ϰ / similarity_profile(fluxes.similarity_form, ψ.temperature, Δhᵈ, ℓθ₀, L),
           ϰ / similarity_profile(fluxes.similarity_form, ψ.water_vapor, Δhᵈ, ℓq₀, L)
end

#####
##### Inner search: the stability of a stationary layer with friction velocity u★
#####

# The relative momentum mismatch m(ξ) = 1 − Ξu U / u★ of a layer with friction velocity u★ and stability
# ζ = sinh(ξ), with the buoyancy scale b★ = ζ u★² / (ϰ Δhᵈ) in the gustiness. m rises with ξ.
struct MomentumMismatch{FT, F, H, Z, C}
    u★     :: FT
    Tʳ     :: FT # the temperature that sets the viscosity in the roughness lengths
    ΔU     :: FT
    Δhᵈ    :: FT
    fluxes :: F
    h_bℓ   :: H
    z      :: Z
    ℂᵃᵗ    :: C
end

@inline function bulk_speed(m::MomentumMismatch{FT}, ζ) where FT
    b★ = ζ * m.u★^2 / (m.fluxes.von_karman_constant * m.Δhᵈ)
    return convert(FT, sqrt(m.ΔU^2 + vsgs²(m.fluxes.subgrid_velocities, m.u★, b★, m.h_bℓ)))
end

@inline function (m::MomentumMismatch{FT})(ξ, state) where FT
    ζ  = sinh(ξ)
    U  = bulk_speed(m, ζ)
    Ξu = momentum_transfer_coefficient(m.fluxes, m.u★, U, m.Δhᵈ / ζ, m.Tʳ, m.z, m.ℂᵃᵗ)
    return convert(FT, 1 - Ξu * U / m.u★), state
end

# The Newton step from a slope of an earlier search. dm/dξ is of order one near neutral.
struct NewtonFirstStep{FT}
    slope :: FT
end

@inline (step::NewtonFirstStep)(m⁰, state) = - m⁰ / ifelse(step.slope > 0, step.slope, one(step.slope))

# The stability Z at which a surface layer with friction velocity u★ is stationary, as ξ = asinh(Z): the root of
# the momentum mismatch, searched from ξ⁰ with a first step that takes dm/dξ = `slope`. Where the mismatch has
# no root between the limits, ξ is the Newton step past the limit, which continues the stationary stabilities
# smoothly. Also returns Z, the bulk speed, and dm/dξ.
@inline function stability_at_friction_velocity(u★, ξ⁰, slope, Tʳ, r)
    fluxes = r.ℙⁱⁿ.turbulent_fluxes
    stop_criteria = fluxes.solver_stop_criteria
    m = MomentumMismatch(u★, Tʳ, r.ΔU, r.Δhᵈ, fluxes, r.Ψₐ.h_bℓ, r.Ψₐ.z, r.ℙₐ.thermodynamics_parameters)

    ξ⁰ = clamp(ξ⁰, r.ξᵐⁱⁿ, r.ξᵐᵃˣ)
    ξ, mᶻ, last_slope, _ = bracketed_root(m, ξ⁰, nothing, NewtonFirstStep(slope), r.ξᵐⁱⁿ, r.ξᵐᵃˣ, 100, stop_criteria, true)
    slope = ifelse(last_slope > 0, last_slope, slope)
    ζ = sinh(ξ)

    if unconverged(mᶻ, stop_criteria) & ((ξ == r.ξᵐⁱⁿ) | (ξ == r.ξᵐᵃˣ)) # no stationary layer
        δ = ifelse(ξ == r.ξᵐⁱⁿ, 1, -1) * sqrt(sqrt(eps(ξ))) # the slope at the limit is taken from inside
        mᵟ, _ = m(ξ + δ, nothing)
        ξ -= mᶻ / max((mᵟ - mᶻ) / δ, sqrt(eps(ξ)))
    end

    return ξ, ζ, bulk_speed(m, ζ), slope
end

#####
##### The interface at a friction velocity and scalar transfer coefficients
#####

# A bulk temperature is held.
@inline skin_temperature_at_conductance(::BulkTemperature, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙⁱⁿ, ℙₐ, ℙᵢ) = Ψⁱⁿ.temperature

# The massless land skin.
@inline skin_energy_balance(t::EnergyBalanceTemperature, T, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ, ℙᵢ) =
    skin_energy_imbalance(T, t, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ)

@inline skin_temperature_at_conductance(t::EnergyBalanceTemperature, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ, ℙᵢ) =
    energy_balance_temperature(t, convert(eltype(Ψⁱⁿ), Inf), Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ, ℙᵢ)

# The massless sea-ice skin conducts to the ice base, at the melting temperature of the ocean beneath, through
# the thermal resistance R of the ice and its snow.
const SeaIceSkinTemperature = SkinTemperature{<:Union{ClimaSeaIce.ConductiveFlux,
                                                      ClimaSeaIce.SeaIceThermodynamics.IceSnowConductiveFlux}}

@inline sea_ice_thermal_resistance(F::ClimaSeaIce.ConductiveFlux, Ψᵢ) = thermal_resistance(F, Ψᵢ.hi)
@inline sea_ice_thermal_resistance(F::ClimaSeaIce.SeaIceThermodynamics.IceSnowConductiveFlux, Ψᵢ) =
    thermal_resistance(F, Ψᵢ.hi, Ψᵢ.hs)

@inline function sea_ice_base_temperature(Ψᵢ, ℙᵢ, FT)
    Tᵇ = ClimaSeaIce.SeaIceThermodynamics.melting_temperature(ℙᵢ.liquidus, Ψᵢ.S)
    return convert(FT, convert_to_kelvin(ℙᵢ.temperature_units, Tᵇ))
end

@inline function skin_energy_balance(st::SeaIceSkinTemperature, T, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙⁱⁿ, ℙₐ, ℙᵢ)
    FT = eltype(Ψⁱⁿ)
    R  = sea_ice_thermal_resistance(st.internal_flux, Ψᵢ)
    Λ  = convert(FT, ifelse(R > 0, 1 / R, zero(R)))
    Tᵇ = sea_ice_base_temperature(Ψᵢ, ℙᵢ, FT)
    return conductive_skin_energy_imbalance(T, Λ, Tᵇ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙⁱⁿ, ℙₐ)
end

# The skin is no warmer than the melting temperature of fresh ice, where the budget's surplus melts the
# surface. Unconsolidated ice is at its base temperature.
@inline function skin_temperature_at_conductance(st::SeaIceSkinTemperature, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙⁱⁿ, ℙₐ, ℙᵢ)
    FT = eltype(Ψⁱⁿ)
    Tᵐ = convert(FT, convert_to_kelvin(ℙᵢ.temperature_units, ℙᵢ.liquidus.freshwater_melting_temperature))
    T  = energy_balance_temperature(st, Tᵐ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙⁱⁿ, ℙₐ, ℙᵢ)
    return ifelse(Ψᵢ.hi ≥ Ψᵢ.hc, T, sea_ice_base_temperature(Ψᵢ, ℙᵢ, FT))
end

# Newton iteration for the root of the skin energy imbalance F(T) at fixed conductances, no warmer than Tᵐᵃˣ.
# A step is at most 25 K, toward the root where F does not fall with T, and the midpoint of the temperatures
# that bracket the root where it leaves them. It stops once the error of the step just taken, which is
# quadratic in the previous step, is within the tolerance.
@inline function energy_balance_temperature(t, Tᵐᵃˣ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙⁱⁿ, ℙₐ, ℙᵢ)
    FT = eltype(Ψⁱⁿ)
    stop_criteria = ℙⁱⁿ.turbulent_fluxes.solver_stop_criteria
    T  = min(Ψⁱⁿ.temperature, Tᵐᵃˣ)
    Tᵃ, Tᵇ = convert(FT, -Inf), convert(FT, Inf) # F(Tᵃ) > 0 > F(Tᵇ)
    ΔT = convert(FT, 25)
    n  = 0
    while bracketing(zero(FT), ΔT^2 / 10, n, stop_criteria)
        F, Σg = skin_energy_balance(t, T, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙⁱⁿ, ℙₐ, ℙᵢ)
        Tᵃ = ifelse(F > 0, T, Tᵃ)
        Tᵇ = ifelse(F < 0, T, Tᵇ)
        Tⁿ = T + ifelse(Σg > 0, clamp(F / Σg, -25, 25), 25 * sign(F))
        Tⁿ = ifelse(((Tⁿ > Tᵃ) & (Tⁿ < Tᵇ)) | (Tⁿ == T), Tⁿ, (Tᵃ + Tᵇ) / 2)
        Tⁿ = convert(FT, min(Tⁿ, Tᵐᵃˣ))
        ΔT = Tⁿ - T
        T  = Tⁿ
        n += 1
    end
    return T
end

# The interface at friction velocity u★ and scalar transfer coefficients Ξθ and Ξq: its temperature, the
# humidity there, and the scales they give.
@inline function interface_state_at_conductance(t, u★, Ξθ, Ξq, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ)
    FT = eltype(Ψⁱⁿ)
    scales = InterfaceFluxScales(convert(FT, u★), Ψⁱⁿ.fluxes.θ★, Ψⁱⁿ.fluxes.q★, convert(FT, Ξθ), convert(FT, Ξq))
    Ψⁱⁿ = rebuild_interface_state(Ψⁱⁿ, scales, Ψⁱⁿ.temperature, Ψⁱⁿ.specific_humidity)
    T = skin_temperature_at_conductance(t, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙⁱⁿ, ℙₐ, ℙᵢ)
    q = compute_interface_humidity(specific_humidity_formulation(ℙⁱⁿ.state), T, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ)
    return rebuild_interface_state(Ψⁱⁿ, Ψₐ, ℙₐ, T, q)
end

#####
##### Outer search: the friction velocity at which the interface implies the stability of its stationary layer
#####

# Outer residual at x = log u★: the stability the interface implies less the stability of the stationary layer,
# both as ξ = asinh(ζ). Negative where u★ is too small. The state of the search is the latest trial: its
# interface state Ψ, x, ξ, and dm/dξ, and the x, ξ and temperature of the trial before it.
struct InterfaceStabilityResidual{T, P, A, I, R, PA, PI, FT}
    temperature_formulation :: T
    ℙⁱⁿ  :: P
    Ψₐ   :: A
    Ψᵢ   :: I
    Ψᵣ   :: R
    ℙₐ   :: PA
    ℙᵢ   :: PI
    ΔU   :: FT
    Δhᵈ  :: FT
    ζᵐⁱⁿ :: FT
    ζᵐᵃˣ :: FT
    ξᵐⁱⁿ :: FT
    ξᵐᵃˣ :: FT
end

@inline function (r::InterfaceStabilityResidual)(x::FT, state) where FT
    fluxes = r.ℙⁱⁿ.turbulent_fluxes
    ℂᵃᵗ = r.ℙₐ.thermodynamics_parameters
    ϰ   = fluxes.von_karman_constant
    u★  = exp(x)

    Ψ, x⁻, ξ⁻, slope, x⁻⁻, ξ⁻⁻, T⁻⁻ = state
    T⁻ = Ψ.temperature

    # The stability and the temperature start from the line through the last two trials.
    w  = ifelse(isfinite(x⁻⁻) & (x⁻ != x⁻⁻), (x - x⁻) / (x⁻ - x⁻⁻), zero(FT))
    ξ, ζ, U, slope = stability_at_friction_velocity(u★, ξ⁻ + w * (ξ⁻ - ξ⁻⁻), slope, T⁻, r)
    Ξθ, Ξq = scalar_transfer_coefficients(fluxes, u★, U, r.Δhᵈ / ζ, T⁻, r.Ψₐ.z, ℂᵃᵗ)
    T⁰ = ifelse(abs(w) < 1, T⁻ + w * (T⁻ - T⁻⁻), T⁻)
    Ψ  = rebuild_interface_state(Ψ, Ψ.fluxes, T⁰, Ψ.specific_humidity)
    Ψ  = interface_state_at_conductance(r.temperature_formulation, u★, Ξθ, Ξq, r.ℙⁱⁿ, Ψ, r.Ψₐ, r.Ψᵢ, r.Ψᵣ, r.ℙₐ, r.ℙᵢ)

    b★ = buoyancy_scale(Ψ.fluxes.θ★, Ψ.fluxes.q★, ℂᵃᵗ, Ψ.temperature, Ψ.specific_humidity, r.ℙₐ.gravitational_acceleration)
    ζ★ = clamp(convert(FT, ϰ * r.Δhᵈ * b★ / u★^2), r.ζᵐⁱⁿ, r.ζᵐᵃˣ)

    return asinh(ζ★) - ξ, (Ψ, x, clamp(ξ, r.ξᵐⁱⁿ, r.ξᵐᵃˣ), slope, x⁻, ξ⁻, T⁻)
end

# Second trial: the friction velocity the fluxes of the first imply, where that lies on the side of the root,
# between 0.05 and 3 in x from the first.
struct ImpliedFrictionVelocityStep{R}
    residual :: R
end

@inline function (step::ImpliedFrictionVelocityStep)(first_residual::FT, state) where FT
    r = step.residual
    fluxes = r.ℙⁱⁿ.turbulent_fluxes
    ℂᵃᵗ = r.ℙₐ.thermodynamics_parameters
    ϰ   = fluxes.von_karman_constant
    Ψ, x = state[1], state[2]
    u★ = exp(x)
    b★ = buoyancy_scale(Ψ.fluxes.θ★, Ψ.fluxes.q★, ℂᵃᵗ, Ψ.temperature, Ψ.specific_humidity, r.ℙₐ.gravitational_acceleration)
    U  = sqrt(r.ΔU^2 + vsgs²(fluxes.subgrid_velocities, u★, b★, r.Ψₐ.h_bℓ))
    Ξu = momentum_transfer_coefficient(fluxes, u★, U, monin_obukhov_length(u★, b★, ϰ), Ψ.temperature, r.Ψₐ.z, ℂᵃᵗ)
    δ  = convert(FT, log(Ξu * U / u★))
    return - sign(first_residual) * clamp(- sign(first_residual) * δ, convert(FT, 0.05), convert(FT, 3))
end

# The interface state with temperature formulation `t`, searched over friction velocities from 10⁻⁸ to 10² m s⁻¹.
@inline function friction_velocity_root_interface_state(t, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ)
    FT     = eltype(Ψⁱⁿ)
    ℂᵃᵗ    = ℙₐ.thermodynamics_parameters
    fluxes = ℙⁱⁿ.turbulent_fluxes
    Δhᵈ    = convert(FT, Ψₐ.z - fluxes.zero_plane_displacement)
    Δu, Δv = velocity_difference(ℙⁱⁿ.velocity_difference, Ψₐ, Ψⁱⁿ)
    ΔU     = convert(FT, sqrt(Δu^2 + Δv^2))

    ζᵐⁱⁿ, ζᵐᵃˣ = stability_search_limits(fluxes, FT)
    residual = InterfaceStabilityResidual(t, ℙⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ, ΔU, Δhᵈ, ζᵐⁱⁿ, ζᵐᵃˣ, asinh(ζᵐⁱⁿ), asinh(ζᵐᵃˣ))
    state = (Ψⁱⁿ, zero(FT), zero(FT), convert(FT, NaN), convert(FT, NaN), zero(FT), Ψⁱⁿ.temperature)

    # First trial: the neutral friction velocity with the roughness lengths at u★ = U / 20.
    U⁰  = convert(FT, sqrt(ΔU^2 + vsgs²(fluxes.subgrid_velocities, zero(FT), zero(FT), Ψₐ.h_bℓ)))
    Ξu⁰ = momentum_transfer_coefficient(fluxes, U⁰ / 20, U⁰, convert(FT, Inf), Ψⁱⁿ.temperature, Ψₐ.z, ℂᵃᵗ)
    u★⁰ = convert(FT, max(Ξu⁰ * U⁰, convert(FT, 1e-3)))

    _, _, _, state = bracketed_root(residual, log(u★⁰), state, ImpliedFrictionVelocityStep(residual),
                                    convert(FT, log(1e-8)), convert(FT, log(1e2)), 4, fluxes.solver_stop_criteria, false)
    return state[1]
end

#####
##### Interfaces solved by the root search
#####

# A massless land skin is diagnosed by the root search whatever the stop criteria of its similarity fluxes, which
# stop every search. Other flux formulations keep the fixed point, as does a skin with a heat capacity, which is
# prognostic and held fixed.
@inline land_interface_state(t::EnergyBalanceTemperature{Nothing}, ℙⁱⁿ::InterfaceFormulation{<:SimilarityTheoryFluxes},
                             Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ) =
    friction_velocity_root_interface_state(t, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ, nothing)

@inline compute_interface_state(ℙⁱⁿ::InterfaceFormulation{<:RootSolvedFluxes}, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ, Δt = 0) =
    root_solved_interface_state(temperature_formulation(ℙⁱⁿ.state), ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ, Δt)

@inline root_solved_interface_state(t, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ, Δt) =
    fixed_point_interface_state(ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ, Δt)

@inline root_solved_interface_state(t::Union{BulkTemperature, SeaIceSkinTemperature}, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ, Δt) =
    friction_velocity_root_interface_state(t, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ)
