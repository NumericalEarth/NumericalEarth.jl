#####
##### The interface state as one root in the friction velocity
#####
##### A stationary surface layer with friction velocity u★ and stability ζ satisfies two relations:
#####
#####   1. ζ = ζ★ = ϰ Δhᵈ b★ / u★², the stability implied by the fluxes of the interface at u★ and the scalar
#####      transfer coefficients at ζ. The interface has the temperature that closes the skin energy budget,
#####      found by Newton iteration, or the bulk temperature.
#####   2. u★ = Ξu(ζ, ℓ(u★, U)) U, with the roughness lengths ℓ and the bulk speed U, which includes gustiness
#####      that depends on b★.
#####
##### At a given u★, ζ enters ζ★ only through the scalar transfer coefficients, and relation 1 has one root Z(u★).
##### The interface state is the root in x = log u★ of the momentum residual log(u★ / Ξu U) at Z(u★). Stabilities
##### are searched as ξ = asinh(ζ), which is ζ near neutral and logarithmic in the free-convective and very stable
##### limits.
#####
##### The residuals are callable structs and the state of each search is passed through the root finder, so
##### that nothing is captured or allocated.
#####

struct FrictionVelocityRootSolver{S}
    stop_criteria :: S
end

"""
$(TYPEDSIGNATURES)

Return a solver for the interface state that searches for the friction velocity `u★` that the momentum transfer
coefficient gives at the stability that the interface fluxes imply, with every search stopped by
`ConvergenceStopCriteria(tolerance, maxiter)`. `FrictionVelocityRootSolver(stop_criteria)` wraps other stop
criteria. Select it by passing it as the `solver_stop_criteria` of `SimilarityTheoryFluxes`.

At each `u★`, an interface with a sea-ice `SkinTemperature` or with a massless `EnergyBalanceTemperature` over
land has the temperature that closes its surface energy budget, and an interface with a `BulkTemperature` has
that temperature. Interfaces with any other state are solved by fixed-point iteration, with the same stop criteria.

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

# The stability parameters between which the surface layer changes, no wider than ±10⁶. Past the bounds of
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
# The zero is the second argument so that an infinite residual, where the bulk speed is zero, is unconverged.
@inline unconverged(fx, stop_criteria) = (abs(fx) > 16 * eps(typeof(fx))) & bracketing(fx, zero(fx), 0, stop_criteria)

# Root of f, which is negative below its root and positive above it, on [xᵐⁱⁿ, xᵐᵃˣ]. `f(x, state)` returns the
# residual and the next state. The second trial is the Newton step x − f(x) / slope from the first, and each
# further trial the secant point of the last two. Before two trials bracket the root it moves by at most 4 times
# their distance. Inside a bracket [a, b], a secant point that leaves the bracket or does not halve the step of
# two trials ago is replaced by the midpoint, as in Dekker's and Brent's methods. Returns the last trial, the
# slope of the last secant, and the state of the last trial, which is a limit where the limits do not bracket
# the root.
@inline function bracketed_root(f::F, x, slope, state, xᵐⁱⁿ, xᵐᵃˣ, stop_criteria) where F
    fx, state = f(x, state)
    unconverged(fx, stop_criteria) || return x, slope, state
    x⁻, f⁻ = x, fx
    x = clamp(x⁻ - f⁻ / slope, xᵐⁱⁿ, xᵐᵃˣ)
    x == x⁻ && return x, slope, state
    fx, state = f(x, state)
    slope = (fx - f⁻) / (x - x⁻)
    a = ifelse(f⁻ < 0, x⁻, ifelse(fx < 0, x, oftype(x, -Inf))) # the largest trial below the root
    b = ifelse(f⁻ > 0, x⁻, ifelse(fx > 0, x, oftype(x, Inf)))  # the smallest trial above it
    Δ⁻ = oftype(x, Inf) # the step before the last
    n = 2
    while unconverged(fx, stop_criteria) & bracketing(x⁻, x, n, stop_criteria) &
          (!isfinite(b - a) | bracketing(a, b, n, stop_criteria))
        Δ  = abs(x - x⁻)
        xˢ = x - fx / slope
        bracketed = isfinite(a) & isfinite(b)
        safe = (xˢ > a) & (xˢ < b) & (abs(xˢ - x) < Δ⁻ / 2)
        d  = - sign(fx) # without a bracket the last trial is the nearest to the root
        Δˢ = ifelse(d * (xˢ - x) > 0, min(d * (xˢ - x), 4Δ), Δ)
        xⁿ = ifelse(bracketed, ifelse(safe, xˢ, (a + b) / 2), clamp(x + d * Δˢ, xᵐⁱⁿ, xᵐᵃˣ))
        (!bracketed & (xⁿ == x)) && return x, slope, state
        fⁿ, state = f(xⁿ, state)
        slope = (fⁿ - fx) / (xⁿ - x)
        x⁻, f⁻, x, fx, Δ⁻ = x, fx, xⁿ, fⁿ, Δ
        a = ifelse((fx < 0) & (x > a), x, a)
        b = ifelse((fx > 0) & (x < b), x, b)
        n += 1
    end
    return x, slope, state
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
##### The stability that a friction velocity implies, and the momentum relation there
#####

# Outer residual at x = log u★: log(u★ / Ξu U), with Ξu and U at the stability Z(u★) and the buoyancy scale
# of its interface. Negative where u★ is too small. The state of the search is the latest trial: its interface
# state Ψ, x, ξ = asinh(Z) and the last secant slope of its stability search, and the x, ξ and temperature of
# the trial before it.
struct MomentumResidual{T, P, A, I, R, PA, PI, FT}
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

# Inner residual at ξ = asinh(ζ) for friction velocity u★: ξ − asinh(ζ★), with ζ★ implied by the interface at the
# scalar transfer coefficients of ζ and the bulk speed at b★ = ζ u★² / (ϰ Δhᵈ), and clamped to the search limits.
# The state is the interface state of the latest trial.
struct StabilityResidual{FT, R}
    u★ :: FT
    r  :: R
end

@inline function (s::StabilityResidual)(ξ::FT, Ψ) where FT
    r      = s.r
    u★     = s.u★
    fluxes = r.ℙⁱⁿ.turbulent_fluxes
    ℂᵃᵗ    = r.ℙₐ.thermodynamics_parameters
    ϰ      = fluxes.von_karman_constant
    ζ      = sinh(ξ)

    U  = sqrt(r.ΔU^2 + vsgs²(fluxes.subgrid_velocities, u★, ζ * u★^2 / (ϰ * r.Δhᵈ), r.Ψₐ.h_bℓ))
    Ξθ, Ξq = scalar_transfer_coefficients(fluxes, u★, U, r.Δhᵈ / ζ, Ψ.temperature, r.Ψₐ.z, ℂᵃᵗ)
    Ψ  = interface_state_at_conductance(r.temperature_formulation, u★, Ξθ, Ξq, r.ℙⁱⁿ, Ψ, r.Ψₐ, r.Ψᵢ, r.Ψᵣ, r.ℙₐ, r.ℙᵢ)
    b★ = buoyancy_scale(Ψ.fluxes.θ★, Ψ.fluxes.q★, ℂᵃᵗ, Ψ.temperature, Ψ.specific_humidity, r.ℙₐ.gravitational_acceleration)
    ζ★ = clamp(convert(FT, ϰ * r.Δhᵈ * b★ / u★^2), r.ζᵐⁱⁿ, r.ζᵐᵃˣ)

    return ξ - asinh(ζ★), Ψ
end

@inline function (r::MomentumResidual)(x::FT, state) where FT
    fluxes = r.ℙⁱⁿ.turbulent_fluxes
    ℂᵃᵗ = r.ℙₐ.thermodynamics_parameters
    u★  = exp(x)

    Ψ, x⁻, ξ⁻, x⁻⁻, ξ⁻⁻, T⁻⁻, s⁻ = state
    T⁻ = Ψ.temperature

    # The stability and the temperature start from the line through the last two trials.
    w  = ifelse(isfinite(x⁻⁻) & (x⁻ != x⁻⁻), (x - x⁻) / (x⁻ - x⁻⁻), zero(FT))
    ξ⁰ = clamp(ξ⁻ + w * (ξ⁻ - ξ⁻⁻), r.ξᵐⁱⁿ, r.ξᵐᵃˣ)
    T⁰ = ifelse(abs(w) < 1, T⁻ + w * (T⁻ - T⁻⁻), T⁻)
    Ψ  = rebuild_interface_state(Ψ, Ψ.fluxes, T⁰, Ψ.specific_humidity)
    s⁰ = ifelse(s⁻ > 0, s⁻, one(FT))
    ξ, s, Ψ = bracketed_root(StabilityResidual(u★, r), ξ⁰, s⁰, Ψ, r.ξᵐⁱⁿ, r.ξᵐᵃˣ, fluxes.solver_stop_criteria)

    b★ = buoyancy_scale(Ψ.fluxes.θ★, Ψ.fluxes.q★, ℂᵃᵗ, Ψ.temperature, Ψ.specific_humidity, r.ℙₐ.gravitational_acceleration)
    U  = sqrt(r.ΔU^2 + vsgs²(fluxes.subgrid_velocities, u★, b★, r.Ψₐ.h_bℓ))
    L  = monin_obukhov_length(u★, b★, fluxes.von_karman_constant)
    Ξu = momentum_transfer_coefficient(fluxes, u★, U, L, Ψ.temperature, r.Ψₐ.z, ℂᵃᵗ)

    return convert(FT, log(u★ / (Ξu * U))), (Ψ, x, ξ, x⁻, ξ⁻, T⁻, s)
end

# The limits of the search in log u★, computed once here because the GPU compiler does not fold `log` of a literal.
const log_friction_velocity_limits = (log(1e-8), log(1e2))

# The interface state with temperature formulation `t`, searched over friction velocities from 10⁻⁸ to 10² m s⁻¹.
@inline function friction_velocity_root_interface_state(t, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ)
    FT     = eltype(Ψⁱⁿ)
    ℂᵃᵗ    = ℙₐ.thermodynamics_parameters
    fluxes = ℙⁱⁿ.turbulent_fluxes
    Δhᵈ    = convert(FT, Ψₐ.z - fluxes.zero_plane_displacement)
    Δu, Δv = velocity_difference(ℙⁱⁿ.velocity_difference, Ψₐ, Ψⁱⁿ)
    ΔU     = convert(FT, sqrt(Δu^2 + Δv^2))

    ζᵐⁱⁿ, ζᵐᵃˣ = stability_search_limits(fluxes, FT)
    residual = MomentumResidual(t, ℙⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ, ΔU, Δhᵈ, ζᵐⁱⁿ, ζᵐᵃˣ, asinh(ζᵐⁱⁿ), asinh(ζᵐᵃˣ))
    state = (Ψⁱⁿ, zero(FT), zero(FT), convert(FT, NaN), zero(FT), Ψⁱⁿ.temperature, one(FT))

    # First trial: the neutral friction velocity with the roughness lengths at u★ = U / 20.
    U⁰  = convert(FT, sqrt(ΔU^2 + vsgs²(fluxes.subgrid_velocities, zero(FT), zero(FT), Ψₐ.h_bℓ)))
    Ξu⁰ = momentum_transfer_coefficient(fluxes, U⁰ / 20, U⁰, convert(FT, Inf), Ψⁱⁿ.temperature, Ψₐ.z, ℂᵃᵗ)
    u★⁰ = convert(FT, max(Ξu⁰ * U⁰, convert(FT, 1e-3)))

    _, _, state = bracketed_root(residual, log(u★⁰), one(FT), state, convert(FT, log_friction_velocity_limits[1]),
                                 convert(FT, log_friction_velocity_limits[2]), fluxes.solver_stop_criteria)
    return state[1]
end

#####
##### Interfaces solved by the root search
#####

@inline land_interface_state(t::EnergyBalanceTemperature, ::Nothing, ℙⁱⁿ::InterfaceFormulation{<:RootSolvedFluxes},
                             Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ, Δt) =
    friction_velocity_root_interface_state(t, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ, nothing)

@inline compute_interface_state(ℙⁱⁿ::InterfaceFormulation{<:RootSolvedFluxes}, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ, Δt = 0) =
    root_solved_interface_state(temperature_formulation(ℙⁱⁿ.state), ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ, Δt)

@inline root_solved_interface_state(t, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ, Δt) =
    fixed_point_interface_state(ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ, Δt)

@inline root_solved_interface_state(t::Union{BulkTemperature, SeaIceSkinTemperature}, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ, Δt) =
    friction_velocity_root_interface_state(t, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ)
