#####
##### The interface state as one root in the friction velocity
#####
##### A stationary surface layer satisfies the momentum relation u★ = Ξu(ζ, ℓ(u★, U)) U(u★, ζ), with the
##### roughness lengths ℓ and the bulk speed U, which includes gustiness, functions of u★ and ζ. The layers that
##### satisfy it are curves in the plane of log u★ and ξ = asinh(ζ), which is ζ near neutral and logarithmic in
##### the free-convective and very stable limits. Neither coordinate is a function of the other along them. At a
##### given ζ the relation has several roots u★ or none in still air, where U is all gustiness and ℓ depends on
##### u★. At a given u★ it has two roots ζ or none toward free convection, where Ξu of the land stability
##### functions peaks at a moderately unstable ζ. So the curves are searched along the lines log u★ = x + ξ, with
##### unknown x:
#####
#####   1. Z(x) is a root of the momentum mismatch log(u★ / (Ξu U)) along the line, which involves no interface
#####      temperature or humidity, and u★ is the friction velocity of the line there.
#####   2. The interface at u★ and the scalar transfer coefficients at Z has the temperature that closes the skin
#####      energy budget, found by Newton iteration, or the bulk temperature.
#####   3. Its fluxes imply the stability ζ★ = ϰ Δhᵈ b★ / u★².
#####
##### The interface state is a root of asinh(ζ★) − asinh(Z) in x.
#####
##### A line has one stationary layer where the mismatch rises with ξ all along it, which is where the slope of
##### log(Ξu U) against ξ stays below one. That holds for a roughness length that does not depend on u★ with no
##### gustiness or a constant one. With `ConvectiveGustiness`, whose U is proportional to u★ in still air, a line
##### over a rough surface has up to three stationary layers, and so has a line over a surface whose roughness
##### length grows with u★. Where every line has one stationary layer, the residual can still have several roots
##### in x, as over rough land in light wind without gustiness: the interface then has several states.
#####
##### The search starts on the line through the neutral layer. On each line the mismatch is searched from the
##### stability of the last line in steps of at most 1/4 in ξ, and between lines x moves by at most 2 until two
##### lines bracket a root, so that the search follows one curve of stationary layers. Of several interface
##### states it returns the first along that curve from the neutral layer that its steps resolve. Where a search
##### stalls, because that curve ends between the lines that bracket a root, a second takes the most unstable
##### stationary layer of each line, and returns a state on those.
#####
##### The residuals are callable structs and the state of the outer search is passed through the root finder,
##### so that nothing is captured or allocated.
#####

const NestedSolvedFluxes = SimilarityTheoryFluxes{<:Any, <:Any, <:Any, <:Any, <:Any, <:NestedFrictionVelocitySolver}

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

# The stability parameters between which the momentum relation changes, no wider than ±10⁹. Past the bounds of
# the stability functions it changes only through a gustiness that depends on the buoyancy flux, which is
# positive past the unstable bound.
@inline function stability_search_limits(fluxes, FT)
    ζᵐⁱⁿ, ζᵐᵃˣ = stability_parameter_bounds(fluxes.stability_functions.momentum, FT)
    ζʷ = convert(FT, 1e9)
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

# A root of f on [xᵐⁱⁿ, xᵐᵃˣ] at which f rises through zero. `f(x, state)` returns the residual and the next
# state, and `first_step(f(x), state)` the distance from the first trial x to the second. Each further trial
# is the secant point of the last two. Before two trials bracket a root the search moves toward lower x where f
# is positive and toward higher x where it is negative, by at most `growth` times the distance of the last two
# trials and at most `maximum_step`, so that the root is the nearest to the first trial that the steps resolve.
# Inside a bracket [a, b], a secant point that leaves the bracket or does not halve the step of two trials ago
# is replaced by the midpoint, as in Dekker's and Brent's methods. Returns the last trial, its residual, the
# slope of the last secant, and the state. A limit that does not bracket a root is returned with its residual.
# With `polish`, the search stops once the last two trials are `polishable` and their secant point lies inside
# the bracket and the limits, and returns that point unevaluated.
@inline function bracketed_root(f::F, x, state, first_step::D, xᵐⁱⁿ, xᵐᵃˣ, growth, maximum_step, stop_criteria,
                                polish) where {F, D}
    fx, state = f(x, state)
    slope = oftype(fx, NaN)
    unconverged(fx, stop_criteria) || return x, fx, slope, state
    x⁻, f⁻ = x, fx
    x = clamp(x⁻ + clamp(first_step(f⁻, state), -maximum_step, maximum_step), xᵐⁱⁿ, xᵐᵃˣ)
    x == x⁻ && return x, fx, slope, state
    fx, state = f(x, state)
    slope = (fx - f⁻) / (x - x⁻)
    a = ifelse(f⁻ < 0, x⁻, ifelse(fx < 0, x, oftype(x, -Inf))) # the largest trial below the root
    b = ifelse(f⁻ > 0, x⁻, ifelse(fx > 0, x, oftype(x, Inf)))  # the smallest trial above it
    Δ⁻ = oftype(x, Inf) # the step before the last
    n = 2
    xˢ = x - fx / slope
    polished = polish & polishable(x, fx, x⁻, f⁻, slope, stop_criteria) & (xˢ ≥ max(a, xᵐⁱⁿ)) & (xˢ ≤ min(b, xᵐᵃˣ))
    while unconverged(fx, stop_criteria) & !polished &
          bracketing(x⁻, x, n, stop_criteria) & (!isfinite(b - a) | bracketing(a, b, n, stop_criteria))
        Δ  = abs(x - x⁻)
        bracketed = isfinite(a) & isfinite(b)
        safe = (xˢ > a) & (xˢ < b) & (abs(xˢ - x) < Δ⁻ / 2)
        d  = - sign(fx) # without a bracket the last trial is the nearest to the root
        Δˢ = ifelse(d * (xˢ - x) > 0, clamp(d * (xˢ - x), Δ / 8, growth * Δ), Δ)
        Δˢ = min(Δˢ, maximum_step)
        xⁿ = ifelse(bracketed, ifelse(safe, xˢ, (a + b) / 2), clamp(x + d * Δˢ, xᵐⁱⁿ, xᵐᵃˣ))
        (!bracketed & (xⁿ == x)) && return x, fx, slope, state
        fⁿ, state = f(xⁿ, state)
        slope = (fⁿ - fx) / (xⁿ - x)
        x⁻, f⁻, x, fx, Δ⁻ = x, fx, xⁿ, fⁿ, Δ
        a = ifelse((fx < 0) & (x > a), x, a)
        b = ifelse((fx > 0) & (x < b), x, b)
        xˢ = x - fx / slope
        polished = polish & polishable(x, fx, x⁻, f⁻, slope, stop_criteria) & (xˢ ≥ max(a, xᵐⁱⁿ)) & (xˢ ≤ min(b, xᵐᵃˣ))
        n += 1
    end
    polished &= unconverged(fx, stop_criteria)
    return ifelse(polished, xˢ, x), ifelse(polished, zero(fx), fx), slope, state
end

#####
##### Inner search: the stability of a stationary layer on a search line
#####

# Friction velocity at stability ξ = asinh(ζ) on the search line x, between 10⁻⁸ and 10² m s⁻¹.
@inline line_friction_velocity(x::FT, ξ) where FT = exp(clamp(x + ξ, convert(FT, log(1e-8)), convert(FT, log(1e2))))

# The momentum mismatch m(ξ) = log(u★ / (Ξu U)) of a layer with stability ζ = sinh(ξ) and the friction velocity
# u★ of the search line there, with the buoyancy scale b★ = ζ u★² / (ϰ Δhᵈ) in the gustiness.
struct MomentumMismatch{FT, F, H, Z, C}
    x      :: FT
    Tʳ     :: FT # the temperature that sets the viscosity in the roughness lengths
    ΔU     :: FT
    Δhᵈ    :: FT
    fluxes :: F
    h_bℓ   :: H
    z      :: Z
    ℂᵃᵗ    :: C
end

@inline function bulk_speed(m::MomentumMismatch{FT}, u★, ζ) where FT
    b★ = ζ * u★^2 / (m.fluxes.von_karman_constant * m.Δhᵈ)
    return convert(FT, sqrt(m.ΔU^2 + vsgs²(m.fluxes.subgrid_velocities, u★, b★, m.h_bℓ)))
end

@inline function (m::MomentumMismatch{FT})(ξ, state) where FT
    ζ  = sinh(ξ)
    u★ = line_friction_velocity(m.x, ξ)
    U  = bulk_speed(m, u★, ζ)
    Ξu = momentum_transfer_coefficient(m.fluxes, u★, U, m.Δhᵈ / ζ, m.Tʳ, m.z, m.ℂᵃᵗ)
    return convert(FT, - log(max(Ξu * U / u★, floatmin(FT)))), state
end

# The Newton step from a slope of an earlier search. dm/dξ is of order one near neutral.
struct NewtonFirstStep{FT}
    slope :: FT
end

@inline (step::NewtonFirstStep)(m⁰, state) = - m⁰ / ifelse(step.slope > 0, step.slope, one(step.slope))

# The stability Z at which a surface layer on the search line x is stationary, as ξ = asinh(Z): a root of the
# momentum mismatch, searched from ξ⁰ in steps of at most 1/4 with a first step that takes dm/dξ = `slope`.
# Where the mismatch has no root between the limits, ξ is the Newton step past the limit, which continues the
# stationary stabilities smoothly. Also returns Z, the friction velocity of the line and the bulk speed there,
# and dm/dξ.
@inline function stability_on_search_line(x, ξ⁰, slope, Tʳ, r)
    fluxes = r.ℙⁱⁿ.turbulent_fluxes
    stop_criteria = solver_stop_criteria(fluxes)
    m = MomentumMismatch(x, Tʳ, r.ΔU, r.Δhᵈ, fluxes, r.Ψₐ.h_bℓ, r.Ψₐ.z, r.ℙₐ.thermodynamics_parameters)

    ξ⁰ = clamp(ξ⁰, r.ξᵐⁱⁿ, r.ξᵐᵃˣ)
    ξ, mᶻ, last_slope, _ = bracketed_root(m, ξ⁰, nothing, NewtonFirstStep(slope), r.ξᵐⁱⁿ, r.ξᵐᵃˣ, 100,
                                          convert(typeof(x), 1//4), stop_criteria, true)
    slope = ifelse(last_slope > 0, last_slope, slope)
    ζ  = sinh(ξ)
    u★ = line_friction_velocity(x, ξ)

    if unconverged(mᶻ, stop_criteria) & ((ξ == r.ξᵐⁱⁿ) | (ξ == r.ξᵐᵃˣ)) # no stationary layer
        δ = ifelse(ξ == r.ξᵐⁱⁿ, 1, -1) * sqrt(sqrt(eps(ξ))) # the slope at the limit is taken from inside
        mᵟ, _ = m(ξ + δ, nothing)
        ξ -= mᶻ / max((mᵟ - mᶻ) / δ, sqrt(eps(ξ)))
    end

    return ξ, ζ, u★, bulk_speed(m, u★, ζ), slope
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
    stop_criteria = solver_stop_criteria(ℙⁱⁿ.turbulent_fluxes)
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
##### Outer search: the search line on which the interface implies the stability of its stationary layer
#####

# Outer residual on the search line x: the stability the interface implies less the stability of the stationary
# layer, both as ξ = asinh(ζ). Negative where the layer is too stable. The state of the search is the latest
# trial: its interface state Ψ, x, ξ, and dm/dξ, and the x, ξ and temperature of the trial before it. The
# stationary layer is searched from the most unstable stability where `most_unstable`, and otherwise from the
# stability of the latest trials.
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
    most_unstable :: Bool
end

@inline function (r::InterfaceStabilityResidual)(x::FT, state) where FT
    fluxes = r.ℙⁱⁿ.turbulent_fluxes
    ℂᵃᵗ = r.ℙₐ.thermodynamics_parameters
    ϰ   = fluxes.von_karman_constant

    Ψ, x⁻, ξ⁻, slope, x⁻⁻, ξ⁻⁻, T⁻⁻ = state
    T⁻ = Ψ.temperature

    # The stability and the temperature start from the line through the last two trials, where x lies within
    # their distance of the last, and otherwise from the last trial.
    w  = ifelse(isfinite(x⁻⁻) & (x⁻ != x⁻⁻), (x - x⁻) / (x⁻ - x⁻⁻), zero(FT))
    w  = ifelse(abs(w) < 1, w, zero(FT))
    ξ⁰ = ifelse(r.most_unstable, r.ξᵐⁱⁿ, ξ⁻ + w * (ξ⁻ - ξ⁻⁻))
    ξ, ζ, u★, U, slope = stability_on_search_line(x, ξ⁰, slope, T⁻, r)
    Ξθ, Ξq = scalar_transfer_coefficients(fluxes, u★, U, r.Δhᵈ / ζ, T⁻, r.Ψₐ.z, ℂᵃᵗ)
    T⁰ = T⁻ + w * (T⁻ - T⁻⁻)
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
    Ψ, x, ξ = state[1], state[2], state[3]
    u★ = line_friction_velocity(x, ξ)
    b★ = buoyancy_scale(Ψ.fluxes.θ★, Ψ.fluxes.q★, ℂᵃᵗ, Ψ.temperature, Ψ.specific_humidity, r.ℙₐ.gravitational_acceleration)
    U  = sqrt(r.ΔU^2 + vsgs²(fluxes.subgrid_velocities, u★, b★, r.Ψₐ.h_bℓ))
    Ξu = momentum_transfer_coefficient(fluxes, u★, U, monin_obukhov_length(u★, b★, ϰ), Ψ.temperature, r.Ψₐ.z, ℂᵃᵗ)
    δ  = convert(FT, log(Ξu * U / u★))
    return - sign(first_residual) * clamp(- sign(first_residual) * δ, convert(FT, 0.05), convert(FT, 3))
end

# Whether a search to a tolerance stopped short of its root: its residual, which is of order one or more where
# no root was reached, is above both the tolerance and √ϵ.
@inline stalled(fx, stop_criteria) =
    converges_to_tolerance(stop_criteria) & unconverged(fx, stop_criteria) & (abs(fx) > sqrt(eps(typeof(fx))))

# The interface state with temperature formulation `t`, and the residual of the search for it, which moves
# between lines by at most 2 in x until two lines bracket a root.
@inline function interface_state_on_search_lines(most_unstable, t, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ)
    FT     = eltype(Ψⁱⁿ)
    ℂᵃᵗ    = ℙₐ.thermodynamics_parameters
    fluxes = ℙⁱⁿ.turbulent_fluxes
    Δhᵈ    = convert(FT, Ψₐ.z - fluxes.zero_plane_displacement)
    Δu, Δv = velocity_difference(ℙⁱⁿ.velocity_difference, Ψₐ, Ψⁱⁿ)
    ΔU     = convert(FT, sqrt(Δu^2 + Δv^2))

    ζᵐⁱⁿ, ζᵐᵃˣ = stability_search_limits(fluxes, FT)
    residual = InterfaceStabilityResidual(t, ℙⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ, ΔU, Δhᵈ, ζᵐⁱⁿ, ζᵐᵃˣ, asinh(ζᵐⁱⁿ), asinh(ζᵐᵃˣ),
                                          most_unstable)
    state = (Ψⁱⁿ, zero(FT), zero(FT), convert(FT, NaN), convert(FT, NaN), zero(FT), Ψⁱⁿ.temperature)

    # First trial: the neutral friction velocity with the roughness lengths at u★ = U / 20.
    U⁰  = convert(FT, sqrt(ΔU^2 + vsgs²(fluxes.subgrid_velocities, zero(FT), zero(FT), Ψₐ.h_bℓ)))
    Ξu⁰ = momentum_transfer_coefficient(fluxes, U⁰ / 20, U⁰, convert(FT, Inf), Ψⁱⁿ.temperature, Ψₐ.z, ℂᵃᵗ)
    u★⁰ = convert(FT, max(Ξu⁰ * U⁰, convert(FT, 1e-3)))

    # The lines that cross the stabilities of the search at friction velocities from 10⁻⁸ to 10² m s⁻¹.
    xᵐⁱⁿ = convert(FT, log(1e-8)) - residual.ξᵐᵃˣ
    xᵐᵃˣ = convert(FT, log(1e2))  - residual.ξᵐⁱⁿ

    _, fx, _, state = bracketed_root(residual, log(u★⁰), state, ImpliedFrictionVelocityStep(residual),
                                     xᵐⁱⁿ, xᵐᵃˣ, 4, convert(FT, 2), solver_stop_criteria(fluxes), false)
    return state[1], fx
end

# The interface state with temperature formulation `t`: the state of the search that follows the stationary
# layers from the neutral one. Where that stalls, the search over the most unstable stationary layers follows,
# and the state with the smaller residual is kept. A residual above ∜ϵ, which rounding does not explain, is of
# a search that reached no root, and the interface is solved without a search.
@inline function nested_friction_velocity_interface_state(t, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ)
    Ψ, fx = interface_state_on_search_lines(false, t, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ)

    if stalled(fx, solver_stop_criteria(ℙⁱⁿ.turbulent_fluxes))
        Ψᵘ, fᵘ = interface_state_on_search_lines(true, t, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ)
        Ψ  = ifelse(abs(fᵘ) < abs(fx), Ψᵘ, Ψ)
        fx = ifelse(abs(fᵘ) < abs(fx), fᵘ, fx)
        if abs(fx) > sqrt(sqrt(eps(typeof(fx))))
            Ψ = unsearched_interface_state(t, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ)
        end
    end

    return Ψ
end

# The interface state where neither search reaches a root: the massless land skin of the `DefaultInterfaceSolver`
# where the fluxes admit it, and otherwise the fixed point.
@inline function unsearched_interface_state(t, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ)
    fluxes = ℙⁱⁿ.turbulent_fluxes
    if (t isa EnergyBalanceTemperature) & (fluxes.stability_functions.momentum isa BoundedStabilityFunction) &
       (fluxes.subgrid_velocities isa ClosedFormSubgridVelocity)
        return massless_skin_interface_state(t, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ)
    else
        return fixed_point_interface_state(ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ, zero(eltype(Ψⁱⁿ)))
    end
end

#####
##### Interfaces solved by the root search
#####

# A massless land skin whose solver is the `NestedFrictionVelocitySolver` is diagnosed by the root search.
@inline land_interface_state(t::EnergyBalanceTemperature{Nothing}, ℙⁱⁿ::InterfaceFormulation{<:NestedSolvedFluxes},
                             Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ) =
    nested_friction_velocity_interface_state(t, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ, nothing)

# Other interfaces with an explicit root solver: `validate_interface_solver` admits only these states.
@inline compute_interface_state(ℙⁱⁿ::InterfaceFormulation{<:NestedSolvedFluxes}, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ, Δt = 0) =
    nested_solved_interface_state(temperature_formulation(ℙⁱⁿ.state), ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ, Δt)

@inline nested_solved_interface_state(t::Union{BulkTemperature, SeaIceSkinTemperature}, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ, Δt) =
    nested_friction_velocity_interface_state(t, ℙⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ℙᵢ)

#####
##### Which interfaces each solver supports, checked when an interface is built
#####

validate_interface_solver(fluxes, state) = nothing
validate_interface_solver(fluxes::NestedSolvedFluxes, state) = validate_nested_solver_temperature(temperature_formulation(state))

validate_nested_solver_temperature(::Union{BulkTemperature, SeaIceSkinTemperature, EnergyBalanceTemperature{Nothing}}) = nothing

validate_nested_solver_temperature(t) =
    throw(ArgumentError(string("NestedFrictionVelocitySolver solves interfaces with a BulkTemperature, a sea-ice ",
                               "SkinTemperature, or a massless EnergyBalanceTemperature over land, not ", summary(t),
                               ". Use FixedPointSolver or DefaultInterfaceSolver for this interface.")))

validate_interface_solver(fluxes::CoefficientBasedFluxes{<:Any, <:NestedFrictionVelocitySolver}, state) =
    throw(ArgumentError("NestedFrictionVelocitySolver requires SimilarityTheoryFluxes; " *
                        "CoefficientBasedFluxes are solved by the FixedPointSolver."))
