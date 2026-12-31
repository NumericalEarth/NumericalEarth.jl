using Thermodynamics: Thermodynamics
using Thermodynamics.Parameters:
    Rv_over_Rd,     # Ratio of the specific gas constants of water vapor over dry air
    R_v,            # Specific gas constant for water vapor
    R_d,            # Specific gas constant for dry air
    kappa_d,        # Ideal gas adiabatic exponent for dry air
    T_0,            # Enthalpy reference temperature
    LH_v0,          # Vaporization enthalpy at the reference temperature
    LH_s0,          # Sublimation enthalpy at the reference temperature
    LH_f0,          # Fusion enthalpy at the reference temperature
    cp_v,           # Isobaric (constant pressure) specific heat capacity of gaseous water vapor
    cp_l,           # Isobaric (constant pressure) specific heat capacity of liquid water
    cp_i,           # Isobaric (constant pressure) specific heat capacity of water ice
    cv_l,           # Isochoric (constant volume) specific heat capacity of liquid water
    cv_i,           # Isochoric (constant volume) specific heat capacity of water ice
    T_freeze,       # Freezing temperature of _pure_ water
    T_triple,       # Triple point temperature of _pure_ water
    press_triple,   # Triple point pressure of pure water
    T_icenuc,       # Lower temperature limit for the presence of liquid condensate
                    # (below which homogeneous ice nucleation occurs)
    pow_icenuc      # "Power parameter" that controls liquid/ice condensate partitioning
                    # during partial ice nucleation

#####
##### Atmospheric thermodynamics parameters
#####

struct ConstitutiveParameters{FT} <: AbstractThermodynamicsParameters{FT}
    gas_constant       :: FT
    dry_air_molar_mass :: FT
    water_molar_mass   :: FT
end

function Base.summary(p::ConstitutiveParameters{FT}) where FT
    return string("ConstitutiveParameters{$FT}(",
                    "R=", prettysummary(p.gas_constant),
                  ", Mᵈ=", prettysummary(p.dry_air_molar_mass),
                  ", Mᵛ=", prettysummary(p.water_molar_mass), ")")
end

Base.show(io::IO, p::ConstitutiveParameters) = print(io, summary(p))

"""
$(SIGNATURES)

Construct a set of parameters that define the density of moist air,

```math
ρ = p / Rᵐ(q) T,
```

where ``p`` is pressure, ``T`` is temperature, ``q`` defines the partition
of total mass into vapor, liquid, and ice mass fractions, and
``Rᵐ`` is the effective specific gas constant for the mixture.
"""
function ConstitutiveParameters(FT = Oceananigans.defaults.FloatType;
                                gas_constant       = 8.3144598,
                                dry_air_molar_mass = 0.02897,
                                water_molar_mass   = 0.018015)

    return ConstitutiveParameters{FT}(convert(FT, gas_constant),
                                      convert(FT, dry_air_molar_mass),
                                      convert(FT, water_molar_mass))
end

const CP{FT} = ConstitutiveParameters{FT} where FT

@inline gas_constant(p::CP)                         = p.gas_constant
@inline EarthSystemModels.molmass_dryair(p::CP)     = p.dry_air_molar_mass
@inline molmass_water(p::CP)                        = p.water_molar_mass
@inline Thermodynamics.Parameters.Rv_over_Rd(p::CP) = molmass_dryair(p) / molmass_water(p)
@inline Thermodynamics.Parameters.R_v(p::CP)        = gas_constant(p) / molmass_water(p)
@inline Thermodynamics.Parameters.R_d(p::CP)        = gas_constant(p) / molmass_dryair(p)

struct HeatCapacityParameters{FT} <: AbstractThermodynamicsParameters{FT}
    dry_air_adiabatic_exponent :: FT
    water_vapor_heat_capacity  :: FT
    liquid_water_heat_capacity :: FT
    water_ice_heat_capacity    :: FT
end

function Base.summary(p::HeatCapacityParameters{FT}) where FT
    return string("HeatCapacityParameters{$FT}(",
                    "κᵈ=", prettysummary(p.dry_air_adiabatic_exponent),
                  ", cᵖᵛ=", prettysummary(p.water_vapor_heat_capacity),
                  ", cᵖˡ=", prettysummary(p.liquid_water_heat_capacity),
                  ", cᵖⁱ=", prettysummary(p.water_ice_heat_capacity), ')')
end

Base.show(io::IO, p::HeatCapacityParameters) = print(io, summary(p))

"""
$(SIGNATURES)

Isobaric heat capacities.
"""
function HeatCapacityParameters(FT = Oceananigans.defaults.FloatType;
                                dry_air_adiabatic_exponent = 2/7,
                                water_vapor_heat_capacity = 1859,
                                liquid_water_heat_capacity = 4181,
                                water_ice_heat_capacity = 2100)

    return HeatCapacityParameters{FT}(convert(FT, dry_air_adiabatic_exponent),
                                      convert(FT, water_vapor_heat_capacity),
                                      convert(FT, liquid_water_heat_capacity),
                                      convert(FT, water_ice_heat_capacity))
end

const HCP{FT} = HeatCapacityParameters{FT} where FT
@inline Thermodynamics.Parameters.cp_v(p::HCP)    = p.water_vapor_heat_capacity
@inline Thermodynamics.Parameters.cp_l(p::HCP)    = p.liquid_water_heat_capacity
@inline Thermodynamics.Parameters.cp_i(p::HCP)    = p.water_ice_heat_capacity
@inline Thermodynamics.Parameters.cv_l(p::HCP)    = cp_l(p)
@inline Thermodynamics.Parameters.cv_i(p::HCP)    = cp_i(p)
@inline Thermodynamics.Parameters.kappa_d(p::HCP) = p.dry_air_adiabatic_exponent

struct PhaseTransitionParameters{FT} <: AbstractThermodynamicsParameters{FT}
    reference_vaporization_enthalpy  :: FT
    reference_sublimation_enthalpy   :: FT
    reference_temperature            :: FT
    triple_point_temperature         :: FT
    triple_point_pressure            :: FT
    water_freezing_temperature       :: FT
    total_ice_nucleation_temperature :: FT
end

function Base.summary(p::PhaseTransitionParameters{FT}) where FT
    return string("PhaseTransitionParameters{$FT}(",
                    "ℒᵛ⁰=", prettysummary(p.reference_vaporization_enthalpy),
                  ", ℒˢ⁰=", prettysummary(p.reference_sublimation_enthalpy),
                  ", T⁰=", prettysummary(p.reference_temperature),
                  ", Tᵗʳ=", prettysummary(p.triple_point_temperature),
                  ", pᵗʳ=", prettysummary(p.triple_point_pressure),
                  ", Tᶠ=", prettysummary(p.water_freezing_temperature),
                  ", Tⁱⁿ=", prettysummary(p.total_ice_nucleation_temperature), ')')
end

Base.show(io::IO, p::PhaseTransitionParameters) = print(io, summary(p))

function PhaseTransitionParameters(FT = Oceananigans.defaults.FloatType;
                                   reference_vaporization_enthalpy = 2500800,
                                   reference_sublimation_enthalpy = 2834400,
                                   reference_temperature = 273.16,
                                   triple_point_temperature = 273.16,
                                   triple_point_pressure = 611.657,
                                   water_freezing_temperature = 273.15,
                                   total_ice_nucleation_temperature = 233)

    return PhaseTransitionParameters{FT}(convert(FT, reference_vaporization_enthalpy),
                                         convert(FT, reference_sublimation_enthalpy),
                                         convert(FT, reference_temperature),
                                         convert(FT, triple_point_temperature),
                                         convert(FT, triple_point_pressure),
                                         convert(FT, water_freezing_temperature),
                                         convert(FT, total_ice_nucleation_temperature))
end

const PTP{FT} = PhaseTransitionParameters{FT} where FT
@inline Thermodynamics.Parameters.LH_v0(p::PTP)        = p.reference_vaporization_enthalpy
@inline Thermodynamics.Parameters.LH_s0(p::PTP)        = p.reference_sublimation_enthalpy
@inline Thermodynamics.Parameters.LH_f0(p::PTP)        = LH_s0(p) - LH_v0(p)
@inline Thermodynamics.Parameters.T_freeze(p::PTP)     = p.water_freezing_temperature
@inline Thermodynamics.Parameters.T_triple(p::PTP)     = p.triple_point_temperature
@inline Thermodynamics.Parameters.T_icenuc(p::PTP)     = p.total_ice_nucleation_temperature
@inline Thermodynamics.Parameters.pow_icenuc(p::PTP)   = convert(eltype(p), 1) # we shouldn't have the need to set this
@inline Thermodynamics.Parameters.press_triple(p::PTP) = p.triple_point_pressure
@inline Thermodynamics.Parameters.T_0(p::PTP)          = p.reference_temperature

"""
    SaturationVaporPressureCoefficients{FT}

Coefficients of the Rankine-Kirchhoff saturation vapor pressure over liquid water and over ice,

    pᵛ⁺ = pᵗʳ exp[a log(1 + ΔT / Tᵗʳ) + b ΔT / T],    ΔT = T - Tᵗʳ,

with `a = Δcᵖ / Rᵛ` and `b = (ℒ⁰ - Δcᵖ T⁰) / (Rᵛ Tᵗʳ)`. Each of `a`, `b`, `pᵗʳ` and the part of `Tᵗʳ` that is
not a whole number of kelvin is held as a leading value and a remainder, both in `FT`, so that their sum
carries the value to the precision it was given in.
"""
struct SaturationVaporPressureCoefficients{FT}
    liquid_power                  :: NTuple{2, FT}
    liquid_exponent               :: NTuple{2, FT}
    ice_power                     :: NTuple{2, FT}
    ice_exponent                  :: NTuple{2, FT}
    triple_point_pressure         :: NTuple{2, FT}
    triple_point_temperature      :: FT
    whole_triple_point_temperature :: FT
    triple_point_temperature_part :: FT
end

function two_parts(FT, c)
    leading = convert(FT, c)
    return (leading, convert(FT, c - leading))
end

function SaturationVaporPressureCoefficients(FT, constitutive, heat_capacity, phase_transitions)
    Rᵛ  = R_v(constitutive)
    Tᵗʳ = T_triple(phase_transitions)
    T⁰  = T_0(phase_transitions)
    Δcˡ = cp_v(heat_capacity) - cp_l(heat_capacity)
    Δcⁱ = cp_v(heat_capacity) - cp_i(heat_capacity)
    ℒᵛ⁰ = LH_v0(phase_transitions)
    ℒˢ⁰ = LH_s0(phase_transitions)
    whole = round(Tᵗʳ)

    return SaturationVaporPressureCoefficients{FT}(two_parts(FT, Δcˡ / Rᵛ),
                                                   two_parts(FT, (ℒᵛ⁰ - Δcˡ * T⁰) / (Rᵛ * Tᵗʳ)),
                                                   two_parts(FT, Δcⁱ / Rᵛ),
                                                   two_parts(FT, (ℒˢ⁰ - Δcⁱ * T⁰) / (Rᵛ * Tᵗʳ)),
                                                   two_parts(FT, press_triple(phase_transitions)),
                                                   convert(FT, Tᵗʳ),
                                                   convert(FT, whole),
                                                   convert(FT, Tᵗʳ - whole))
end

struct AtmosphereThermodynamicsParameters{FT} <: AbstractThermodynamicsParameters{FT}
    constitutive      :: ConstitutiveParameters{FT}
    heat_capacity     :: HeatCapacityParameters{FT}
    phase_transitions :: PhaseTransitionParameters{FT}
    saturation        :: SaturationVaporPressureCoefficients{FT}
end

const ATP{FT} = AtmosphereThermodynamicsParameters{FT} where FT

Base.eltype(::ATP{FT}) where FT = FT
Base.eltype(::CP{FT})  where FT = FT
Base.eltype(::HCP{FT}) where FT = FT
Base.eltype(::PTP{FT}) where FT = FT

Base.summary(::ATP{FT}) where FT = "AtmosphereThermodynamicsParameters{$FT}"

function Base.show(io::IO, p::AtmosphereThermodynamicsParameters)
    FT = eltype(p)

    cp = p.constitutive
    hc = p.heat_capacity
    pt = p.phase_transitions

    return print(io, summary(p), ':', '\n',
        "├── ConstitutiveParameters{$FT}:", '\n',
        "│   ├── gas_constant (R):                      ", prettysummary(cp.gas_constant), '\n',
        "│   ├── dry_air_molar_mass (Mᵈ):               ", prettysummary(cp.dry_air_molar_mass), '\n',
        "│   └── water_molar_mass (Mᵛ):                 ", prettysummary(cp.water_molar_mass), '\n',
        "├── HeatCapacityParameters{$FT}:", '\n',
        "│   ├── dry_air_adiabatic_exponent (κᵈ):       ", prettysummary(hc.dry_air_adiabatic_exponent), '\n',
        "│   ├── water_vapor_heat_capacity (cᵖᵛ):       ", prettysummary(hc.water_vapor_heat_capacity), '\n',
        "│   ├── liquid_water_heat_capacity (cᵖˡ):      ", prettysummary(hc.liquid_water_heat_capacity), '\n',
        "│   └── water_ice_heat_capacity (cᵖⁱ):         ", prettysummary(hc.water_ice_heat_capacity), '\n',
        "└── PhaseTransitionParameters{$FT}", '\n',
        "    ├── reference_vaporization_enthalpy (ℒᵛ⁰): ", prettysummary(pt.reference_vaporization_enthalpy), '\n',
        "    ├── reference_sublimation_enthalpy  (ℒˢ⁰): ", prettysummary(pt.reference_sublimation_enthalpy), '\n',
        "    ├── reference_temperature (T⁰):            ", prettysummary(pt.reference_temperature), '\n',
        "    ├── triple_point_temperature (Tᵗʳ):        ", prettysummary(pt.triple_point_temperature), '\n',
        "    ├── triple_point_pressure (pᵗʳ):           ", prettysummary(pt.triple_point_pressure), '\n',
        "    ├── water_freezing_temperature (Tᶠ):       ", prettysummary(pt.water_freezing_temperature), '\n',
        "    └── total_ice_nucleation_temperature (Tⁱ): ", prettysummary(pt.total_ice_nucleation_temperature))
end

"""
$(SIGNATURES)

Return the thermodynamic parameters of moist air in the float type `FT`. The component parameters may be given
in any float type, and by default are built in `Float64`: the coefficients of the saturation vapor pressure are
derived from them before they are converted to `FT`.
"""
function AtmosphereThermodynamicsParameters(FT = Oceananigans.defaults.FloatType;
                                            constitutive = ConstitutiveParameters(Float64),
                                            phase_transitions = PhaseTransitionParameters(Float64),
                                            heat_capacity = HeatCapacityParameters(Float64))

    saturation = SaturationVaporPressureCoefficients(FT, constitutive, heat_capacity, phase_transitions)

    return AtmosphereThermodynamicsParameters(convert_parameters(FT, constitutive),
                                              convert_parameters(FT, heat_capacity),
                                              convert_parameters(FT, phase_transitions),
                                              saturation)
end

convert_parameters(FT, p::T) where T <: AbstractThermodynamicsParameters =
    Base.typename(T).wrapper{FT}((convert(FT, getfield(p, name)) for name in fieldnames(T))...)

const ATP = AtmosphereThermodynamicsParameters

@inline Thermodynamics.Parameters.R_d(p::ATP)          = R_d(p.constitutive)
@inline Thermodynamics.Parameters.R_v(p::ATP)          = R_v(p.constitutive)
@inline gas_constant(p::ATP)                           = gas_constant(p.constitutive)
@inline EarthSystemModels.molmass_dryair(p::ATP)       = molmass_dryair(p.constitutive)
@inline molmass_water(p::ATP)                          = molmass_water(p.constitutive)
@inline Thermodynamics.Parameters.Rv_over_Rd(p::ATP)   = Rv_over_Rd(p.constitutive)
@inline Thermodynamics.Parameters.LH_v0(p::ATP)        = LH_v0(p.phase_transitions)
@inline Thermodynamics.Parameters.LH_s0(p::ATP)        = LH_s0(p.phase_transitions)
@inline Thermodynamics.Parameters.LH_f0(p::ATP)        = LH_f0(p.phase_transitions)
@inline Thermodynamics.Parameters.T_freeze(p::ATP)     = T_freeze(p.phase_transitions)
@inline Thermodynamics.Parameters.T_triple(p::ATP)     = T_triple(p.phase_transitions)
@inline Thermodynamics.Parameters.T_icenuc(p::ATP)     = T_icenuc(p.phase_transitions)
@inline Thermodynamics.Parameters.pow_icenuc(p::ATP)   = pow_icenuc(p.phase_transitions)
@inline Thermodynamics.Parameters.press_triple(p::ATP) = press_triple(p.phase_transitions)
@inline Thermodynamics.Parameters.T_0(p::ATP)          = T_0(p.phase_transitions)

@inline Thermodynamics.Parameters.e_int_v0(p::ATP)     = LH_v0(p) - R_v(p) * T_0(p)

@inline Thermodynamics.Parameters.cp_v(p::ATP)         = cp_v(p.heat_capacity)
@inline Thermodynamics.Parameters.cp_l(p::ATP)         = cp_l(p.heat_capacity)
@inline Thermodynamics.Parameters.cp_i(p::ATP)         = cp_i(p.heat_capacity)

@inline Thermodynamics.Parameters.cv_l(p::ATP)         = cv_l(p.heat_capacity)
@inline Thermodynamics.Parameters.cv_i(p::ATP)         = cv_i(p.heat_capacity)

@inline Thermodynamics.Parameters.kappa_d(p::ATP)      = kappa_d(p.heat_capacity)
@inline Thermodynamics.Parameters.cp_d(p::ATP)         = R_d(p) / kappa_d(p)
@inline Thermodynamics.Parameters.cv_v(p::ATP)         = cp_v(p) - R_v(p)

#####
##### Saturation vapor pressure
#####

@inline saturation_coefficients(c, ::Thermodynamics.Liquid) = c.liquid_power, c.liquid_exponent
@inline saturation_coefficients(c, ::Thermodynamics.Ice)    = c.ice_power, c.ice_exponent

# The product of the two-part coefficient `c` and `x`: its rounded value, and what the rounding left out.
@inline function two_part_product(c, x)
    product = c[1] * x
    return product, fma(c[1], x, -product) + c[2] * x
end

@inline Thermodynamics.saturation_vapor_pressure(p::ATP, T, phase::Thermodynamics.Liquid) = rankine_kirchhoff_vapor_pressure(p, T, phase)
@inline Thermodynamics.saturation_vapor_pressure(p::ATP, T, phase::Thermodynamics.Ice)    = rankine_kirchhoff_vapor_pressure(p, T, phase)

# The Rankine-Kirchhoff saturation vapor pressure of Thermodynamics.jl,
#
#   pᵛ⁺ = pᵗʳ (T / Tᵗʳ)^(Δcᵖ / Rᵛ) exp[(ℒ⁰ - Δcᵖ T⁰) / Rᵛ (1 / Tᵗʳ - 1 / T)],
#
# written on ΔT = T - Tᵗʳ, with 1 / Tᵗʳ - 1 / T = ΔT / (T Tᵗʳ) and T / Tᵗʳ = 1 + ΔT / Tᵗʳ. The exponent is of order
# one and multiplies every error of its constants, and the errors of constants are the same in every evaluation:
# in single precision the first form is 3 × 10⁻⁷ too large everywhere, from Tᵗʳ = 273.16 K and 1 / Tᵗʳ alone.
# Here ΔT is exact up to the rounding of T, the coefficients carry their remainders, and the round-off of the
# exponent is applied to the result to first order.
@inline function rankine_kirchhoff_vapor_pressure(p, T, phase)
    # The wider of the two types: a double precision surface temperature is not rounded to the precision of the constants.
    FT = promote_type(eltype(p), typeof(T))
    c  = p.saturation
    a, b = saturation_coefficients(c, phase)

    # A non-positive temperature is a transient solver iterate: the limit is zero, as in Thermodynamics.jl.
    T⁺ = max(convert(FT, T), eps(FT))
    ΔT = (T⁺ - c.whole_triple_point_temperature) - c.triple_point_temperature_part

    power, power_remainder       = two_part_product(a, log1p(ΔT / c.triple_point_temperature))
    exponent, exponent_remainder = two_part_product(b, ΔT / T⁺)

    total = power + exponent
    partial = total - power
    total_remainder = (power - (total - partial)) + (exponent - partial)
    remainder = total_remainder + power_remainder + exponent_remainder

    pᵗʳ = c.triple_point_pressure
    growth = exp(total)
    pᵛ⁺ = pᵗʳ[1] * growth + growth * (pᵗʳ[1] * remainder + pᵗʳ[2])

    return ifelse(T <= 0, zero(pᵛ⁺), pᵛ⁺)
end
