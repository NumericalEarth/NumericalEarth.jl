using ClimaSeaIce.SeaIceThermodynamics: melting_temperature, LinearLiquidus, ConductiveFlux, effective_conductivity

#####
##### Ice Bath Heat Flux (bulk formulation)
#####

"""
    IceBathHeatFlux{FT, U}

Bulk formulation for sea ice-ocean heat flux.

The interface temperature is fixed at the freezing point of the surface salinity,
and the heat flux is computed using bulk transfer:
```math
Q = \\rho_o c_o \\alpha_h u_* (T - T_m)
```
where ``\\alpha_h`` is the heat transfer coefficient and ``u_*`` is the friction velocity.

Fields
======

- `heat_transfer_coefficient::FT`: turbulent heat exchange coefficient ``\\alpha_h`` (dimensionless)
- `friction_velocity::U`: friction velocity value or formulation (constant `Number`, `MomentumBasedFrictionVelocity` or `LawOfTheWallFrictionVelocity`)

Example
=======

```jldoctest
using NumericalEarth.EarthSystemModels: IceBathHeatFlux

flux = IceBathHeatFlux(heat_transfer_coefficient = 0.006, friction_velocity = 0.002)

# output
IceBathHeatFlux{Float64}
├── heat_transfer_coefficient: 0.006
└── friction_velocity: 0.002
```

References
==========

- [holland1999modeling](@citet): Holland, D. M., & Jenkins, A. (1999). Modeling thermodynamic ice–ocean interactions
  at the base of an ice shelf. *Journal of Physical Oceanography*, 29(8), 1787-1800.
"""
struct IceBathHeatFlux{FT, U}
    heat_transfer_coefficient :: FT
    friction_velocity :: U
end

"""
$(SIGNATURES)

Construct an `IceBathHeatFlux` with the specified parameters.

Keyword Arguments
=================

- `heat_transfer_coefficient`: turbulent heat exchange coefficient. Default: 0.006.
- `friction_velocity`: friction velocity value or formulation. Default: 0.02.
"""
function IceBathHeatFlux(FT::DataType = Oceananigans.defaults.FloatType;
                         heat_transfer_coefficient = convert(FT, 0.006),
                         friction_velocity = convert(FT, 0.02))
    return IceBathHeatFlux(convert(FT, heat_transfer_coefficient), friction_velocity)
end

#####
##### Three-Equation Heat Flux (full formulation)
#####

"""
    ThreeEquationHeatFlux{FT, U}

Three-equation formulation for sea ice-ocean heat flux.

This formulation solves a coupled system for the interface temperature and salinity:
1. Heat balance: ``\\rho c_p \\gamma_T (T - T_b) + F_c = ℰ q``
2. Salt balance: ``\\gamma_S (S - S_b) = q (S_b - S_i)``
3. Freezing point: ``T_b = T_m(S_b)``

where ``T_b`` and ``S_b`` are the interface temperature and salinity,
``\\gamma_T = \\alpha_h u_*`` and ``\\gamma_S = \\alpha_s u_*`` are turbulent exchange velocities,
``ℰ`` is the latent heat of fusion, ``q`` is the melt rate, and
``F_c`` is the optional conductive flux through the ice (zero without a `ConductiveFlux`).
The heat flux passed to the ocean and to the base of the sea ice is the turbulent ocean
flux ``\\rho c_p \\gamma_T (T - T_b)`` only, since the sea-ice model accounts for ``F_c``.

Fields
======

- `heat_transfer_coefficient::FT`: turbulent heat exchange coefficient ``\\alpha_h`` (dimensionless)
- `salt_transfer_coefficient::FT`: turbulent salt exchange coefficient ``\\alpha_s`` (dimensionless)
- `internal_heat_flux::FT`: diffusive flux inside the sea ice (`ConductiveFlux`)
- `friction_velocity::U`: friction velocity value or formulation (constant `Number`, `MomentumBasedFrictionVelocity` or `LawOfTheWallFrictionVelocity`)

Example
=======

```jldoctest
using NumericalEarth.EarthSystemModels: ThreeEquationHeatFlux

flux = ThreeEquationHeatFlux()

# output
ThreeEquationHeatFlux{Nothing}
├── heat_transfer_coefficient: 0.0095
├── salt_transfer_coefficient: 0.00027142857142857144
└── friction_velocity: 0.002
```

References
==========

- [holland1999modeling](@citet): Holland, D. M., & Jenkins, A. (1999). Modeling thermodynamic ice–ocean interactions
  at the base of an ice shelf. *Journal of Physical Oceanography*, 29(8), 1787-1800.
- [shi2021sensitivity](@citet): Shi, X., Notz, D., Liu, J., Yang, H., & Lohmann, G. (2021). Sensitivity of Northern
  Hemisphere climate to ice-ocean interface heat flux parameterizations. *Geosci. Model Dev.*, 14, 4891-4908.
"""
struct ThreeEquationHeatFlux{F, T, FT, U}
    conductive_flux :: F
    internal_temperature :: T
    heat_transfer_coefficient :: FT
    salt_transfer_coefficient :: FT
    friction_velocity :: U
end

Adapt.adapt_structure(to, f::ThreeEquationHeatFlux) =
    ThreeEquationHeatFlux(Adapt.adapt(to, f.conductive_flux),
                          Adapt.adapt(to, f.internal_temperature),
                          f.heat_transfer_coefficient,
                          f.salt_transfer_coefficient,
                          Adapt.adapt(to, f.friction_velocity))

"""
$(SIGNATURES)

Construct a `ThreeEquationHeatFlux` with the specified parameters.

Default values follow [shi2021sensitivity](@citet) with ``R = \\alpha_h / \\alpha_s = 35``.

Keyword Arguments
=================

- `heat_transfer_coefficient`: turbulent heat exchange coefficient ``\\alpha_h``. Default: 0.0095.
- `salt_transfer_coefficient`: turbulent salt exchange coefficient ``\\alpha_s``. Default: ``\\alpha_h / 35 \\approx 0.000271``.
- `friction_velocity`: friction velocity value or formulation. Default: 0.002.
"""
function ThreeEquationHeatFlux(FT::DataType = Oceananigans.defaults.FloatType;
                               heat_transfer_coefficient = 0.0095,
                               salt_transfer_coefficient = heat_transfer_coefficient / 35,
                               friction_velocity = convert(FT, 0.002))
    return ThreeEquationHeatFlux(nothing,
                                 nothing,
                                 convert(FT, heat_transfer_coefficient),
                                 convert(FT, salt_transfer_coefficient),
                                 friction_velocity)
end

# Constructor that accepts the sea-ice model
ThreeEquationHeatFlux(::Nothing, FT::DataType = Oceananigans.defaults.FloatType; kwargs...) = ThreeEquationHeatFlux(FT; kwargs...)

#####
##### Interface heat flux computation
#####

"""
    compute_interface_heat_flux(flux::IceBathHeatFlux, ocean_state, ice_state, liquidus, ocean_properties, ℰ, u★)

Compute the heat flux at the sea ice-ocean interface using bulk formulation.
Returns `(Q, Tb, Sb, q)` where:
- `Q > 0` means heat flux from ocean to ice (ocean cooling)
- `Tb, Sb` are the interface temperature and salinity
- `q = Q / ℰ` is the implied ocean-driven melt rate (positive for melting)
"""
@inline function compute_interface_heat_flux(flux::IceBathHeatFlux,
                                             ocean_state, ice_state,
                                             liquidus, ocean_properties, ℰ, u★)
    Tᵒᶜ = ocean_state.T
    Sᵒᶜ = ocean_state.S
    ℵˢⁱ = ice_state.ℵ

    ρᵒᶜ = ocean_properties.reference_density
    cᵒᶜ = ocean_properties.heat_capacity
    αₕ = flux.heat_transfer_coefficient

    # Interface temperature is at the freezing point of ocean surface salinity
    Tₘ = melting_temperature(liquidus, Sᵒᶜ)

    # Heat flux: Q > 0 means heat flux from ocean to ice (ocean cooling)
    Qᵢₒ = ρᵒᶜ * cᵒᶜ * αₕ * u★ * (Tᵒᶜ - Tₘ) * ℵˢⁱ

    # Implied ocean-driven melt rate (positive for melting), consistent with Qᵢₒ
    q = Qᵢₒ / ℰ

    # For IceBathHeatFlux, interface is at ocean surface values
    return Qᵢₒ, Tₘ, Sᵒᶜ, q
end

const NoInternalFluxTEF{FT} = ThreeEquationHeatFlux{<:Nothing, <:Nothing, FT} where FT
const ConductiveFluxTEF{FT} = ThreeEquationHeatFlux{<:ConductiveFlux, <:AbstractField, FT} where FT

# Helper for internal temperature extraction (used in kernel)
@inline extract_internal_temperature(::NoInternalFluxTEF{FT}, i, j) where FT = zero(FT)
@inline extract_internal_temperature(::IceBathHeatFlux{FT},   i, j) where FT = zero(FT)
@inline extract_internal_temperature(flux::ConductiveFluxTEF, i, j) = @inbounds flux.internal_temperature[i, j, 1]

# For IceBathHeatFlux, T★ and S★ are views into ocean surface fields so we skip writing.
# For ThreeEquationHeatFlux, T★ and S★ are dedicated interface fields.
@inline store_interface_state!(::IceBathHeatFlux, T★, S★, i, j, Tb, Sb) = nothing
@inline function store_interface_state!(::ThreeEquationHeatFlux, T★, S★, i, j, Tb, Sb)
    @inbounds T★[i, j, 1] = Tb
    @inbounds S★[i, j, 1] = Sb
end

"""
    compute_interface_heat_flux(flux::ThreeEquationHeatFlux, ocean_state, ice_state, liquidus, ocean_properties, ℰ, u★)

Compute the heat flux at the sea ice-ocean interface using three-equation formulation.
Dispatches to the appropriate `solve_interface_conditions` based on whether the flux has internal
conductive flux or not.

Returns `(Q, Tb, Sb, q)` where:
- `Q = ρᵒᶜ cᵒᶜ αₕ u★ (Tᵒᶜ - Tb) ℵˢⁱ` is the turbulent ocean heat flux at the interface;
  `Q > 0` means heat flux from ocean to ice (ocean cooling)
- `Tb, Sb` are the interface temperature and salinity
- `q` is the three-equation balance's own ocean-driven melt rate (positive for melting),
  self-consistent with `Tb`/`Sb`

`Q` excludes the conductive flux through the ice. The conductive flux enters the interface
balance that determines `Tb` and `Sb`, but the sea-ice model accounts for it separately, so
including it in `Q` would count it twice in the sea-ice heat budget and remove it from the ocean.

`q` is purely a function of ocean-interface conditions (`Tᵒᶜ`, `Sᵒᶜ`, `Tb`, `Sb`, the conductive
term via `ice_state.T`), unlike the sea-ice model's own `ice_ocean_mass_flux`, which also bundles
in the atmosphere-driven top-surface melt/freeze tendency. Callers that attribute ocean-side
heat/salt content (`Jᴴ`, `Jˢ`) to ice melting should use `q`, not `ice_ocean_mass_flux`, to avoid
leaking top-surface melt into the ocean's heat/salt budget.
"""
@inline function compute_interface_heat_flux(flux::ThreeEquationHeatFlux,
                                             ocean_state, ice_state,
                                             liquidus, ocean_properties, ℰ, u★)
    # Unpack states
    Tᵒᶜ = ocean_state.T
    Sᵒᶜ = ocean_state.S
    ℵˢⁱ = ice_state.ℵ

    ρᵒᶜ = ocean_properties.reference_density
    cᵒᶜ = ocean_properties.heat_capacity

    # Get transfer coefficients
    αₕ = flux.heat_transfer_coefficient
    αₛ = flux.salt_transfer_coefficient

    # Solve interface conditions - dispatch on flux type via ice_state
    T★, S★, q = solve_interface_conditions(flux, Tᵒᶜ, Sᵒᶜ, ice_state, αₕ, αₛ, u★, ℰ, ρᵒᶜ, cᵒᶜ, liquidus)

    # Turbulent ocean flux only: the sea-ice model accounts for conduction through the ice
    Qᵢₒ = ρᵒᶜ * cᵒᶜ * αₕ * u★ * (Tᵒᶜ - T★) * ℵˢⁱ

    return Qᵢₒ, T★, S★, q
end

# Helper to get conductive flux parameters (κ, Tˢⁱ) - dispatches on flux type
@inline conductive_flux_parameters(::NoInternalFluxTEF, ice_state, ℰ) = (zero(ℰ), zero(ℰ))

@inline function conductive_flux_parameters(flux::ConductiveFluxTEF, ice_state, ℰ)
    h  = ice_state.h
    hc = ice_state.hc
    Tˢⁱ = ice_state.T
    k  = effective_conductivity(flux.conductive_flux, h)
    # Set κ to zero when h < hc (ice not consolidated)
    consolidated = h ≥ hc
    κ = ifelse(consolidated, k / (h * ℰ), zero(h))
    return κ, Tˢⁱ
end

"""
    solve_interface_conditions(flux::ThreeEquationHeatFlux, Tᵒᶜ, Sᵒᶜ, ice_state, αₕ, αₛ, u★, ℰ, ρᵒᶜ, cᵒᶜ, liquidus)

Solve the three-equation system for interface temperature, salinity, and melt rate.

The three equations are:
1. Heat balance: ``ρᵒᶜ cᵒᶜ αₕ u★ (Tᵒᶜ - T★) + κ (Tˢⁱ - T★) = ℰ q``
2. Salt balance: ``ρᵒᶜ αₛ u★ (Sᵒᶜ - S★) = q (S★ - Sˢⁱ)``
3. Freezing point: ``T★ = Tₘ(S★)``

where `κ = k/(h ℰ)` is the conductive heat transfer coefficient (zero for `NoInternalFluxTEF`).

Arguments
=========
- `ice_state`: NamedTuple with fields `S`, `h`, `hc`, `ℵ`, `T` (internal temperature)

Returns `(T★, S★, q)` where q is the melt rate (positive for melting).
"""
@inline function solve_interface_conditions(flux::ThreeEquationHeatFlux, Tᵒᶜ, Sᵒᶜ, ice_state,
                                            αₕ, αₛ, u★, ℰ, ρᵒᶜ, cᵒᶜ, liquidus::LinearLiquidus)
    Sˢⁱ = ice_state.S

    # Get conductive flux parameters - dispatches on flux type
    κ, Tˢⁱ = conductive_flux_parameters(flux, ice_state, ℰ)

    λ₁ = - liquidus.salinity_slope
    λ₂ =   liquidus.freshwater_melting_temperature

    # Transfer coefficients
    η = ρᵒᶜ * cᵒᶜ * αₕ * u★ / ℰ  # turbulent heat
    γ = ρᵒᶜ * αₛ * u★           # turbulent salt
    θ = η + κ                  # total heat

    # Quadratic coefficients: a S★² + b S★ + c = 0
    a = θ * λ₁
    b = -γ - η * Tᵒᶜ - κ * Tˢⁱ + θ * (λ₂ - λ₁ * Sˢⁱ)
    c = γ * Sᵒᶜ + (η * Tᵒᶜ + κ * Tˢⁱ - θ * λ₂) * Sˢⁱ

    # Solve quadratic with zero-safe reciprocal (MITgcm approach)
    ξ = ifelse(a == zero(a), zero(a), one(a) / (2a))
    Δ = max(b^2 - 4a * c, zero(a))
    S★ = (-b - sqrt(Δ)) * ξ
    S★ = ifelse(S★ < zero(S★), (-b + sqrt(Δ)) * ξ, S★)

    # Interface temperature from liquidus
    T★ = melting_temperature(liquidus, S★)

    # Melt rate from heat balance
    q = η * (Tᵒᶜ - T★) + κ * (Tˢⁱ - T★)

    return T★, S★, q
end

#####
##### Interface heat flux with friction velocity
#####

@inline salt_transfer_coefficient(::IceBathHeatFlux{FT}) where FT = zero(FT)
@inline salt_transfer_coefficient(flux::ThreeEquationHeatFlux) = flux.salt_transfer_coefficient

@inline function interface_heat_flux(friction_velocity, flux_formulation, i, j, k, grid, τₛ, clock, fields,
                                     ocean_state, ice_state, liquidus, ocean_properties, ℰ)
    ρᵒᶜ = ocean_properties.reference_density
    u★ = get_friction_velocity(friction_velocity, i, j, k, grid, τₛ, clock, fields, ρᵒᶜ)
    return compute_interface_heat_flux(flux_formulation, ocean_state, ice_state, liquidus, ocean_properties, ℰ, u★)
end

# The neutral solution gives Tb and Sb for the buoyancy flux, which sets the stable u★ for the final solution
@inline function interface_heat_flux(fv::LawOfTheWallFrictionVelocity, flux_formulation, i, j, k, grid, τₛ, clock, fields,
                                     ocean_state, ice_state, liquidus, ocean_properties, ℰ)
    ρᵒᶜ = ocean_properties.reference_density
    u★₀ = get_friction_velocity(fv, i, j, k, grid, τₛ, clock, fields, ρᵒᶜ)
    _, Tb, Sb, _ = compute_interface_heat_flux(flux_formulation, ocean_state, ice_state, liquidus, ocean_properties, ℰ, u★₀)

    Tᵒᶜ = ocean_state.T
    Sᵒᶜ = ocean_state.S
    Z = zero(Tᵒᶜ)
    α = SeawaterPolynomials.thermal_expansion(Tᵒᶜ, Sᵒᶜ, Z, fv.equation_of_state)
    β = SeawaterPolynomials.haline_contraction(Tᵒᶜ, Sᵒᶜ, Z, fv.equation_of_state)
    αₕ = flux_formulation.heat_transfer_coefficient
    αₛ = salt_transfer_coefficient(flux_formulation)
    g  = fv.gravitational_acceleration
    b̃  = g * (β * αₛ * (Sᵒᶜ - Sb) - α * αₕ * (Tᵒᶜ - Tb))

    u★ = stable_friction_velocity(fv, i, j, k, grid, τₛ, fields, b̃)

    return compute_interface_heat_flux(flux_formulation, ocean_state, ice_state, liquidus, ocean_properties, ℰ, u★)
end

#####
##### Show methods
#####

Base.summary(::IceBathHeatFlux{FT}) where FT = "IceBathHeatFlux{$FT}"
Base.summary(::ThreeEquationHeatFlux{FT}) where FT = "ThreeEquationHeatFlux{$FT}"

function Base.show(io::IO, flux::IceBathHeatFlux)
    print(io, summary(flux), '\n')
    print(io, "├── heat_transfer_coefficient: ", flux.heat_transfer_coefficient, '\n')
    print(io, "└── friction_velocity: ", flux.friction_velocity)
end

function Base.show(io::IO, flux::ThreeEquationHeatFlux)
    print(io, summary(flux), '\n')
    print(io, "├── heat_transfer_coefficient: ", flux.heat_transfer_coefficient, '\n')
    print(io, "├── salt_transfer_coefficient: ", flux.salt_transfer_coefficient, '\n')
    print(io, "└── friction_velocity: ", flux.friction_velocity)
end
