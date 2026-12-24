using ClimaSeaIce.SeaIceDynamics: x_momentum_stress, y_momentum_stress, SemiImplicitStress
using Oceananigans.Operators: Δzᶜᶜᶜ
using SeawaterPolynomials: SeawaterPolynomials
using SeawaterPolynomials.TEOS10: TEOS10EquationOfState

"""
    MomentumBasedFrictionVelocity

A friction velocity formulation that computes the friction velocity from the sea ice-ocean stress,

```math
u_* = \\sqrt{\\frac{|\\boldsymbol{\\tau}|}{\\rho_o}}
```

where ``|\\boldsymbol{\\tau}|`` is the magnitude of the total sea ice-ocean stress (for a quadratic drag,
``ρₑ Cᴰ |Δ𝐮|²`` with ``Δ𝐮`` the ice-ocean velocity difference) and ρᵒᶜ is the ocean reference density.

Example
=======

```jldoctest
using NumericalEarth.EarthSystemModels: MomentumBasedFrictionVelocity

fv = MomentumBasedFrictionVelocity()

# output
MomentumBasedFrictionVelocity (computed from momentum stresses)
```
"""
struct MomentumBasedFrictionVelocity end

@inline τˣ²(i, j, k, grid, τₛ, clock, fields) = x_momentum_stress(i, j, k, grid, τₛ, clock, fields)^2
@inline τʸ²(i, j, k, grid, τₛ, clock, fields) = y_momentum_stress(i, j, k, grid, τₛ, clock, fields)^2

@inline τᶜᶜᶜ(i, j, k, grid, τₛ, clock, fields) = sqrt(ℑxᶜᵃᵃ(i, j, k, grid, τˣ², τₛ, clock, fields) + ℑyᵃᶜᵃ(i, j, k, grid, τʸ², τₛ, clock, fields))

Base.summary(::MomentumBasedFrictionVelocity) = "MomentumBasedFrictionVelocity"

function Base.show(io::IO, ::MomentumBasedFrictionVelocity)
    print(io, "MomentumBasedFrictionVelocity (computed from momentum stresses)")
end

"""
$(TYPEDSIGNATURES)

Return the friction velocity at grid point `(i, j)`.

For a constant friction velocity (`u★::Number`), returns the value directly.
For `MomentumBasedFrictionVelocity`, computes ``u_* = \\sqrt{|\\boldsymbol{\\tau}| / \\rho_o}`` from
the total sea ice-ocean stress `τₛ` evaluated at level `k` with the sea ice `fields` (velocities).
"""
@inline get_friction_velocity(u★::Number, i, j, k, grid, τₛ, clock, fields, ρᵒᶜ) = u★
@inline get_friction_velocity(::MomentumBasedFrictionVelocity, i, j, k, grid, τₛ, clock, fields, ρᵒᶜ) = sqrt(τᶜᶜᶜ(i, j, k, grid, τₛ, clock, fields) / ρᵒᶜ)

#####
##### Law-of-the-wall friction velocity with stable Monin-Obukhov correction
#####

"""
$(TYPEDEF)

A friction velocity formulation that computes the friction velocity from the logarithmic law of the wall
in the ice-ocean surface layer, corrected for the stabilizing buoyancy flux of melt water,

```math
u_* = \\frac{ϰ |Δ𝐮|}{\\log(z_r / z_0) + β_m z_r / L} ,
\\qquad
L = \\frac{u_*^3}{ϰ B} ,
```

where ``Δ𝐮`` is the difference between the ocean reference velocity of the sea ice-ocean stress and the sea-ice
velocity, ``ϰ`` is the von Kármán constant, ``z_0`` is the roughness length of the ice underside, ``β_m`` is the
stable Businger-Dyer constant and ``L`` is the Obukhov length.
The ocean reference velocity is a mean over the top cell (or over the top `reference_depth` meters),
so ``z_r = D / e`` is the depth at which the logarithmic profile equals its mean over the layer of thickness ``D``.

The buoyancy flux at the interface,

```math
B = g u_* \\left [ β α_s (S - S_b) - α α_h (T - T_b) \\right ] ,
```

follows from the interface temperature ``T_b`` and salinity ``S_b`` of the heat flux formulation, with
thermal expansion ``α`` and haline contraction ``β`` evaluated from `equation_of_state` at the ocean surface state.
The correction is applied only when ``B > 0`` (stabilizing, typically under melting ice); otherwise the neutral
law of the wall is used. In strongly stable conditions where the Monin-Obukhov balance has no solution,
``u_*`` takes its minimum value, half of the neutral value.

The friction velocity only enters the interfacial heat and salt exchange: the sea ice-ocean momentum stress
is unchanged. Because ``z_0`` describes the skin roughness of the ice underside, this separates the melt
from the total (skin plus form) drag that sets the sea-ice momentum balance.

Requires a sea-ice model with dynamics that uses a `SemiImplicitStress` sea ice-ocean stress.

Example
=======

```jldoctest
using NumericalEarth.EarthSystemModels: LawOfTheWallFrictionVelocity

fv = LawOfTheWallFrictionVelocity(roughness_length = 0.01)

# output
LawOfTheWallFrictionVelocity{Float64}
├── roughness_length: 0.01
├── reference_depth: top cell
├── von_karman_constant: 0.4
└── stability_constant: 5.0
```

References
==========

- [mcphee2008air](@citet): McPhee, M. G. (2008). *Air-Ice-Ocean Interaction: Turbulent Ocean Boundary Layer
  Exchange Processes*. Springer.
"""
struct LawOfTheWallFrictionVelocity{FT, D, E}
    roughness_length :: FT
    reference_depth :: D
    von_karman_constant :: FT
    stability_constant :: FT
    gravitational_acceleration :: FT
    equation_of_state :: E
end

"""
$(TYPEDSIGNATURES)

Construct a `LawOfTheWallFrictionVelocity`.

Keyword Arguments
=================

- `roughness_length`: roughness length ``z_0`` of the ice underside, in meters. Required.
- `reference_depth`: depth over which the ocean reference velocity of the sea ice-ocean stress is averaged.
  Must match the `sea_ice_ocean_drag_reference_depth` used for the sea-ice dynamics.
  Default: `nothing`, i.e. the top ocean cell.
- `von_karman_constant`: von Kármán constant ``ϰ``. Default: 0.4.
- `stability_constant`: stable Businger-Dyer constant ``β_m``. Default: 5.
- `gravitational_acceleration`: Default: `Oceananigans.defaults.gravitational_acceleration`.
- `equation_of_state`: equation of state for the thermal expansion and haline contraction.
  Default: `TEOS10EquationOfState(FT)`.
"""
function LawOfTheWallFrictionVelocity(FT::DataType = Oceananigans.defaults.FloatType;
                                      roughness_length,
                                      reference_depth = nothing,
                                      von_karman_constant = 0.4,
                                      stability_constant = 5,
                                      gravitational_acceleration = Oceananigans.defaults.gravitational_acceleration,
                                      equation_of_state = TEOS10EquationOfState(FT))

    reference_depth = convert_reference_depth(FT, reference_depth)

    return LawOfTheWallFrictionVelocity(convert(FT, roughness_length),
                                        reference_depth,
                                        convert(FT, von_karman_constant),
                                        convert(FT, stability_constant),
                                        convert(FT, gravitational_acceleration),
                                        equation_of_state)
end

convert_reference_depth(FT, ::Nothing) = nothing
convert_reference_depth(FT, depth) = convert(FT, depth)

Base.summary(::LawOfTheWallFrictionVelocity{FT}) where FT = "LawOfTheWallFrictionVelocity{$FT}"

describe_reference_depth(::Nothing) = "top cell"
describe_reference_depth(depth) = string(depth, " m")

function Base.show(io::IO, fv::LawOfTheWallFrictionVelocity)
    print(io, summary(fv), '\n')
    print(io, "├── roughness_length: ", fv.roughness_length, '\n')
    print(io, "├── reference_depth: ", describe_reference_depth(fv.reference_depth), '\n')
    print(io, "├── von_karman_constant: ", fv.von_karman_constant, '\n')
    print(io, "└── stability_constant: ", fv.stability_constant)
end

@inline Δu²ᶠᶜᶜ(i, j, k, grid, τₛ, fields) = @inbounds (τₛ.uₑ[i, j, k] - fields.u[i, j, k])^2
@inline Δv²ᶜᶠᶜ(i, j, k, grid, τₛ, fields) = @inbounds (τₛ.vₑ[i, j, k] - fields.v[i, j, k])^2

@inline relative_speedᶜᶜᶜ(i, j, k, grid, τₛ::SemiImplicitStress, fields) =
    sqrt(ℑxᶜᵃᵃ(i, j, k, grid, Δu²ᶠᶜᶜ, τₛ, fields) + ℑyᵃᶜᵃ(i, j, k, grid, Δv²ᶜᶠᶜ, τₛ, fields))

@inline reference_layer_thickness(::Nothing, i, j, k, grid) = Δzᶜᶜᶜ(i, j, k, grid)
@inline reference_layer_thickness(depth, i, j, k, grid) = depth

# Depth where the log profile equals its mean over a layer of thickness D: ln(zᵣ/z₀) = ln(D/z₀) - 1
@inline function reference_log_factor(fv::LawOfTheWallFrictionVelocity, i, j, k, grid)
    D = reference_layer_thickness(fv.reference_depth, i, j, k, grid)
    z₀ = fv.roughness_length
    # Floor keeps u★ finite where the reference layer is not much thicker than z₀
    return max(log(D / z₀) - 1, one(z₀))
end

# Neutral law of the wall
@inline function get_friction_velocity(fv::LawOfTheWallFrictionVelocity, i, j, k, grid, τₛ, clock, fields, ρᵒᶜ)
    ϰ = fv.von_karman_constant
    ℓ = reference_log_factor(fv, i, j, k, grid)
    return ϰ * relative_speedᶜᶜᶜ(i, j, k, grid, τₛ, fields) / ℓ
end

# Solves u★ ℓ + βₘ ϰ zᵣ b̃ / u★ = ϰ |Δu| with B = u★ b̃, the positive root of ℓ u★² - ϰ |Δu| u★ + βₘ ϰ zᵣ b̃ = 0
@inline function stable_friction_velocity(fv::LawOfTheWallFrictionVelocity, i, j, k, grid, τₛ, fields, b̃)
    ϰ  = fv.von_karman_constant
    βₘ = fv.stability_constant
    ℓ  = reference_log_factor(fv, i, j, k, grid)
    zᵣ = reference_layer_thickness(fv.reference_depth, i, j, k, grid) / ℯ
    U  = ϰ * relative_speedᶜᶜᶜ(i, j, k, grid, τₛ, fields)
    b̃⁺ = max(b̃, zero(b̃))
    Δ  = max(U^2 - 4 * ℓ * βₘ * ϰ * zᵣ * b̃⁺, zero(U))
    return (U + sqrt(Δ)) / (2ℓ)
end
