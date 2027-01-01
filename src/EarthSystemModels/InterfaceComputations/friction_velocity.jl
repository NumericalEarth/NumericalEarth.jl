using DocStringExtensions: TYPEDEF
using ClimaSeaIce.SeaIceDynamics: x_momentum_stress, y_momentum_stress

"""
$(TYPEDEF)

A friction velocity formulation that computes the friction velocity from the sea ice-ocean stress,

```math
u_* = \\max \\left( \\sqrt{\\frac{|\\boldsymbol{\\tau}|}{\\rho_o}}, \\, u_{*, \\min} \\right)
```

where ``|\\boldsymbol{\\tau}|`` is the magnitude of the total sea ice-ocean stress (for a quadratic drag,
``ρₑ Cᴰ |Δ𝐮|²`` with ``Δ𝐮`` the ice-ocean velocity difference), ``ρ_o`` is the ocean reference density
and ``u_{*, \\min}`` is `minimum_friction_velocity`, which keeps heat and salt exchange going when the
ice drifts with the ocean. Without sea-ice dynamics the stress is unavailable and ``u_* = u_{*, \\min}``.

The default ``u_{*, \\min} = 0.005`` m/s follows CICE/Icepack.

Example
=======

```jldoctest
using NumericalEarth.EarthSystemModels: MomentumBasedFrictionVelocity

fv = MomentumBasedFrictionVelocity()

# output
MomentumBasedFrictionVelocity(minimum_friction_velocity = 0.005)
```
"""
struct MomentumBasedFrictionVelocity{FT}
    minimum_friction_velocity :: FT
end

"""
$(TYPEDSIGNATURES)

Construct a [`MomentumBasedFrictionVelocity`](@ref) with a floor `minimum_friction_velocity` (default 0.005 m/s).
"""
function MomentumBasedFrictionVelocity(FT::DataType = Oceananigans.defaults.FloatType;
                                       minimum_friction_velocity = 0.005)
    return MomentumBasedFrictionVelocity(convert(FT, minimum_friction_velocity))
end

@inline τˣ²(i, j, k, grid, τₛ, clock, fields) = x_momentum_stress(i, j, k, grid, τₛ, clock, fields)^2
@inline τʸ²(i, j, k, grid, τₛ, clock, fields) = y_momentum_stress(i, j, k, grid, τₛ, clock, fields)^2

@inline τᶜᶜᶜ(i, j, k, grid, τₛ, clock, fields) = sqrt(ℑxᶜᵃᵃ(i, j, k, grid, τˣ², τₛ, clock, fields) + ℑyᵃᶜᵃ(i, j, k, grid, τʸ², τₛ, clock, fields))

Base.summary(::MomentumBasedFrictionVelocity) = "MomentumBasedFrictionVelocity"

function Base.show(io::IO, fv::MomentumBasedFrictionVelocity)
    print(io, "MomentumBasedFrictionVelocity(minimum_friction_velocity = ", fv.minimum_friction_velocity, ")")
end

# A constant friction velocity is not tied to the stress the ocean feels (NumericalEarth#1052)
function deprecate_constant_friction_velocity(u★::Number)
    @warn "A constant `friction_velocity` is deprecated and will be removed: it is inconsistent " *
          "with the ice-ocean stress. Use `MomentumBasedFrictionVelocity()` for sea ice or " *
          "`VelocityBasedFrictionVelocity()` for ice shelves instead."
    return u★
end

deprecate_constant_friction_velocity(friction_velocity) = friction_velocity

"""
$(TYPEDSIGNATURES)

Return the friction velocity at grid point `(i, j)`.

For a constant friction velocity (`u★::Number`), returns the value directly.
For `MomentumBasedFrictionVelocity`, computes ``u_* = \\max(\\sqrt{|\\boldsymbol{\\tau}| / \\rho_o}, u_{*, \\min})`` from
the total sea ice-ocean stress `τₛ` evaluated at level `k` with the sea ice `fields` (velocities),
and returns ``u_{*, \\min}`` without sea-ice dynamics (`τₛ = nothing`).
"""
@inline get_friction_velocity(u★::Number, i, j, k, grid, τₛ, clock, fields, ρᵒᶜ) = u★
@inline get_friction_velocity(fv::MomentumBasedFrictionVelocity, i, j, k, grid, τₛ, clock, fields, ρᵒᶜ) =
    max(sqrt(τᶜᶜᶜ(i, j, k, grid, τₛ, clock, fields) / ρᵒᶜ), fv.minimum_friction_velocity)

@inline get_friction_velocity(fv::MomentumBasedFrictionVelocity, i, j, k, grid, ::Nothing, clock, fields, ρᵒᶜ) =
    fv.minimum_friction_velocity
