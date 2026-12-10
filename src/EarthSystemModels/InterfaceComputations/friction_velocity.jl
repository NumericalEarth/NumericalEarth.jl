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

Base.summary(::MomentumBasedFrictionVelocity) = "MomentumBasedFrictionVelocity"

function Base.show(io::IO, ::MomentumBasedFrictionVelocity)
    print(io, "MomentumBasedFrictionVelocity (computed from momentum stresses)")
end

"""
$(SIGNATURES)

The friction velocity: `u★` itself when it is a number; `√(τ / ρᵒᶜ)`, from the magnitude `τ` of the ice's total stress on
the ocean per ice area, for `MomentumBasedFrictionVelocity`.
"""
@inline friction_velocity(u★::Number, ice, ρᵒᶜ) = u★
@inline friction_velocity(::MomentumBasedFrictionVelocity, ice, ρᵒᶜ) =
    sqrt(sqrt(ice.ice_momentum_squared) / ρᵒᶜ)
