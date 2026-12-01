using ClimaSeaIce.SeaIceDynamics: x_momentum_stress, y_momentum_stress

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

@inline τᶜᶜᶜ(i, j, k, grid, τₛ, clock, fields) =
    sqrt(ℑxᶜᵃᵃ(i, j, k, grid, τˣ², τₛ, clock, fields) + ℑyᵃᶜᵃ(i, j, k, grid, τʸ², τₛ, clock, fields))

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
@inline get_friction_velocity(::MomentumBasedFrictionVelocity, i, j, k, grid, τₛ, clock, fields, ρᵒᶜ) =
    sqrt(τᶜᶜᶜ(i, j, k, grid, τₛ, clock, fields) / ρᵒᶜ)
