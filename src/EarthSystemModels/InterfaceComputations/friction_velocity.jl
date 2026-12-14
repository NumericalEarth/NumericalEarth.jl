"""
    MomentumBasedFrictionVelocity

A friction velocity formulation that computes the friction velocity from momentum stresses.

The friction velocity is computed as:
```math
u_* = \\sqrt{\\frac{|\\boldsymbol{\\tau}|}{\\rho_o}}
```
where τ is the magnitude of the momentum stress vector and ρᵒᶜ is the ocean reference density.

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

@inline ϕ²(i, j, k, grid, ϕ)        = @inbounds ϕ[i, j, k]^2
@inline τᶜᶜᶜ(i, j, k, grid, τˣ, τʸ) = @inbounds sqrt(ℑxᶜᵃᵃ(i, j, k, grid, ϕ², τˣ) + ℑyᵃᶜᵃ(i, j, k, grid, ϕ², τʸ))

Base.summary(::MomentumBasedFrictionVelocity) = "MomentumBasedFrictionVelocity"

function Base.show(io::IO, ::MomentumBasedFrictionVelocity)
    print(io, "MomentumBasedFrictionVelocity (computed from momentum stresses)")
end

"""
$(TYPEDEF)

A friction velocity formulation that computes the friction velocity from the
speed of the ocean relative to the ice,

```math
u_*^2 = C_d \\, (|Δ\\boldsymbol{u}|^2 + u_\\mathrm{tidal}^2) ,
```

where ``C_d`` is a quadratic drag coefficient (default ``C_d = 0.0015``) and ``u_\\mathrm{tidal}``
is an RMS tidal velocity that keeps the friction velocity (and thus the melt
rate) from vanishing when the resolved flow is at rest (ISOMIP+ uses
``u_\\mathrm{tidal} = 0.01`` m/s; default 0). Under an ice shelf ``|Δ\\boldsymbol{u}|^2`` is the
ocean speed averaged over the boundary layer beneath the ice base; under sea ice it is the speed of the
top ocean cell relative to the ice, using the ocean velocities of the sea-ice drag.

$(TYPEDFIELDS)
"""
struct VelocityBasedFrictionVelocity{FT}
    "quadratic drag coefficient ``C_d``"
    drag_coefficient :: FT
    "RMS tidal velocity, which keeps ``u_*`` from vanishing at rest"
    tidal_velocity :: FT
end

"""
$(TYPEDSIGNATURES)

Construct a [`VelocityBasedFrictionVelocity`](@ref).
"""
function VelocityBasedFrictionVelocity(FT::DataType = Oceananigans.defaults.FloatType;
                                       drag_coefficient = 0.0015,
                                       tidal_velocity = 0)
    return VelocityBasedFrictionVelocity(convert(FT, drag_coefficient),
                                         convert(FT, tidal_velocity))
end

Base.summary(::VelocityBasedFrictionVelocity) = "VelocityBasedFrictionVelocity"

function Base.show(io::IO, fv::VelocityBasedFrictionVelocity)
    print(io, "VelocityBasedFrictionVelocity(drag_coefficient = ", fv.drag_coefficient,
              ", tidal_velocity = ", fv.tidal_velocity, ")")
end

"""
$(TYPEDSIGNATURES)

Return the friction velocity at the ice–ocean interface of `column` at `(i, j, k)`.
A `Number` is returned as-is, `MomentumBasedFrictionVelocity` uses the ice–ocean stress in `fluxes`,
and `VelocityBasedFrictionVelocity` uses the `relative_speed²` of the ocean beneath the ice of `column`.
"""
@inline ice_ocean_friction_velocity(u★::Number, column, i, j, k, grid, fluxes, properties) = u★

@inline ice_ocean_friction_velocity(::MomentumBasedFrictionVelocity, column, i, j, k, grid, fluxes, properties) =
    sqrt(τᶜᶜᶜ(i, j, 1, grid, fluxes.x_momentum, fluxes.y_momentum) / properties.reference_density)

@inline function ice_ocean_friction_velocity(fv::VelocityBasedFrictionVelocity, column, i, j, k, grid, fluxes, properties)
    U² = relative_speed²(column, i, j, k, grid, properties)
    return sqrt(fv.drag_coefficient * (U² + fv.tidal_velocity^2))
end

function relative_speed² end
