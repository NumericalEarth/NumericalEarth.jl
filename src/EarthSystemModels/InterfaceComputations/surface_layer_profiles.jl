#####
##### Similarity profiles above an interface, at one point, from the scales its solve stored
#####

# The stored scales, the Monin–Obukhov length as bounded at the surface-layer height, and the resolved roughness lengths.
@inline function stored_similarity_scales(ℱ, upper, stored)
    ℂᵃᵗ = upper.thermodynamics_parameters
    Tⁱⁿ = stored.interface_temperature
    qⁱⁿ = stored.interface_specific_humidity
    u★  = stored.friction_velocity
    θ★  = stored.temperature_scale
    q★  = stored.water_vapor_scale
    b★  = buoyancy_scale(θ★, q★, ℂᵃᵗ, Tⁱⁿ, qⁱⁿ, upper.gravitational_acceleration)
    Δhᵈ = upper.surface_layer_height - ℱ.zero_plane_displacement
    L★  = bounded_obukhov_length(ℱ.stability_functions.momentum, Δhᵈ, monin_obukhov_length(u★, b★, ℱ.von_karman_constant))

    # The admissible roughness formulations do not read the bulk velocity.
    U   = zero(u★)
    ℓu₀ = roughness_length(ℱ.roughness_lengths.momentum, u★, U, ℂᵃᵗ, Tⁱⁿ)
    ℓθ₀ = roughness_length(ℱ.roughness_lengths.temperature, ℓu₀, u★, U, ℂᵃᵗ, Tⁱⁿ)
    ℓq₀ = roughness_length(ℱ.roughness_lengths.water_vapor, ℓu₀, u★, U, ℂᵃᵗ, Tⁱⁿ)

    return (; L★, Tⁱⁿ, qⁱⁿ, u★, θ★, q★, ℓu₀, ℓθ₀, ℓq₀)
end

# The similarity profile `Π` at the geometric height `z`, undefined inside the roughness sublayer. `max` keeps the
# logarithm's argument positive there so the `NaN` comes from this branch rather than from a domain error.
@inline function displaced_similarity_profile(ℱ, ψ, z, ℓ₀, L★)
    zᵈ = z - ℱ.zero_plane_displacement
    Π  = similarity_profile(ℱ.similarity_form, ψ, max(zᵈ, ℓ₀), ℓ₀, L★)
    return ifelse(zᵈ ≤ ℓ₀, convert(typeof(Π), NaN), Π)
end

# A zero scale leaves the profile at the interface value: inactive cells store zero scales alongside a zero roughness
# length, whose profile is infinite.
@inline function similarity_theory_state(φₛ, φ★, ϰ, Π)
    φ = φₛ + φ★ * Π / ϰ
    return ifelse(φ★ == 0, φₛ, φ)
end

# The velocity the solve subtracted from the atmosphere's: the ocean's for a relative velocity over water.
@inline profile_surface_velocity(::RelativeVelocity, ::WaterSurface, ocean) = (ocean.x_velocity, ocean.y_velocity)
@inline profile_surface_velocity(velocity_difference, surface, lower)     = (0, 0)

# The velocity relative to the interface: the profile speed along `- ρτ / |ρτ|`, the direction of the velocity
# difference the solve saw.
@inline function profile_velocity_difference(ℱ, scales, inputs, stored, uˢ, vˢ, z, ::Val{true})
    Πu  = displaced_similarity_profile(ℱ, ℱ.stability_functions.momentum, z, scales.ℓu₀, scales.L★)
    U   = similarity_theory_state(zero(scales.u★), scales.u★, ℱ.von_karman_constant, Πu)
    ρτˣ = stored.x_wind_stress
    ρτʸ = stored.y_wind_stress
    ρτ  = sqrt(ρτˣ^2 + ρτʸ^2)

    return ifelse(ρτ == 0, zero(U), -U * ρτˣ / ρτ),
           ifelse(ρτ == 0, zero(U), -U * ρτʸ / ρτ)
end

# The atmosphere's velocity difference scaled by the profile, `Π(z - d) / Π(Δh - d)`.
@inline function profile_velocity_difference(ℱ, scales, inputs, stored, uˢ, vˢ, z, ::Val{false})
    ψu = ℱ.stability_functions.momentum
    Δh = inputs.upper.surface_layer_height
    Πu = displaced_similarity_profile(ℱ, ψu, z, scales.ℓu₀, scales.L★)
    Πh = displaced_similarity_profile(ℱ, ψu, Δh, scales.ℓu₀, scales.L★)
    Δu = inputs.upper.x_velocity - uˢ
    Δv = inputs.upper.y_velocity - vˢ

    return Δu * Πu / Πh * (scales.u★ != 0),
           Δv * Πu / Πh * (scales.u★ != 0)
end

"""
    AboveDisplacement(height)

A surface-layer diagnostic height measured from the zero-plane displacement `d` instead of from the interface, so that
it sits at the geometric height `height + d`. A plain number is measured from the interface.
"""
struct AboveDisplacement{FT}
    height :: FT
end

convert_height(FT, height::Number) = convert(FT, height)
convert_height(FT, above_displacement::AboveDisplacement) = AboveDisplacement(convert(FT, above_displacement.height))

@inline geometric_height(ℱ, height::Number) = height
@inline geometric_height(ℱ, above_displacement::AboveDisplacement) = above_displacement.height + ℱ.zero_plane_displacement

"""
$(SIGNATURES)

The value of `variable` (`Val(:u)`, `Val(:v)`, `Val(:T)` or `Val(:q)`) at `height` above the interface (an `AboveDisplacement` above the zero-plane displacement) of
`formulation`, from the scales its solve `stored` at the point and its `inputs`: the similarity profile
`φ(z) = φₛ + φ★ Π(z - d, ℓ_φ, L★) / ϰ`. The temperature is in situ, the wind relative to the surface's own velocity
plus that velocity; `include_subgrid_velocities` (a `Val`) builds the wind from the stored `u★` instead of the
atmosphere's velocity difference.
"""
@inline function surface_layer_profile(f::AtmosphereSurfaceFluxes, inputs, stored, variable, height, include_subgrid_velocities)
    ℱ      = f.turbulent_fluxes
    z      = geometric_height(ℱ, height)
    scales = stored_similarity_scales(ℱ, inputs.upper, stored)
    return similarity_profile_value(variable, f, ℱ, scales, inputs, stored, z, include_subgrid_velocities)
end

@inline function similarity_profile_value(::Val{:u}, f, ℱ, scales, inputs, stored, z, subgrid)
    uˢ, vˢ = profile_surface_velocity(f.velocity_difference, f.surface, inputs.lower)
    Δu, Δv = profile_velocity_difference(ℱ, scales, inputs, stored, uˢ, vˢ, z, subgrid)
    return uˢ + Δu
end

@inline function similarity_profile_value(::Val{:v}, f, ℱ, scales, inputs, stored, z, subgrid)
    uˢ, vˢ = profile_surface_velocity(f.velocity_difference, f.surface, inputs.lower)
    Δu, Δv = profile_velocity_difference(ℱ, scales, inputs, stored, uˢ, vˢ, z, subgrid)
    return vˢ + Δv
end

# `θ★` scales a potential temperature referenced to z = 0; the profile is in situ.
@inline function similarity_profile_value(::Val{:T}, f, ℱ, scales, inputs, stored, z, subgrid)
    upper = inputs.upper
    Πθ    = displaced_similarity_profile(ℱ, ℱ.stability_functions.temperature, z, scales.ℓθ₀, scales.L★)
    θ     = similarity_theory_state(scales.Tⁱⁿ, scales.θ★, ℱ.von_karman_constant, Πθ)
    cᵖᵐ   = AtmosphericThermodynamics.cp_m(upper.thermodynamics_parameters, upper.specific_humidity)
    return θ - upper.gravitational_acceleration * z / cᵖᵐ
end

@inline function similarity_profile_value(::Val{:q}, f, ℱ, scales, inputs, stored, z, subgrid)
    Πq = displaced_similarity_profile(ℱ, ℱ.stability_functions.water_vapor, z, scales.ℓq₀, scales.L★)
    return similarity_theory_state(scales.qⁱⁿ, scales.q★, ℱ.von_karman_constant, Πq)
end

# A tile's stored scales and interface state under the names of a single surface, with the blended stress direction,
# which both tiles share.
@inline tile_profile_states(::Val{names}, stored) where names =
    merge(NamedTuple{profile_state_names}(values(NamedTuple{names}(stored))),
          (x_wind_stress = stored.x_wind_stress, y_wind_stress = stored.y_wind_stress))

# The cover blend of the tiles' profiles; a zero-area tile's profile can be `NaN` (below its roughness length), and
# `0 * NaN = NaN`.
@inline function surface_layer_profile(interface::TiledLandInterface, inputs, stored, variable, z, subgrid)
    f         = clamp(first(interface.cover_fraction), 0, 1)
    vegetated = surface_layer_profile(interface.vegetated, inputs, tile_profile_states(Val(vegetated_state_names), stored), variable, z, subgrid)
    bare      = surface_layer_profile(interface.bare,      inputs, tile_profile_states(Val(bare_state_names),      stored), variable, z, subgrid)
    return ifelse(f == 0, bare, ifelse(f == 1, vegetated, f * vegetated + (1 - f) * bare))
end

"""
$(SIGNATURES)

Throws unless the surface-layer profile of `formulation` at height `z` can be evaluated from its stored scales:
`SimilarityTheoryFluxes` whose momentum roughness does not depend on the wind, `z` above its zero-plane displacement.
"""
function validate_surface_layer_profile(interface::TiledLandInterface, z)
    validate_surface_layer_profile(interface.vegetated, z)
    validate_surface_layer_profile(interface.bare, z)
    return nothing
end

function validate_surface_layer_profile(f::AtmosphereSurfaceFluxes, z)
    ℱ = f.turbulent_fluxes
    ℱ isa SimilarityTheoryFluxes ||
        throw(ArgumentError("surface_layer_diagnostics requires SimilarityTheoryFluxes, found $(summary(ℱ))"))

    ℓu = ℱ.roughness_lengths.momentum
    ℓu isa MomentumRoughnessLength && ℓu.wave_formulation isa WindDependentWaveFormulation &&
        throw(ArgumentError("surface_layer_diagnostics cannot resolve a WindDependentWaveFormulation roughness length from the stored scales"))

    validate_height(ℱ, z)
    return nothing
end

validate_height(ℱ, height::Number) = validate_zero_plane_displacement(ℱ, height)

validate_height(ℱ, above_displacement::AboveDisplacement) =
    above_displacement.height > 0 ||
        throw(ArgumentError("AboveDisplacement heights must be positive, found $(above_displacement.height) m"))
