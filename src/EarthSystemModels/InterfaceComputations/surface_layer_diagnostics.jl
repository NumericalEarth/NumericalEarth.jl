using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Fields: ZeroField
using Oceananigans.Operators: ℑxᶜᵃᵃ, ℑyᵃᶜᵃ

using ..EarthSystemModels: DegreesKelvin

# Per-cell scales re-derived from what the flux solve stored: the characteristic scales,
# the Monin--Obukhov length as bounded at the surface-layer height, and the resolved roughness lengths.
@inline function local_similarity_scales(i, j, interface_state)
    ℱ = local_flux_formulation(interface_state.flux_formulation, i, j)
    ℂᵃᵗ = interface_state.thermodynamics_parameters

    @inbounds begin
        Tⁱⁿ = convert_to_kelvin(interface_state.temperature_units, interface_state.temperature[i, j, 1])
        qⁱⁿ = interface_state.specific_humidity[i, j, 1]
        u★ = interface_state.fluxes.friction_velocity[i, j, 1]
        θ★ = interface_state.fluxes.temperature_scale[i, j, 1]
        q★ = interface_state.fluxes.water_vapor_scale[i, j, 1]
    end

    b★ = buoyancy_scale(θ★, q★, ℂᵃᵗ, Tⁱⁿ, qⁱⁿ, interface_state.gravitational_acceleration)
    Δh = state2dindex(interface_state.surface_layer_height, i, j)
    _, L★ = displaced_obukhov_length(ℱ, Δh, monin_obukhov_length(u★, b★, ℱ.von_karman_constant))

    # The admissible roughness formulations do not read the bulk velocity.
    U = zero(u★)
    ℓu₀ = roughness_length(ℱ.roughness_lengths.momentum, u★, U, ℂᵃᵗ, Tⁱⁿ)
    ℓθ₀, ℓq₀ = similarity_scalar_roughness_lengths(ℱ, ℓu₀, u★, U, Tⁱⁿ, ℂᵃᵗ)

    return (; formulation = ℱ, L★, Tⁱⁿ, qⁱⁿ, u★, θ★, q★, ℓu₀, ℓθ₀, ℓq₀)
end

# The similarity profile `Π` at the geometric height `z`, undefined inside the
# roughness sublayer. `max` keeps the logarithm's argument positive there so the
# `NaN` comes from this branch rather than from a domain error.
@inline function displaced_similarity_profile(ℱ, ψ, z, ℓ₀, L★)
    zᵈ = z - ℱ.zero_plane_displacement
    Π = similarity_profile(ℱ.similarity_form, ψ, max(zᵈ, ℓ₀), ℓ₀, L★)
    return ifelse(zᵈ ≤ ℓ₀, convert(typeof(Π), NaN), Π)
end

# A zero scale leaves the profile at the interface value: inactive cells store zero
# scales alongside a zero roughness length, whose profile is infinite.
@inline function similarity_theory_state(φₛ, φ★, ϰ, Π)
    φ = φₛ + φ★ * Π / ϰ
    return ifelse(φ★ == 0, φₛ, φ)
end

# The velocity relative to the interface: the profile speed along `- ρτ / |ρτ|`, the unit
# vector of the velocity difference the flux solve saw.
@inline function similarity_theory_velocity_difference(i, j, grid, ::Val{true}, interface_state, z)
    scales = local_similarity_scales(i, j, interface_state)
    ℱ = scales.formulation
    Πu = displaced_similarity_profile(ℱ, ℱ.stability_functions.momentum, z, scales.ℓu₀, scales.L★)
    U = similarity_theory_state(zero(scales.u★), scales.u★, ℱ.von_karman_constant, Πu)

    @inbounds ρτˣ = interface_state.fluxes.x_momentum[i, j, 1]
    @inbounds ρτʸ = interface_state.fluxes.y_momentum[i, j, 1]
    ρτ = sqrt(ρτˣ^2 + ρτʸ^2)

    return ifelse(ρτ == 0, zero(U), -U * ρτˣ / ρτ),
           ifelse(ρτ == 0, zero(U), -U * ρτʸ / ρτ)
end

# The atmosphere velocity difference scaled by the profile, `Π(z - d) / Π(Δh - d)`.
@inline function similarity_theory_velocity_difference(i, j, grid, ::Val{false}, interface_state, z)
    scales = local_similarity_scales(i, j, interface_state)
    ℱ = scales.formulation
    ψu = ℱ.stability_functions.momentum
    Δh = state2dindex(interface_state.surface_layer_height, i, j)
    Πu = displaced_similarity_profile(ℱ, ψu, z, scales.ℓu₀, scales.L★)
    Πh = displaced_similarity_profile(ℱ, ψu, Δh, scales.ℓu₀, scales.L★)

    kᴺ = size(grid, 3)
    uₛ = ℑxᶜᵃᵃ(i, j, kᴺ, grid, interface_state.surface_velocities.u)
    vₛ = ℑyᵃᶜᵃ(i, j, kᴺ, grid, interface_state.surface_velocities.v)
    @inbounds Δu = interface_state.atmosphere_velocities.u[i, j, 1] - uₛ
    @inbounds Δv = interface_state.atmosphere_velocities.v[i, j, 1] - vₛ

    return Δu * Πu / Πh * (scales.u★ != 0),
           Δv * Πu / Πh * (scales.u★ != 0)
end

"""
    AboveDisplacement(height)

A surface-layer diagnostic height measured from the zero-plane displacement `d` instead of from
the interface, so that it sits at the geometric height `height + d`. A plain number is measured
from the interface.
"""
struct AboveDisplacement{FT}
    height :: FT
end

convert_height(FT, height::Number) = convert(FT, height)
convert_height(FT, above_displacement::AboveDisplacement) = AboveDisplacement(convert(FT, above_displacement.height))

@inline geometric_height(i, j, interface_state, height::Number) = height

@inline function geometric_height(i, j, interface_state, above_displacement::AboveDisplacement)
    d = state2dindex(interface_state.flux_formulation.zero_plane_displacement, i, j)
    return above_displacement.height + d
end

validate_height(flux_formulation, height::Number) = validate_zero_plane_displacement(flux_formulation, height)

validate_height(flux_formulation, above_displacement::AboveDisplacement) =
    above_displacement.height > 0 ||
        throw(ArgumentError("AboveDisplacement heights must be positive, found $(above_displacement.height) m"))

@inline function similarity_theory_x_velocity(i, j, k, grid, interface_state, height)
    z = geometric_height(i, j, interface_state, height)
    Δu, Δv = similarity_theory_velocity_difference(i, j, grid, interface_state.include_subgrid_velocities,
                                                   interface_state, z)
    return ℑxᶜᵃᵃ(i, j, size(grid, 3), grid, interface_state.surface_velocities.u) + Δu
end

@inline function similarity_theory_y_velocity(i, j, k, grid, interface_state, height)
    z = geometric_height(i, j, interface_state, height)
    Δu, Δv = similarity_theory_velocity_difference(i, j, grid, interface_state.include_subgrid_velocities,
                                                   interface_state, z)
    return ℑyᵃᶜᵃ(i, j, size(grid, 3), grid, interface_state.surface_velocities.v) + Δv
end

@inline function similarity_theory_temperature(i, j, k, grid, interface_state, height)
    z = geometric_height(i, j, interface_state, height)
    scales = local_similarity_scales(i, j, interface_state)
    ℱ = scales.formulation
    Πθ = displaced_similarity_profile(ℱ, ℱ.stability_functions.temperature, z, scales.ℓθ₀, scales.L★)
    θ = similarity_theory_state(scales.Tⁱⁿ, scales.θ★, ℱ.von_karman_constant, Πθ)

    # `θ★` scales a potential temperature referenced to z = 0; the diagnostic is in situ.
    @inbounds qᵃᵗ = interface_state.atmosphere_specific_humidity[i, j, 1]
    cᵖᵐ = AtmosphericThermodynamics.cp_m(interface_state.thermodynamics_parameters, qᵃᵗ)
    return θ - interface_state.gravitational_acceleration * z / cᵖᵐ
end

@inline function similarity_theory_specific_humidity(i, j, k, grid, interface_state, height)
    z = geometric_height(i, j, interface_state, height)
    scales = local_similarity_scales(i, j, interface_state)
    ℱ = scales.formulation
    Πq = displaced_similarity_profile(ℱ, ℱ.stability_functions.water_vapor, z, scales.ℓq₀, scales.L★)
    return similarity_theory_state(scales.qⁱⁿ, scales.q★, ℱ.von_karman_constant, Πq)
end

"""
$(TYPEDSIGNATURES)

Return the named tuple `(; u, v, T, q)` of lazy `KernelFunctionOperation`s that evaluate the
Monin--Obukhov profile of `interface` at the requested heights above the interface: the wind
components at `velocity_height`, the in-situ temperature at `temperature_height`, and the
specific humidity at `specific_humidity_height`, all in meters. The heights default to the WMO
observation heights, `velocity_height = 10` and `temperature_height = specific_humidity_height
= 2`, and `interface` defaults to `model.interfaces.atmosphere_land_interface`.

For tiled or snow-covered land, each variable is the area-weighted mean of the two tile profiles.
Pass a tile, such as `interface.vegetated` or `interface.snow`, to obtain its profile.

Each variable is the similarity profile evaluated with the scales that `interface` stored at
the last flux solve,

```math
φ(z) = φₛ + \\frac{φ_★}{ϰ} Π(z - d, ℓ_φ, L_★) ,
```

with the wind direction taken from the stored stress and, over the ocean, the surface current
added back. The profiles are `NaN` inside the roughness sublayer `z - d ≤ ℓ_φ`, and evaluating
them at or below the zero-plane displacement `d` is an error.

The temperature is in situ: `θ_★` scales a potential temperature referenced to `z = 0`, so the
adiabatic increment `g z / cᵖᵐ` is subtracted at the geometric height `z`.

Where the flux solve enhances the bulk velocity with subgrid velocities (convective gustiness,
a mesoscale scale), that enhancement is carried by `u_★`. By default the wind leaves it out,
taking `u_★ = ϰ ΔU / Π(Δh - d)` from the atmosphere velocity difference `ΔU` at the surface-layer
height `Δh`, so that

```math
(u, v)(z) = (uₛ, vₛ) + (Δu, Δv) \\frac{Π(z - d)}{Π(Δh - d)} .
```

With `include_subgrid_velocities = true` the wind is built from the stored `u_★` and exceeds the
profile of the atmosphere wind alone. `T` and `q` are unaffected: their scales are built from the
resolved increments.

A height wrapped in [`AboveDisplacement`](@ref) is measured from each cell's zero-plane
displacement `d` instead of from the interface: `temperature_height = AboveDisplacement(2)`
evaluates `T` 2 m above `d`, at the geometric height `2 + d`. Over cities or canopies
whose displacement exceeds the observation heights, this gives the screen-level diagnostics
above the displaced surface, where the default heights would sit inside the roughness elements.
"""
function surface_layer_diagnostics(model, interface = model.interfaces.atmosphere_land_interface;
                                   velocity_height = 10,
                                   temperature_height = 2,
                                   specific_humidity_height = 2,
                                   include_subgrid_velocities = false)

    isnothing(interface) &&
        throw(ArgumentError("surface_layer_diagnostics requires an atmosphere interface, found nothing"))

    flux_formulation = interface.formulation.turbulent_fluxes

    flux_formulation isa SimilarityTheoryFluxes ||
        throw(ArgumentError("surface_layer_diagnostics requires SimilarityTheoryFluxes, found $(summary(flux_formulation))"))

    ℓu = flux_formulation.roughness_lengths.momentum
    ℓu isa MomentumRoughnessLength && ℓu.wave_formulation isa WindDependentWaveFormulation &&
        throw(ArgumentError("surface_layer_diagnostics cannot resolve a WindDependentWaveFormulation roughness length from the stored scales"))

    for z in (velocity_height, temperature_height, specific_humidity_height)
        validate_height(flux_formulation, z)
    end

    interfaces = model.interfaces
    over_ocean = interface === interfaces.atmosphere_ocean_interface

    temperature_units = if over_ocean
        interfaces.ocean_properties.temperature_units
    elseif interface === interfaces.atmosphere_sea_ice_interface
        interfaces.sea_ice_properties.temperature_units
    else
        DegreesKelvin()
    end

    # The stress is built from the velocity difference the solve saw, so the profile is
    # relative to the same interface velocity.
    surface_velocities = if over_ocean && interface.formulation.velocity_difference isa RelativeVelocity
        ocean_state = interfaces.exchanger.ocean.state
        (u = ocean_state.u, v = ocean_state.v)
    else
        (u = ZeroField(), v = ZeroField())
    end

    grid = interfaces.exchanger.grid
    FT = eltype(grid)

    interface_state = (fluxes = interface.fluxes,
                       temperature = interface.state.temperature,
                       specific_humidity = interface.state.specific_humidity,
                       atmosphere_specific_humidity = interfaces.exchanger.atmosphere.state.q,
                       atmosphere_velocities = (u = interfaces.exchanger.atmosphere.state.u,
                                                v = interfaces.exchanger.atmosphere.state.v),
                       surface_layer_height = interfaces.properties.surface_layer_height,
                       include_subgrid_velocities = Val(include_subgrid_velocities),
                       surface_velocities = surface_velocities,
                       flux_formulation = flux_formulation,
                       temperature_units = temperature_units,
                       thermodynamics_parameters = thermodynamics_parameters(model.atmosphere),
                       gravitational_acceleration = convert(FT, interfaces.properties.gravitational_acceleration))

    SurfaceLayerOperation = KernelFunctionOperation{Center, Center, Nothing}

    return (u = SurfaceLayerOperation(similarity_theory_x_velocity, grid, interface_state, convert_height(FT, velocity_height)),
            v = SurfaceLayerOperation(similarity_theory_y_velocity, grid, interface_state, convert_height(FT, velocity_height)),
            T = SurfaceLayerOperation(similarity_theory_temperature, grid, interface_state, convert_height(FT, temperature_height)),
            q = SurfaceLayerOperation(similarity_theory_specific_humidity, grid, interface_state, convert_height(FT, specific_humidity_height)))
end

function surface_layer_diagnostics(model, interface::TiledLandInterface; kw...)
    vegetated = surface_layer_diagnostics(model, interface.vegetated; kw...)
    bare = surface_layer_diagnostics(model, interface.bare; kw...)
    grid = model.interfaces.exchanger.grid

    return map(vegetated, bare) do vegetated_profile, bare_profile
        KernelFunctionOperation{Center, Center, Nothing}(tiled_surface_layer_profile, grid,
                                                         vegetated_profile, bare_profile,
                                                         interface.cover_fraction, model.clock)
    end
end

function surface_layer_diagnostics(model, interface::SnowCoveredLandInterface; kw...)
    snow = surface_layer_diagnostics(model, interface.snow; kw...)
    snow_free = surface_layer_diagnostics(model, interface.snow_free; kw...)
    grid = model.interfaces.exchanger.grid

    return map(snow, snow_free) do snow_profile, snow_free_profile
        KernelFunctionOperation{Center, Center, Nothing}(tiled_surface_layer_profile, grid,
                                                         snow_profile, snow_free_profile,
                                                         interface.state.snow_cover_fraction, model.clock)
    end
end

@inline function tiled_surface_layer_profile(i, j, k, grid, vegetated, bare, cover_fraction, clock)
    f = clamp(state2dindex(cover_fraction, i, j, grid, Time(clock.time)), 0, 1)
    @inbounds vegetated_value = vegetated[i, j, k]
    @inbounds bare_value = bare[i, j, k]
    # A zero-area tile's profile can be NaN (e.g. below its roughness length), and 0 * NaN = NaN
    return ifelse(f == 0, bare_value, ifelse(f == 1, vegetated_value,
                  f * vegetated_value + (1 - f) * bare_value))
end
