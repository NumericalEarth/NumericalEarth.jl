#####
##### `Snowpack` — one snow layer, of mass `Mˢⁿ` and temperature `Tˢⁿ`, between the atmosphere
##### and the land: snowfall fills it, the surface energy flux and the conduction to the land
##### warm or cool it, and its melt reaches the land with the rain.
#####

"""
$(TYPEDSIGNATURES)

Partition of precipitation into rain and snow by a linear ramp in air temperature: all snow
at or below `all_snow_temperature`, all rain at or above `all_rain_temperature` (K), each a
`Number` or a per-cell `Field`. The defaults are the ramp of CLM5 for landunits other than glaciers
[Lawrence et al. (2019)](@cite lawrence2019community).

```jldoctest
using NumericalEarth

LinearRainSnowRamp()

# output
LinearRainSnowRamp(all_snow_temperature=273.15, all_rain_temperature=275.15)
```
"""
struct LinearRainSnowRamp{S, R}
    all_snow_temperature :: S
    all_rain_temperature :: R
end

LinearRainSnowRamp(FT::Type = Oceananigans.defaults.FloatType;
                   all_snow_temperature = 273.15,
                   all_rain_temperature = 275.15) =
    LinearRainSnowRamp(convert_if_number(FT, all_snow_temperature),
                       convert_if_number(FT, all_rain_temperature))

Adapt.@adapt_structure LinearRainSnowRamp

@inline function snowfall_fraction(ramp::LinearRainSnowRamp, i, j, Tᵃᵗ)
    all_snow_temperature = stateindex(ramp.all_snow_temperature, i, j, 1)
    all_rain_temperature = stateindex(ramp.all_rain_temperature, i, j, 1)
    return clamp((all_rain_temperature - Tᵃᵗ) / (all_rain_temperature - all_snow_temperature), 0, 1)
end

Base.summary(ramp::LinearRainSnowRamp) =
    string("LinearRainSnowRamp(all_snow_temperature=", prettysummary(ramp.all_snow_temperature),
           ", all_rain_temperature=", prettysummary(ramp.all_rain_temperature), ")")

Base.show(io::IO, ramp::LinearRainSnowRamp) = print(io, summary(ramp))

"""
$(TYPEDSIGNATURES)

One snow layer of mass `Mˢⁿ` (kg m⁻²) and temperature `Tˢⁿ` (K), the prognostic state of a
[`SnowCoveredLandInterface`](@ref). The total precipitation is split into rain and snow by
`phase_partition`; the snowfall fills the layer and the rain passes through it to the land.

Snow thinner than `Mᶜʳⁱᵗ` lies unevenly, with depths spread uniformly between zero and a maximum,
so that it covers the fraction `fˢⁿ = min(√(Mˢⁿ / Mᶜʳⁱᵗ), 1)` of the cell. The snow loses the energy
and the ground vapor flux of the snow tile, and conducts heat to the land across half its depth.
Heat that would warm it above the freezing temperature melts it instead, and the melt reaches the
land with the rain.

The layer's enthalpy `Mˢⁿ [cⁱ (Tˢⁿ − Tᶠ) − ℒᶠ]` and mass change only by these fluxes. Snowfall
arrives and sublimation leaves at the freezing temperature.

* `phase_partition` — a [`LinearRainSnowRamp`](@ref).
* `albedo` — `αˢⁿ`, a `Number` or a per-cell `Field`.
* `critical_water_storage` — `Mᶜʳⁱᵗ` (kg m⁻²), the snow mass that covers the whole cell.
* `density`, `thermal_conductivity` — snow density `ρˢⁿ` (kg m⁻³) and conductivity `κˢⁿ` (W m⁻¹ K⁻¹).
* `ice_heat_capacity` — `cⁱ` (J kg⁻¹ K⁻¹).
* `latent_heat_of_fusion` — `ℒᶠ` (J kg⁻¹).
* `freezing_temperature` — `Tᶠ` (K).

```jldoctest
using NumericalEarth

Snowpack()

# output
Snowpack(αˢⁿ=0.8, Mᶜʳⁱᵗ=10.0, phase_partition=LinearRainSnowRamp(all_snow_temperature=273.15, all_rain_temperature=275.15))
```
"""
struct Snowpack{P, A, FT}
    phase_partition        :: P
    albedo                 :: A
    critical_water_storage :: FT
    density                :: FT
    thermal_conductivity   :: FT
    ice_heat_capacity      :: FT
    latent_heat_of_fusion  :: FT
    freezing_temperature   :: FT
end

function Snowpack(FT::Type = Oceananigans.defaults.FloatType;
                  phase_partition = LinearRainSnowRamp(FT),
                  albedo = 0.8,
                  critical_water_storage = 10,
                  density = 250,
                  thermal_conductivity = 0.3,
                  ice_heat_capacity = 2100,
                  latent_heat_of_fusion = 334e3,
                  freezing_temperature = 273.15)
    return Snowpack(phase_partition,
                    convert_if_number(FT, albedo),
                    convert(FT, critical_water_storage),
                    convert(FT, density),
                    convert(FT, thermal_conductivity),
                    convert(FT, ice_heat_capacity),
                    convert(FT, latent_heat_of_fusion),
                    convert(FT, freezing_temperature))
end

Adapt.@adapt_structure Snowpack

Base.summary(snowpack::Snowpack) =
    string("Snowpack(αˢⁿ=", prettysummary(snowpack.albedo),
           ", Mᶜʳⁱᵗ=", prettysummary(snowpack.critical_water_storage),
           ", phase_partition=", summary(snowpack.phase_partition), ")")

Base.show(io::IO, snowpack::Snowpack) = print(io, summary(snowpack))

@inline snow_cover_fraction(snowpack, Mˢⁿ) = min(sqrt(Mˢⁿ / snowpack.critical_water_storage), 1)

# Rain and snowfall of the total precipitation Jʳⁿ + Jˢⁿ at air temperature Tᵃᵗ.
@inline function partition_precipitation(snowpack, i, j, Jʳⁿ, Jˢⁿ, Tᵃᵗ)
    Pˢⁿ = snowfall_fraction(snowpack.phase_partition, i, j, Tᵃᵗ) * (Jʳⁿ + Jˢⁿ)
    return Jʳⁿ + Jˢⁿ - Pˢⁿ, Pˢⁿ
end

# One step of the snow layer under snowfall Pˢⁿ, the vapor flux Jᵛˢⁿ and energy flux 𝒬ˢⁿ of the snow tile, and
# the energy flux 𝒬 of the snow-free tile, all per unit cell area and the last three positive upward. The snow
# sublimates Mˢᵘᵇ = min(Δt Jᵛˢⁿ, Mˢⁿ + Δt Pˢⁿ), paying the latent heat of fusion that 𝒬ˢⁿ does not carry, and
# conducts 𝒬ᶜᵒⁿᵈ = Λˢⁿ (Tˢⁿ − Tˡᵃ) to the land across half its depth Mˢⁿ / (fˢⁿ ρˢⁿ), with the cell-mean
# conductance Λˢⁿ = 2 κˢⁿ ρˢⁿ / max(Mˢⁿ, Mᶜʳⁱᵗ). With mass exchanged at Tᶠ and the snow conducting at Tᶠ,
# the layer's sensible heat relative to ice at Tᶠ becomes
#
#     H̃ = cⁱ Mˢⁿ (Tˢⁿ − Tᶠ) − Δt 𝒬ˢⁿ − ℒᶠ Mˢᵘᵇ − Δt Λˢⁿ (Tᶠ − Tˡᵃ),     M̃ˢⁿ = Mˢⁿ + Δt Pˢⁿ − Mˢᵘᵇ.
#
# H̃ > 0 melts Mᵐᵉˡᵗ = min(H̃ / ℒᶠ, M̃ˢⁿ) at Tᶠ. H̃ < 0 cools the snow to the Tˢⁿⁿ⁺¹ that conducts
# implicitly, cⁱ M̃ˢⁿ (Tˢⁿⁿ⁺¹ − Tᶠ) = H̃ − Δt Λˢⁿ (Tˢⁿⁿ⁺¹ − Tᶠ). The heat left once all the snow has
# melted warms the land, which loses
#
#     𝒬ˢᵒⁱ = 𝒬 − Λˢⁿ (Tˢⁿⁿ⁺¹ − Tˡᵃ) − max(H̃ − ℒᶠ M̃ˢⁿ, 0) / Δt.
#
# Returns the new mass and temperature, the melt and sublimation rates, and 𝒬ˢᵒⁱ.
@inline function snowpack_update(snowpack, Mˢⁿ, Tˢⁿ, Tˡᵃ, Pˢⁿ, Jᵛˢⁿ, 𝒬ˢⁿ, 𝒬, Δt)
    Tᶠ = snowpack.freezing_temperature
    ℒᶠ = snowpack.latent_heat_of_fusion
    cⁱ = snowpack.ice_heat_capacity
    Λˢⁿ = 2 * snowpack.thermal_conductivity * snowpack.density / max(Mˢⁿ, snowpack.critical_water_storage)

    accumulated = Mˢⁿ + Δt * Pˢⁿ
    Mˢᵘᵇ = min(Δt * Jᵛˢⁿ, accumulated)
    M̃ˢⁿ  = accumulated - Mˢᵘᵇ
    H̃    = cⁱ * Mˢⁿ * (Tˢⁿ - Tᶠ) - Δt * 𝒬ˢⁿ - ℒᶠ * Mˢᵘᵇ - Δt * Λˢⁿ * (Tᶠ - Tˡᵃ)

    Mᵐᵉˡᵗ  = clamp(H̃ / ℒᶠ, 0, M̃ˢⁿ)
    Tˢⁿⁿ⁺¹ = Tᶠ + min(H̃, 0) / (cⁱ * M̃ˢⁿ + Δt * Λˢⁿ)
    𝒬ˢᵒⁱ   = 𝒬 - Λˢⁿ * (Tˢⁿⁿ⁺¹ - Tˡᵃ) - max(H̃ - ℒᶠ * M̃ˢⁿ, 0) / Δt

    return M̃ˢⁿ - Mᵐᵉˡᵗ, Tˢⁿⁿ⁺¹, Mᵐᵉˡᵗ / Δt, Mˢᵘᵇ / Δt, 𝒬ˢᵒⁱ
end
