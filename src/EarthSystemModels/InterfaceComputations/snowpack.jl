#####
##### `Snowpack` — one snow layer, of mass `Mˢⁿ` and temperature `Tˢⁿ`, between the atmosphere
##### and the land: snowfall fills it, the surface energy flux and the conduction to the land
##### warm or cool it, and its melt reaches the land with the rain.
#####

"""
$(TYPEDSIGNATURES)

Partition of precipitation into rain and snow by a linear ramp in air temperature: all snow
at or below `all_snow_temperature`, all rain at or above `all_rain_temperature` (K), each a
`Number` or a per-cell `Field`. With equal temperatures the threshold itself is all snow. The defaults
are the ramp of CLM5 for landunits other than glaciers [Lawrence et al. (2019)](@cite lawrence2019community).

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

# Rain and snowfall of the total precipitation Jʳⁿ + Jˢⁿ at air temperature Tᵃᵗ, as the atmosphere gives them or split by the ramp.
@inline partition_precipitation(::Nothing, i, j, Jʳⁿ, Jˢⁿ, Tᵃᵗ) = Jʳⁿ, Jˢⁿ

@inline function partition_precipitation(ramp::LinearRainSnowRamp, i, j, Jʳⁿ, Jˢⁿ, Tᵃᵗ)
    all_snow_temperature = stateindex(ramp.all_snow_temperature, i, j, 1)
    all_rain_temperature = stateindex(ramp.all_rain_temperature, i, j, 1)
    ramp_fraction = (all_rain_temperature - Tᵃᵗ) / (all_rain_temperature - all_snow_temperature)
    snowfall_fraction = ifelse(Tᵃᵗ <= all_snow_temperature, one(ramp_fraction), clamp(ramp_fraction, 0, 1))
    Pˢⁿ = snowfall_fraction * (Jʳⁿ + Jˢⁿ)
    return Jʳⁿ + Jˢⁿ - Pˢⁿ, Pˢⁿ
end

Base.summary(ramp::LinearRainSnowRamp) =
    string("LinearRainSnowRamp(all_snow_temperature=", prettysummary(ramp.all_snow_temperature),
           ", all_rain_temperature=", prettysummary(ramp.all_rain_temperature), ")")

Base.show(io::IO, ramp::LinearRainSnowRamp) = print(io, summary(ramp))

"""
$(TYPEDSIGNATURES)

One snow layer of mass `Mˢⁿ` (kg m⁻²) and temperature `Tˢⁿ` (K), the prognostic state of a
[`SnowCoveredLandInterface`](@ref). The snowfall fills the layer, and the rain that reaches it
freezes in it as far as its cold content allows; the rest passes through it to the land.

Snow thinner than `Mᶜʳⁱᵗ` lies unevenly, with depths spread uniformly between zero and a maximum,
so that it covers the fraction `fˢⁿ = min(√(Mˢⁿ / Mᶜʳⁱᵗ), 1)` of the cell. The snow loses the energy
and the ground vapor flux of the snow tile, and conducts heat to the land across half its depth, in
series with the surface conductance of the land beneath it. Heat that would warm it above the freezing
temperature melts it instead, and the melt reaches the land with the rain.

The layer's enthalpy `Mˢⁿ [cⁱ (Tˢⁿ − Tᶠ) − ℒᶠ]` and mass change only by these fluxes. Snowfall
arrives and sublimation leaves at the snow temperature, the rain arrives and the melt leaves at the
freezing temperature, and the land takes in the melt at its own temperature.

* `phase_partition` — a [`LinearRainSnowRamp`](@ref) that splits the precipitation of an atmosphere
  that does not resolve its phase. An atmosphere that does gives its rain and snowfall as they are.
* `albedo` — `αˢⁿ`, a `Number` or a per-cell `Field`.
* `emissivity` — `ϵˢⁿ`.
* `critical_water_storage` — `Mᶜʳⁱᵗ` (kg m⁻²), the snow mass that covers the whole cell.
* `density`, `thermal_conductivity` — snow density `ρˢⁿ` (kg m⁻³) and conductivity `κˢⁿ` (W m⁻¹ K⁻¹).
* `ice_heat_capacity`, `liquid_heat_capacity` — `cⁱ` and `cˡ` (J kg⁻¹ K⁻¹).
* `active_water_storage` — `Mᵃᶜᵗ` (kg m⁻²), the largest snow mass that warms and cools with the surface. Deeper snow keeps
  its mass and insulates, but has no heat capacity. `Inf` counts the whole layer.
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
    emissivity             :: FT
    critical_water_storage :: FT
    density                :: FT
    thermal_conductivity   :: FT
    ice_heat_capacity      :: FT
    liquid_heat_capacity   :: FT
    latent_heat_of_fusion  :: FT
    freezing_temperature   :: FT
    active_water_storage   :: FT
end

function Snowpack(FT::Type = Oceananigans.defaults.FloatType;
                  phase_partition = LinearRainSnowRamp(FT),
                  albedo = 0.8,
                  emissivity = 0.97,
                  critical_water_storage = 10,
                  density = 250,
                  thermal_conductivity = 0.3,
                  ice_heat_capacity = 2100,
                  liquid_heat_capacity = 4186,
                  latent_heat_of_fusion = 334e3,
                  freezing_temperature = 273.15,
                  active_water_storage = Inf)
    return Snowpack(phase_partition,
                    convert_if_number(FT, albedo),
                    convert(FT, emissivity),
                    convert(FT, critical_water_storage),
                    convert(FT, density),
                    convert(FT, thermal_conductivity),
                    convert(FT, ice_heat_capacity),
                    convert(FT, liquid_heat_capacity),
                    convert(FT, latent_heat_of_fusion),
                    convert(FT, freezing_temperature),
                    convert(FT, active_water_storage))
end

Adapt.@adapt_structure Snowpack

Base.summary(snowpack::Snowpack) =
    string("Snowpack(αˢⁿ=", prettysummary(snowpack.albedo),
           ", Mᶜʳⁱᵗ=", prettysummary(snowpack.critical_water_storage),
           ", phase_partition=", summary(snowpack.phase_partition), ")")

Base.show(io::IO, snowpack::Snowpack) = print(io, summary(snowpack))

@inline snow_cover_fraction(snowpack, Mˢⁿ) = min(sqrt(Mˢⁿ / snowpack.critical_water_storage), 1)

# Cell-mean conductance Λˢⁿ from the snow to the land across half the snow depth Mˢⁿ / (fˢⁿ ρˢⁿ), in series over
# the snow cover with the surface conductance Λᵍʳⁿᵈ of the land, or with none when the land's bulk temperature is its surface.
@inline snow_land_conductance(snowpack, Mˢⁿ, ::Nothing) =
    2 * snowpack.thermal_conductivity * snowpack.density / max(Mˢⁿ, snowpack.critical_water_storage)

@inline snow_land_conductance(snowpack, Mˢⁿ, Λᵍʳⁿᵈ) =
    1 / (1 / snow_land_conductance(snowpack, Mˢⁿ, nothing) + 1 / (snow_cover_fraction(snowpack, Mˢⁿ) * Λᵍʳⁿᵈ))

# A divisor that vanishes only where the quotient is not used, kept above zero for the reverse of a model.
@inline floored_divisor(x) = max(x, cbrt(floatmin(typeof(x))))

# One step of the snow layer under snowfall Pˢⁿ and the rain Pʳⁿ that reaches it, the vapor flux Jᵛˢⁿ and energy flux
# 𝒬ˢⁿ of the snow tile with its slope Σgˢⁿ in the snow temperature, and the energy flux 𝒬 of the snow-free tile, all
# per unit cell area and the last four positive upward. The snow sublimates Mˢᵘᵇ = min(Δt Jᵛˢⁿ, Mˢⁿ + Δt Pˢⁿ) with the
# latent heat of sublimation that 𝒬ˢⁿ carries; the land evaporates the rest, which needs ℒᶠ less. The snow loses
# 𝒬ˢⁿ + Σgˢⁿ (Tˢⁿⁿ⁺¹ − Tˢⁿ) to the atmosphere and conducts Λˢⁿ (Tˢⁿⁿ⁺¹ − Tˡᵃ) to the land. At Tˢⁿⁿ⁺¹ = Tᶠ its
# sensible heat relative to ice at Tᶠ would be
#
#     H̃ = cⁱ (M̃ˢⁿ − Δt Pʳⁿ) (Tˢⁿ − Tᶠ) + ℒᶠ (Δt Pʳⁿ + Δt Jᵛˢⁿ − Mˢᵘᵇ) − Δt [𝒬ˢⁿ + Σgˢⁿ (Tᶠ − Tˢⁿ) + Λˢⁿ (Tᶠ − Tˡᵃ)],
#     M̃ˢⁿ = Mˢⁿ + Δt (Pˢⁿ + Pʳⁿ) − Mˢᵘᵇ.
#
# H̃ > 0 melts Mᵐᵉˡᵗ = min(H̃ / ℒᶠ, M̃ˢⁿ) at Tᶠ. H̃ < 0 cools the snow to Tˢⁿⁿ⁺¹ = Tᶠ + H̃ / (cⁱ M̃ˢⁿ + Δt Σgˢⁿ + Δt Λˢⁿ),
# and a layer without mass takes Tᶠ. Of a mass multiplied by cⁱ at most Mᵃᶜᵗ counts.
# The atmosphere takes 𝒬ˢⁿ, so the land supplies Σgˢⁿ (Tˢⁿⁿ⁺¹ − Tˢⁿ), takes the heat Hˡᵃ the layer cannot hold, and brings the melt from Tᶠ to Tˡᵃ:
#
#     𝒬ˢᵒⁱ = 𝒬 − Λˢⁿ (Tˢⁿⁿ⁺¹ − Tˡᵃ) − Σgˢⁿ (Tˢⁿⁿ⁺¹ − Tˢⁿ) − Hˡᵃ / Δt + cˡ (Tˡᵃ − Tᶠ) Mᵐᵉˡᵗ / Δt.
#
# Returns the new mass and temperature, the melt and sublimation rates, and 𝒬ˢᵒⁱ.
@inline function snowpack_update(snowpack, Mˢⁿ, Tˢⁿ, Tˡᵃ, Pˢⁿ, Pʳⁿ, Jᵛˢⁿ, 𝒬ˢⁿ, Σgˢⁿ, 𝒬, Λᵍʳⁿᵈ, Δt)
    Tᶠ = snowpack.freezing_temperature
    ℒᶠ = snowpack.latent_heat_of_fusion
    cⁱ = snowpack.ice_heat_capacity
    cˡ = snowpack.liquid_heat_capacity
    Λˢⁿ = snow_land_conductance(snowpack, Mˢⁿ, Λᵍʳⁿᵈ)

    accumulated = Mˢⁿ + Δt * Pˢⁿ
    Mˢᵘᵇ = min(Δt * Jᵛˢⁿ, accumulated)
    M̃ˢⁿ  = accumulated - Mˢᵘᵇ + Δt * Pʳⁿ
    Mᵃᶜᵗ = snowpack.active_water_storage
    H̃    = cⁱ * min(accumulated - Mˢᵘᵇ, Mᵃᶜᵗ) * (Tˢⁿ - Tᶠ) + ℒᶠ * (Δt * Pʳⁿ + Δt * Jᵛˢⁿ - Mˢᵘᵇ) -
           Δt * (𝒬ˢⁿ + Σgˢⁿ * (Tᶠ - Tˢⁿ) + Λˢⁿ * (Tᶠ - Tˡᵃ))

    Mᵐᵉˡᵗ  = min(max(H̃ / ℒᶠ, 0), M̃ˢⁿ)   # a deficit M̃ˢⁿ < 0, left by a negative rain rate, passes to the land
    # A floor, because the compiler drops an `ifelse` around the divisor before it differentiates, which leaves 0 / 0.
    Cˢⁿ    = floored_divisor(cⁱ * min(M̃ˢⁿ, Mᵃᶜᵗ) + Δt * (Σgˢⁿ + Λˢⁿ))
    Tˢⁿⁿ⁺¹ = ifelse(M̃ˢⁿ > 0, Tᶠ + min(H̃, 0) / Cˢⁿ, Tᶠ)
    Hˡᵃ    = ifelse(M̃ˢⁿ > 0, max(H̃ - ℒᶠ * M̃ˢⁿ, 0), H̃ - ℒᶠ * M̃ˢⁿ)
    𝒬ˢᵒⁱ   = 𝒬 - Λˢⁿ * (Tˢⁿⁿ⁺¹ - Tˡᵃ) - Σgˢⁿ * (Tˢⁿⁿ⁺¹ - Tˢⁿ) - (Hˡᵃ - cˡ * (Tˡᵃ - Tᶠ) * Mᵐᵉˡᵗ) / Δt

    return M̃ˢⁿ - Mᵐᵉˡᵗ, Tˢⁿⁿ⁺¹, Mᵐᵉˡᵗ / Δt, Mˢᵘᵇ / Δt, 𝒬ˢᵒⁱ
end
