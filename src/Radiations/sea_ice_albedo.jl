"""
    SeaIceAlbedo{FT}

Broadband sea ice albedo of the CCSM3 scheme of [Briegleb et al. (2004)](@cite briegleb2004scientific), a function of the
ice thickness `hi`, the snow thickness `hs` and the surface temperature, in the steps of CICE's `compute_albedos`:

1. Cold base albedos: bare ice 0.54 and snow 0.83.
2. Thin ice tends to the ocean albedo 0.06 as `atan(4 hi) / atan(4 × 0.5 m)` below `minimum_ice_thickness = 0.5 m`.
3. Within 1 °C of melting, the albedo of bare ice is reduced by up to 0.075, and no further than the ocean albedo; that of
   snow by up to 0.12. The reduction stands for melt ponds.
4. The snow covers the fraction `hs / (hs + 0.02 m)` of the ice, with `minimum_snow_depth = 0.02 m`.
"""
struct SeaIceAlbedo{FT}
    # Cold base albedos (broadband, approx 0.52 * vis + 0.48 * nir)
    ice_albedo :: FT    # 0.52*0.73 + 0.48*0.33 = 0.538 ≈ 0.54
    snow_albedo :: FT   # 0.52*0.96 + 0.48*0.68 = 0.825 ≈ 0.83
    # Melt reduction
    ice_melt_reduction :: FT    # 0.075
    snow_melt_reduction :: FT   # 0.12
    melting_temperature :: FT   # 0 C
    temperature_range :: FT     # 1 C
    # Thickness scales
    ocean_albedo :: FT          # 0.06
    minimum_ice_thickness :: FT # 0.5 m, above which the bare-ice albedo is constant
    minimum_snow_depth :: FT    # 0.02 m, the snow thickness that covers half the ice
end

"""
$(SIGNATURES)

Construct a CCSM3 sea ice albedo parameterization of the ice's thickness, snow thickness and surface temperature,
which it reads from the coupling's inputs.

Broadband albedos are approximate averages of the visible and near-IR bands
weighted by solar spectrum (52% visible, 48% near-IR):
- ice_albedo ≈ 0.52 x 0.73 + 0.48 x 0.33 ≈ 0.54
- snow_albedo ≈ 0.52 x 0.96 + 0.48 x 0.68 ≈ 0.83
- snow_melt_reduction ≈ 0.52 x 0.10 + 0.48 x 0.15 ≈ 0.12
"""
function SeaIceAlbedo(FT = Float64;
                      ice_albedo = 0.54,
                      snow_albedo = 0.83,
                      ice_melt_reduction = 0.075,
                      snow_melt_reduction = 0.12,
                      melting_temperature = 0.0,
                      temperature_range = 1.0,
                      ocean_albedo = 0.06,
                      minimum_ice_thickness = 0.5,
                      minimum_snow_depth = 0.02)

    return SeaIceAlbedo(convert(FT, ice_albedo),
                        convert(FT, snow_albedo),
                        convert(FT, ice_melt_reduction),
                        convert(FT, snow_melt_reduction),
                        convert(FT, melting_temperature),
                        convert(FT, temperature_range),
                        convert(FT, ocean_albedo),
                        convert(FT, minimum_ice_thickness),
                        convert(FT, minimum_snow_depth))
end

Base.summary(::SeaIceAlbedo{FT}) where FT = "SeaIceAlbedo{$FT}"
Base.show(io::IO, α::SeaIceAlbedo{FT}) where FT =
    print(io, "SeaIceAlbedo{$FT}(ice=", α.ice_albedo,
              ", snow=", α.snow_albedo, ")")

@inline DataWrangling.stateindex(α::SeaIceAlbedo, i, j, k, args...) = α

# The ice below is the coupling's lower role; its surface temperature `T` is in kelvin.
@inline function InterfaceComputations.surface_albedo(α::SeaIceAlbedo, point, T, inputs)
    hi = inputs.lower.ice_thickness
    hs = inputs.lower.snow_thickness
    Ts = convert_from_kelvin(DegreesCelsius(), T)

    # Temperature-dependent reduction (implicit melt ponds)
    Tm = α.melting_temperature
    ΔT = α.temperature_range
    fT = clamp((Ts - Tm + ΔT) / ΔT, zero(Ts), one(Ts))

    αo = α.ocean_albedo
    fh = min(atan(4 * hi) / atan(4 * α.minimum_ice_thickness), one(hi))
    αi = max(αo + (α.ice_albedo - αo) * fh - α.ice_melt_reduction * fT, αo)
    αs = α.snow_albedo - α.snow_melt_reduction * fT

    fs = hs / (hs + α.minimum_snow_depth)
    return fs * αs + (1 - fs) * αi
end
