#####
##### `InterceptingHydrology` — a canopy water store `Mᶜⁿᵖʸ` between the rain and a soil
##### hydrology: intercepted rain fills it, the interface's wet-canopy evaporation drains
##### it, over-capacity drip and the uncaught rain reach the soil as throughfall.
#####

"""
$(TYPEDSIGNATURES)

Canopy water store `Mᶜⁿᵖʸ` (kg m⁻²) wrapping a [`VariablySaturatedHydrology`](@ref)
`soil`. Rain is caught by the Beer–Lambert canopy fraction `1 − e^{−KΩ·λˡᵉᵃᶠ}` up to the
capacity `c·λˡᵉᵃᶠ`; the wet canopy evaporates at the rate `Jʷᵉᵗ` the interface computes
(a [`CanopyInterface`](@ref)), and the uncaught rain plus the
over-capacity drip reach the soil as throughfall.

`leaf_area_index` supplies the canopy λˡᵉᵃᶠ; use the same value or field for the canopy interface.
`cover_fraction` supplies the vegetated fraction of the cell; on tiled land, use the same value or
field for [`TiledLandInterface`](@ref NumericalEarth.EarthSystemModels.InterfaceComputations.TiledLandInterface). A `FieldTimeSeries` λˡᵉᵃᶠ or cover fraction runs on CPU only.
The store is kept per unit vegetated area. When the cover shrinks, the water on the removed
leaves reaches the soil as throughfall; when it grows, the new leaves start dry. Interception
and evaporation use the cover at the start of the step.

* `capacity_per_leaf_area` — `c` (kg m⁻² per unit λˡᵉᵃᶠ).
* `extinction`, `clumping` — Beer–Lambert `K`, `Ω` of the caught fraction.
* `cover_fraction` — vegetated fraction of the cell (a `Number`, `Field`, or `FieldTimeSeries`).
"""
struct InterceptingHydrology{S, L, C, FT} <: AbstractHydrology
    soil                     :: S
    leaf_area_index          :: L
    cover_fraction           :: C
    capacity_per_leaf_area   :: FT
    extinction               :: FT
    clumping                 :: FT
end

function InterceptingHydrology(FT::Type = Oceananigans.defaults.FloatType;
                               soil,
                               leaf_area_index,
                               capacity_per_leaf_area = 0.1,
                               extinction = 0.5,
                               clumping = 1,
                               cover_fraction = 1)
    return InterceptingHydrology(soil,
                                 convert_if_number(FT, leaf_area_index),
                                 convert_if_number(FT, cover_fraction),
                                 convert(FT, capacity_per_leaf_area),
                                 convert(FT, extinction),
                                 convert(FT, clumping))
end

Adapt.adapt_structure(to, h::InterceptingHydrology) =
    InterceptingHydrology(Adapt.adapt(to, h.soil),
                          Adapt.adapt(to, h.leaf_area_index),
                          Adapt.adapt(to, h.cover_fraction),
                          h.capacity_per_leaf_area,
                          h.extinction,
                          h.clumping)

prognostic_variables(h::InterceptingHydrology) =
    merge_unique(prognostic_variables(h.soil), (:canopy_water_storage,))

flux_variables(h::InterceptingHydrology) =
    merge_unique(flux_variables(h.soil), (:liquid_water_precipitation_flux, :canopy_evaporation))

diagnostic_variables(h::InterceptingHydrology) =
    merge_unique(diagnostic_variables(h.soil), (:throughfall, :previous_cover_fraction))

initial_flux(h::InterceptingHydrology, name::Symbol, grid) = initial_flux(h.soil, name, grid)
initial_diagnostic(h::InterceptingHydrology, name::Symbol, grid) = initial_diagnostic(h.soil, name, grid)

#####
##### Interception step, ahead of the soil step that reads its throughfall.
#####

# One step of the canopy water store Mᶜⁿᵖʸ ∈ [0, Mᶜⁿᵖʸ⁺] under rain Pˡ and wet-canopy evaporation Jʷᵉᵗ,
# all per unit vegetated area. The canopy intercepts Pⁱⁿᵗ = fⁱⁿᵗ Pˡ, giving the unclamped store
#
#     M̃ᶜⁿᵖʸ = Mᶜⁿᵖʸ + Δt (Pⁱⁿᵗ − Jʷᵉᵗ),     Mᶜⁿᵖʸⁿ⁺¹ = clamp(M̃ᶜⁿᵖʸ, 0, Mᶜⁿᵖʸ⁺).
#
# Water above capacity drips, Jᵈʳⁱᵖ = max(M̃ᶜⁿᵖʸ − Mᶜⁿᵖʸ⁺, 0)/Δt, and evaporation the store could not
# supply, Jᵈᶠᶜᵗ = max(−M̃ᶜⁿᵖʸ, 0)/Δt, is taken from the throughfall,
#
#     Pᵗʰʳᵘ = (1 − fⁱⁿᵗ) Pˡ + Jᵈʳⁱᵖ − Jᵈᶠᶜᵗ,
#
# so that Pˡ = (Mᶜⁿᵖʸⁿ⁺¹ − Mᶜⁿᵖʸ)/Δt + Jʷᵉᵗ + Pᵗʰʳᵘ exactly.
@inline function canopy_store_update(Mᶜⁿᵖʸ, Pˡ, Jʷᵉᵗ, Mᶜⁿᵖʸ⁺, fⁱⁿᵗ, Δt)
    Pⁱⁿᵗ     = fⁱⁿᵗ * Pˡ
    M̃ᶜⁿᵖʸ    = Mᶜⁿᵖʸ + Δt * (Pⁱⁿᵗ - Jʷᵉᵗ)
    Jᵈʳⁱᵖ    = max(M̃ᶜⁿᵖʸ - Mᶜⁿᵖʸ⁺, 0) / Δt
    Jᵈᶠᶜᵗ    = max(-M̃ᶜⁿᵖʸ, 0) / Δt
    Mᶜⁿᵖʸⁿ⁺¹ = clamp(M̃ᶜⁿᵖʸ, 0, Mᶜⁿᵖʸ⁺)
    Pᵗʰʳᵘ    = Pˡ - Pⁱⁿᵗ + Jᵈʳⁱᵖ - Jᵈᶠᶜᵗ
    return Mᶜⁿᵖʸⁿ⁺¹, Jᵈʳⁱᵖ, Pᵗʰʳᵘ
end

# A change of cover from fⁿ to fⁿ⁺¹. Removed leaves carry their water to the soil at
# Jᶜᵒᵛ = max(fⁿ − fⁿ⁺¹, 0) Mᶜⁿᵖʸ/Δt per unit cell area, and new leaves start dry, so the store becomes
# Mᶜⁿᵖʸⁿ⁺¹ = min(fⁿ, fⁿ⁺¹) Mᶜⁿᵖʸ/fⁿ⁺¹ and fⁿ Mᶜⁿᵖʸ = fⁿ⁺¹ Mᶜⁿᵖʸⁿ⁺¹ + Δt Jᶜᵒᵛ.
@inline function cover_change_update(Mᶜⁿᵖʸ, fⁿ, fⁿ⁺¹, Δt)
    Jᶜᵒᵛ     = max(fⁿ - fⁿ⁺¹, 0) * Mᶜⁿᵖʸ / Δt
    Mᶜⁿᵖʸⁿ⁺¹ = min(fⁿ, fⁿ⁺¹) * Mᶜⁿᵖʸ / ifelse(fⁿ⁺¹ > 0, fⁿ⁺¹, one(fⁿ⁺¹))
    return Mᶜⁿᵖʸⁿ⁺¹, Jᶜᵒᵛ
end

function prepare_time_step!(h::InterceptingHydrology, land)
    # The clock accumulates in Float64; the kernel sees the time at the grid's precision
    time = clock_convert(kernel_time_type(land.clock), land.clock.time)
    update_field_time_series!(h.cover_fraction, Time(time))
    launch!(architecture(Grids.grid(land)), Grids.grid(land), :xy, _cache_cover_fraction!,
            land.diagnostics.previous_cover_fraction, h.cover_fraction, Grids.grid(land), time)
    return nothing
end

@kernel function _cache_cover_fraction!(previous_cover_fraction, cover_fraction, grid, time)
    i, j = @index(Global, NTuple)
    f = stateindex(cover_fraction, i, j, 1, grid, Time(time), (Center, Center, Center))
    @inbounds previous_cover_fraction[i, j, 1] = clamp(f, 0, 1)
end

@kernel function _interception_step!(canopy_water_storage, liquid_water_precipitation_flux, canopy_evaporation,
                                     throughfall, previous_cover_fraction, h, Δt, grid, time)
    i, j = @index(Global, NTuple)
    @inbounds begin
        Mᶜⁿᵖʸⁿ = canopy_water_storage[i, j, 1]
        Pˡ    = liquid_water_precipitation_flux[i, j, 1]
        Jʷᵉᵗ  = canopy_evaporation[i, j, 1]
        fⁿ    = previous_cover_fraction[i, j, 1]
    end
    FT    = typeof(Mᶜⁿᵖʸⁿ)
    λˡᵉᵃᶠ   = convert(FT, stateindex(h.leaf_area_index, i, j, 1, grid, Time(time), (Center, Center, Center)))
    fⁿ⁺¹  = clamp(convert(FT, stateindex(h.cover_fraction, i, j, 1, grid, Time(time), (Center, Center, Center))), 0, 1)
    Mᶜⁿᵖʸ⁺ = h.capacity_per_leaf_area * λˡᵉᵃᶠ
    fⁱⁿᵗ  = 1 - canopy_transmittance(h.extinction, h.clumping, λˡᵉᵃᶠ)

    M̃ᶜⁿᵖʸ, _, Pᵗʰʳᵘ = canopy_store_update(Mᶜⁿᵖʸⁿ, Pˡ, Jʷᵉᵗ, Mᶜⁿᵖʸ⁺, fⁱⁿᵗ, Δt)
    Mᶜⁿᵖʸⁿ⁺¹, Jᶜᵒᵛ = cover_change_update(M̃ᶜⁿᵖʸ, fⁿ, fⁿ⁺¹, Δt)

    # The soil, per unit cell area, receives the rain on the uncovered fraction and the throughfall beneath the canopy.
    @inbounds begin
        canopy_water_storage[i, j, 1] = Mᶜⁿᵖʸⁿ⁺¹
        throughfall[i, j, 1]          = (1 - fⁿ) * Pˡ + fⁿ * Pᵗʰʳᵘ + Jᶜᵒᵛ
    end
end

function time_step!(h::InterceptingHydrology, land, Δt, time)
    arch = architecture(Grids.grid(land))
    launch!(arch, Grids.grid(land), :xy, _interception_step!,
            land.prognostic.canopy_water_storage,
            land.fluxes.liquid_water_precipitation_flux,
            land.fluxes.canopy_evaporation,
            land.diagnostics.throughfall,
            land.diagnostics.previous_cover_fraction,
            h, Δt, Grids.grid(land), time)
    time_step!(h.soil, land, Δt, time, land.diagnostics.throughfall)
    return nothing
end

update_diagnostics!(h::InterceptingHydrology, land) = update_diagnostics!(h.soil, land)

saturation(h::InterceptingHydrology, land) = saturation(h.soil, land)

# The store capacity `Mᶜⁿᵖʸ⁺ = c·λˡᵉᵃᶠ` the interface normalizes the wet fraction by.
canopy_water_capacity(h::InterceptingHydrology, land) =
    KernelFunctionOperation{Center, Center, Nothing}(canopy_water_capacity, Grids.grid(land), h, land.clock)

@inline canopy_water_capacity(i, j, k, grid, h, clock) =
    h.capacity_per_leaf_area * stateindex(h.leaf_area_index, i, j, 1, grid, Time(clock.time), (Center, Center, Center))

Base.summary(h::InterceptingHydrology) =
    string("InterceptingHydrology(soil=", summary(h.soil),
           ", c=", prettysummary(h.capacity_per_leaf_area), ")")
