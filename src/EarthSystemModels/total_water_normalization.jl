using Oceananigans.AbstractOperations: Integral
using Oceananigans.Fields: Field, ConstantField, compute!, interior, set!
using Oceananigans.Grids: Center, static_column_depthᶜᶜᵃ, surface_kernel_parameters
using Oceananigans.ImmersedBoundaries: MutableGridOfSomeKind
using Oceananigans.Models.HydrostaticFreeSurfaceModels: update_zstar_scaling!
using Oceananigans.RoundingTreatments: rounded_add!, rounding_key

#####
##### Holding the water of the ocean, sea ice, and snow at its initial value
#####

"""
    TotalWaterNormalization(coupled_model)

A callback that holds the total water of the ocean, sea ice, and snow at its initial value. A forced configuration
cannot close its surface water budget, because precipitation and runoff are prescribed while evaporation follows
the model state, so most OMIP-2 models remove the net imbalance at every step [(Tsujino et al., 2020)](@cite tsujino2020evaluation).
The free surface absorbs the excess, spread uniformly over the wet area, and the temperature and salinity of each
column are rescaled by the same factor so that their content is unchanged.

References
==========

- Tsujino, H., et al. (2020). Evaluation of global ocean–sea-ice model simulations
  based on the experimental protocols of the Ocean Model Intercomparison Project phase 2 (OMIP-2).
  *Geoscientific Model Development*, 13, 3643–3708.
"""
struct TotalWaterNormalization{H, O, I, N, A, FT}
    surface_height :: H
    ocean_water :: O
    sea_ice_water :: I
    snow_water :: N
    reference_water :: A
    total_water :: A
    correction :: A
    sea_ice_density_ratio :: FT
    snow_density_ratio :: FT
    wet_area :: FT
end

@inline constant_value(ρ) = ρ
@inline constant_value(ρ::ConstantField) = ρ.constant

TotalWaterNormalization(coupled_model) = TotalWaterNormalization(coupled_model, coupled_model.ocean.model.grid)

TotalWaterNormalization(coupled_model, grid) =
    throw(ArgumentError("TotalWaterNormalization requires an ocean grid with a MutableVerticalDiscretization"))

function TotalWaterNormalization(coupled_model, grid::MutableGridOfSomeKind)
    FT = eltype(grid)
    sea_ice = coupled_model.sea_ice.model
    ρᵒᶜ = coupled_model.interfaces.ocean_properties.reference_density

    unit_area = Field{Center, Center, Nothing}(grid)
    set!(unit_area, 1)
    wet_area = only(Array(interior(compute!(Field(Integral(unit_area))))))

    surface_height = Field{Center, Center, Nothing}(grid)
    ocean_water = Field(Integral(surface_height))
    sea_ice_water = Field(Integral(sea_ice.ice_thickness * sea_ice.ice_concentration))
    snow_water = Field(Integral(sea_ice.snow_thickness * sea_ice.ice_concentration))

    reference_water, total_water, correction = (similar(interior(ocean_water)) for _ in 1:3)

    normalization = TotalWaterNormalization(surface_height, ocean_water, sea_ice_water, snow_water,
                                            reference_water, total_water, correction,
                                            convert(FT, constant_value(sea_ice.sea_ice_density) / ρᵒᶜ),
                                            convert(FT, constant_value(sea_ice.snow_density) / ρᵒᶜ),
                                            convert(FT, wet_area))

    compute_total_water!(normalization, coupled_model)
    reference_water .= total_water

    return normalization
end

# Freshwater-equivalent volume of the ocean, sea ice and snow, up to the constant volume below the free surface
function compute_total_water!(normalization, coupled_model)
    # The free surface displacement lives on a grid with extended halos, whose reductions count them as area
    interior(normalization.surface_height) .= interior(coupled_model.ocean.model.free_surface.displacement)

    normalization.total_water .= interior(compute!(normalization.ocean_water)) .+
        normalization.sea_ice_density_ratio .* interior(compute!(normalization.sea_ice_water)) .+
        normalization.snow_density_ratio .* interior(compute!(normalization.snow_water))

    return normalization.total_water
end

# Rescale `c` by `H / (H - δ)`. The factor differs from one by less than the resolution of single precision in
# deep columns, so under a `rounding` treatment the change `c δ / (H - δ)` is added as an increment instead.
@inline rescale_tracer(residual, ::Nothing, c, H, δ, correctable, i, j, k, key) =
    c * ifelse(correctable, H / (H - δ), one(H))

@inline function rescale_tracer(residual, rounding, c, H, δ, correctable, i, j, k, key)
    Δc = ifelse(correctable, c * δ / (H - δ), zero(c))
    return rounded_add!(residual, rounding, c, Δc, i, j, k, key)
end

@kernel function _correct_sea_level!(η, T, S, grid, δ, kᴺ, rounding, T_residual, S_residual, T_key, S_key)
    i, j = @index(Global, NTuple)
    h = static_column_depthᶜᶜᵃ(i, j, grid)
    @inbounds ηⁿ = η[i, j, kᴺ]
    @inbounds δᵢ = δ[1, 1, 1]
    H = h + ηⁿ
    correctable = (h > 0) & (H - δᵢ > 0)

    for k in 1:size(grid, 3)
        @inbounds T[i, j, k] = rescale_tracer(T_residual, rounding, T[i, j, k], H, δᵢ, correctable, i, j, k, T_key)
        @inbounds S[i, j, k] = rescale_tracer(S_residual, rounding, S[i, j, k], H, δᵢ, correctable, i, j, k, S_key)
    end

    @inbounds η[i, j, kᴺ] = ηⁿ - ifelse(correctable, δᵢ, zero(grid))
end

tracer_residual(::Nothing, name) = nothing
tracer_residual(residuals, name) = residuals[name]

function (normalization::TotalWaterNormalization)(simulation)
    coupled_model = simulation.model
    ocean = coupled_model.ocean.model
    grid = ocean.grid
    Nz = size(grid, 3)

    compute_total_water!(normalization, coupled_model)
    normalization.correction .= (normalization.total_water .- normalization.reference_water) ./ normalization.wet_area

    rounding = ocean.timestepper.rounding
    residuals = ocean.timestepper.residuals
    names = keys(ocean.tracers)

    # Stage 0 of the iteration: the time stepper keys its own sums on stages 1 and up
    T_key = rounding_key(rounding, ocean.clock.iteration, 0, findfirst(==(:T), names))
    S_key = rounding_key(rounding, ocean.clock.iteration, 0, findfirst(==(:S), names))

    launch!(architecture(grid), grid, surface_kernel_parameters(grid), _correct_sea_level!,
            ocean.free_surface.displacement, ocean.tracers.T, ocean.tracers.S, grid, normalization.correction, Nz + 1,
            rounding, tracer_residual(residuals, :T), tracer_residual(residuals, :S), T_key, S_key)

    update_zstar_scaling!(grid, ocean.free_surface.displacement)

    return nothing
end

Oceananigans.prognostic_state(normalization::TotalWaterNormalization) =
    (; reference_water = only(Array(normalization.reference_water)))

function Oceananigans.restore_prognostic_state!(normalization::TotalWaterNormalization, state)
    normalization.reference_water .= state.reference_water
    return normalization
end
