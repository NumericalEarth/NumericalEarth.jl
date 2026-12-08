#####
##### Column interface solve shared by sea ice and ice shelves
#####

"""
$(TYPEDSIGNATURES)

Return the ocean–ice heat flux, melt rate, interface temperature and interface salinity at
column `(i, j)` for an ice base at height `z`. With `melt_physics = nothing` this is
[`ice_ocean_interface_heat_flux`](@ref), whose melt rate is per unit cell area like the heat flux.
"""
@inline function ice_ocean_interface_fluxes(::Nothing, i, j, flux_formulation, ocean_state, ice_state,
                                            liquidus, z, properties, ℰ, u★)
    𝒬, Tᵦ, Sᵦ, q = ice_ocean_interface_heat_flux(flux_formulation, ocean_state, ice_state,
                                                 liquidus, z, properties, ℰ, u★)
    return 𝒬, q, Tᵦ, Sᵦ
end

"""
$(TYPEDSIGNATURES)

Return the interface heat flux, temperature, salinity and melt rate from `flux_formulation` with
the `liquidus` evaluated at the ice-base height `z`.
"""
@inline ice_ocean_interface_heat_flux(flux_formulation, ocean_state, ice_state, liquidus, z, properties, ℰ, u★) =
    compute_interface_heat_flux(flux_formulation, ocean_state, ice_state, at_depth(liquidus, z), properties, ℰ, u★)

@inline at_depth(liquidus, z) = liquidus

# The interface solve reads only the surface intercept and salinity slope, so fold the depth term into the intercept
@inline at_depth(liquidus::LinearLiquidus, z) =
    LinearLiquidus(melting_temperature(liquidus, zero(z), z), liquidus.salinity_slope, zero(liquidus.depth_slope))

#####
##### Column kernel shared by sea ice and ice shelves
#####

"""
$(TYPEDSIGNATURES)

Compute the ice–ocean fluxes of every column of `grid` and store them in `fluxes`, with the interface
temperature and salinity in `T★` and `S★`.

`column` holds what differs between kinds of ice, through five functions:

- `freeze_supercooled_water!(column, fluxes, i, j, grid, liquidus, Tᵒᶜ, Sᵒᶜ, properties, Δt)`
  removes supercooling in the ocean below the ice;
- `interface_cell(column, i, j, grid)` returns the ocean cell under the ice base, or `0` where there is no ice;
- `interface_inputs(column, i, j, k, grid, flux_formulation, fluxes, Tᵒᶜ, Sᵒᶜ, properties)` returns
  the ice-base height, the ocean and ice states, and the friction velocity seen by the interface solve;
- `meltwater_fluxes(column, i, j, 𝒬, q, Tᵦ, Sˢⁱ, properties, ℰ, Δt)` returns the interface heat flux and
  the freshwater, salt and meltwater heat-content fluxes into the ocean;
- `store_interface_state!(column, flux_formulation, T★, S★, i, j, Tᵦ, Sᵦ, u★)` stores the interface state.
"""
function compute_ice_ocean_fluxes!(column, fluxes, T★, S★, grid, flux_formulation, liquidus,
                                   Tᵒᶜ, Sᵒᶜ, properties, ℰ, Δt)
    launch!(architecture(grid), grid, :xy, _compute_ice_ocean_fluxes!,
            column, fluxes, T★, S★, grid, flux_formulation, liquidus, Tᵒᶜ, Sᵒᶜ, properties, ℰ, Δt)
    return nothing
end

@kernel function _compute_ice_ocean_fluxes!(column, fluxes, T★, S★, grid, flux_formulation, liquidus,
                                            Tᵒᶜ, Sᵒᶜ, properties, ℰ, Δt)
    i, j = @index(Global, NTuple)

    FT = eltype(grid)

    freeze_supercooled_water!(column, fluxes, i, j, grid, liquidus, Tᵒᶜ, Sᵒᶜ, properties, Δt)

    k = interface_cell(column, i, j, grid)

    𝒬  = zero(FT)
    Jʷ = zero(FT)
    Jˢ = zero(FT)
    Jᴴ = zero(FT)
    Tᵦ = zero(FT)
    Sᵦ = zero(FT)
    u★ = zero(FT)

    if k > 0
        zᵈ, ocean_state, ice_state, u★ = interface_inputs(column, i, j, k, grid, flux_formulation, fluxes, Tᵒᶜ, Sᵒᶜ, properties)

        𝒬, q, Tᵦ, Sᵦ = ice_ocean_interface_fluxes(nothing, i, j, flux_formulation, ocean_state, ice_state,
                                                 liquidus, zᵈ, properties, ℰ, u★)

        𝒬, Jʷ, Jˢ, Jᴴ = meltwater_fluxes(column, i, j, 𝒬, q, Tᵦ, ice_state.S, properties, ℰ, Δt)
    end

    @inbounds begin
        fluxes.interface_heat[i, j, 1]          = 𝒬
        fluxes.salt[i, j, 1]                    = Jˢ
        fluxes.freshwater[i, j, 1]              = Jʷ
        fluxes.freshwater_heat_content[i, j, 1] = Jᴴ
    end

    store_interface_state!(column, flux_formulation, T★, S★, i, j, Tᵦ, Sᵦ, u★)
end
