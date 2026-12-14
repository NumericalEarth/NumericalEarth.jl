using Oceananigans.Grids: inactive_node, znode, rnode
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid, immersed_cell
using Oceananigans.Operators: Δzᶜᶜᶜ, Δrᶜᶜᶜ
using ClimaSeaIce.SeaIceThermodynamics: melting_temperature
using ClimaSeaIce.SeaIceDynamics: SemiImplicitStress, implicit_τx_coefficient, implicit_τy_coefficient

using ..EarthSystemModels: ocean_temperature, ocean_salinity, ocean_surface_velocities

"""
    compute_sea_ice_ocean_fluxes!(coupled_model)

Compute heat, salt, and momentum fluxes at the sea ice-ocean interface.

This function computes:
- Frazil heat flux: heat released when ocean temperature drops below freezing (all formulations)
- Interface heat flux: heat flux from ocean to ice, computed using the specified formulation
- Salt flux: salt exchange due to ice growth/melt
- Momentum stresses: ice-ocean momentum transfer

The interface heat flux formulation is determined by `coupled_model.interfaces.sea_ice_ocean_interface.flux_formulation`.
"""
function compute_sea_ice_ocean_fluxes!(coupled_model)
    interface = coupled_model.interfaces.sea_ice_ocean_interface
    isnothing(interface) && return nothing

    ocean = coupled_model.ocean
    sea_ice = coupled_model.sea_ice
    ocean_properties = coupled_model.interfaces.ocean_properties

    compute_sea_ice_ocean_fluxes!(interface, ocean, sea_ice, ocean_properties)

    return nothing
end

function compute_sea_ice_ocean_fluxes!(interface, ocean, sea_ice, ocean_properties)
    Δt = sea_ice.Δt
    Tᵒᶜ = ocean_temperature(ocean)
    Sᵒᶜ = ocean_salinity(ocean)
    Sˢⁱ = sea_ice.model.tracers.S
    ℵˢⁱ = sea_ice.model.ice_concentration
    hˢⁱ = sea_ice.model.ice_thickness
    hc = sea_ice.model.ice_consolidation_thickness

    phase_transitions = sea_ice.model.phase_transitions
    liquidus = phase_transitions.liquidus
    L = phase_transitions.reference_latent_heat

    grid = sea_ice.model.grid
    clock = sea_ice.model.clock
    arch = architecture(grid)

    uˢⁱ, vˢⁱ = sea_ice.model.velocities
    dynamics = sea_ice.model.dynamics

    # Get interface data
    fluxes = interface.fluxes
    flux_formulation = interface.flux_formulation
    Tⁱⁿ = interface.temperature
    Sⁱⁿ = interface.salinity

    # Mass the ice/snow exchanged with the ocean during the previous sea-ice step
    mass_fluxes = sea_ice.model.mass_fluxes.thermodynamics

    τₛ = sea_ice_bottom_stress(dynamics)

    if !isnothing(dynamics)
        kernel_parameters = interface_kernel_parameters(grid)
        launch!(arch, grid, kernel_parameters, _compute_sea_ice_ocean_stress!,
                fluxes, grid, clock, hˢⁱ, ℵˢⁱ, uˢⁱ, vˢⁱ, τₛ)
    end

    freeze_supercooled_water!(fluxes, grid, liquidus, Tᵒᶜ, Sᵒᶜ, ocean_properties, Δt)

    uᵒᶜ, vᵒᶜ = drag_reference_velocities(τₛ, ocean)
    U² = KernelFunctionOperation{Center, Center, Center}(ΔU²ᶜᶜᶜ, grid, uᵒᶜ, vᵒᶜ, uˢⁱ, vˢⁱ)

    column = SeaIceColumn(hˢⁱ, hc, ℵˢⁱ, Sˢⁱ, mass_fluxes.ice, mass_fluxes.snow, U²)
    compute_ice_ocean_fluxes!(column, fluxes, Tⁱⁿ, Sⁱⁿ, grid, flux_formulation, liquidus,
                              Tᵒᶜ, Sᵒᶜ, ocean_properties, L)

    return nothing
end

@kernel function _compute_sea_ice_ocean_stress!(fluxes,
                                                grid,
                                                clock,
                                                ice_thickness,
                                                ice_concentration,
                                                sea_ice_u_velocity,
                                                sea_ice_v_velocity,
                                                sea_ice_ocean_stress)
    i, j = @index(Global, NTuple)

    τˣ = fluxes.x_momentum
    τʸ = fluxes.y_momentum
    λˣ = fluxes.x_momentum_coefficient
    λʸ = fluxes.y_momentum_coefficient
    Nz = size(grid, 3)

    uˢⁱ = sea_ice_u_velocity
    vˢⁱ = sea_ice_v_velocity
    hˢⁱ = ice_thickness
    ℵˢⁱ = ice_concentration
    sea_ice_fields = (; u = uˢⁱ, v = vˢⁱ, h = hˢⁱ, ℵ = ℵˢⁱ)
    τₛ = sea_ice_ocean_stress

    # The drag ρₑ Cᴰ |Δu| (uᵒ - uⁱ) split into the implicit coefficient λ = ρₑ Cᴰ |Δu| and the explicit remainder Fₑ = -λ uⁱ.
    @inbounds begin
        λˣ[i, j, 1] = implicit_τx_coefficient(i, j, Nz, grid, τₛ, clock, sea_ice_fields)
        λʸ[i, j, 1] = implicit_τy_coefficient(i, j, Nz, grid, τₛ, clock, sea_ice_fields)
        τˣ[i, j, 1] = - λˣ[i, j, 1] * uˢⁱ[i, j, Nz]
        τʸ[i, j, 1] = - λʸ[i, j, 1] * vˢⁱ[i, j, Nz]
    end
end

#####
##### Sea ice in the shared ice–ocean column kernel
#####

"""
$(TYPEDEF)

Sea ice over the top cell of each ocean column, for `compute_ice_ocean_fluxes!`.
The ocean receives the mass the sea-ice model exchanged with it during its previous step.

$(TYPEDFIELDS)
"""
struct SeaIceColumn{H, C, A, S, I, N, V}
    "sea ice thickness"
    ice_thickness :: H
    "thickness above which sea ice conducts heat"
    ice_consolidation_thickness :: C
    "sea ice concentration"
    ice_concentration :: A
    "sea ice salinity"
    ice_salinity :: S
    "ice mass flux from the sea ice to the ocean"
    ice_ocean_mass_flux :: I
    "snow mass flux from the sea ice to the ocean"
    snow_ocean_mass_flux :: N
    "squared speed of the ocean relative to the sea ice"
    U² :: V
end

Adapt.adapt_structure(to, column::SeaIceColumn) =
    SeaIceColumn(Adapt.adapt(to, column.ice_thickness),
                 Adapt.adapt(to, column.ice_consolidation_thickness),
                 Adapt.adapt(to, column.ice_concentration),
                 Adapt.adapt(to, column.ice_salinity),
                 Adapt.adapt(to, column.ice_ocean_mass_flux),
                 Adapt.adapt(to, column.snow_ocean_mass_flux),
                 Adapt.adapt(to, column.U²))

sea_ice_bottom_stress(::Nothing) = nothing
sea_ice_bottom_stress(dynamics) = dynamics.external_momentum_stresses.bottom

# The ocean velocities the sea-ice drag sees
drag_reference_velocities(τ, ocean) = ocean_surface_velocities(ocean)
drag_reference_velocities(τ::SemiImplicitStress, ocean) = τ.uₑ, τ.vₑ

@inline Δϕ²(i, j, k, grid, a, b) = @inbounds (a[i, j, k] - b[i, j, k])^2
@inline ΔU²ᶜᶜᶜ(i, j, k, grid, uᵒᶜ, vᵒᶜ, uˢⁱ, vˢⁱ) = ℑxᶜᵃᵃ(i, j, k, grid, Δϕ², uᵒᶜ, uˢⁱ) + ℑyᵃᶜᵃ(i, j, k, grid, Δϕ², vᵒᶜ, vˢⁱ)

@inline relative_speed²(column::SeaIceColumn, i, j, k, grid, properties) = @inbounds column.U²[i, j, k]

@inline interface_cell(::SeaIceColumn, i, j, grid) = size(grid, 3)

# Water colder than its melting temperature freezes into frazil ice, warming the ocean back to the melting temperature.
function freeze_supercooled_water!(fluxes, grid, liquidus, Tᵒᶜ, Sᵒᶜ, properties, Δt)
    launch!(architecture(grid), grid, :xy, _freeze_supercooled_water!, fluxes, grid, liquidus, Tᵒᶜ, Sᵒᶜ, properties, Δt)
    return nothing
end

@kernel function _freeze_supercooled_water!(fluxes, grid, liquidus, Tᵒᶜ, Sᵒᶜ, properties, Δt)
    i, j = @index(Global, NTuple)

    Nz  = size(grid, 3)
    ρᵒᶜ = properties.reference_density
    cᵒᶜ = properties.heat_capacity

    𝒬ᶠʳᶻ = zero(grid)

    # No frazil under an ice shelf, where the surface liquidus is wrong
    covered = inactive_node(i, j, Nz, grid, Center(), Center(), Center()) |
              (ice_base_height(i, j, Nz, grid) < rnode(i, j, Nz+1, grid, Center(), Center(), Face()))

    for k = Nz:-1:1
        @inbounds begin
            Δz = Δzᶜᶜᶜ(i, j, k, grid)
            Tᵏ = Tᵒᶜ[i, j, k]
            Sᵏ = Sᵒᶜ[i, j, k]
        end

        z  = znode(i, j, k, grid, Center(), Center(), Center())
        Tₘ = melting_temperature(liquidus, Sᵏ, z)
        freezing = !covered & (Tᵏ < Tₘ)

        δE = freezing * ρᵒᶜ * cᵒᶜ * (Tₘ - Tᵏ)

        @inbounds Tᵒᶜ[i, j, k] = ifelse(freezing, Tₘ, Tᵏ)

        # 𝒬ᶠʳᶻ < 0: frazil formation moves heat from the ice into the ocean
        𝒬ᶠʳᶻ -= δE * Δz / Δt
    end

    @inbounds fluxes.frazil_heat[i, j, 1] = 𝒬ᶠʳᶻ
end

@inline function interface_inputs(column::SeaIceColumn, i, j, k, grid, flux_formulation, fluxes, Tᵒᶜ, Sᵒᶜ, properties)
    @inbounds begin
        Tᴺ  = Tᵒᶜ[i, j, k]
        Sᴺ  = Sᵒᶜ[i, j, k]
        Sˢⁱ = column.ice_salinity[i, j, 1]
        hˢⁱ = column.ice_thickness[i, j, 1]
        ℵˢⁱ = column.ice_concentration[i, j, 1]
        hc  = column.ice_consolidation_thickness[i, j, 1]
    end

    Tˢⁱ = extract_internal_temperature(flux_formulation, i, j)

    ocean_state = (; T = Tᴺ, S = Sᴺ)
    ice_state = (; S = Sˢⁱ, h = hˢⁱ, hc = hc, ℵ = ℵˢⁱ, T = Tˢⁱ)

    u★ = ice_ocean_friction_velocity(flux_formulation.friction_velocity, column, i, j, k, grid, fluxes, properties)

    zᵈ = znode(i, j, k + 1, grid, Center(), Center(), Face())

    return zᵈ, ocean_state, ice_state, u★
end

# The ocean gains the ice and snow mass the sea-ice model lost (top, bottom and flooding). The ice share carries salt; snow
# does not. Only the bottom melt `q`, driven by the ocean, enters at the interface temperature; the rest enters at 0 °C.
@inline function meltwater_fluxes(column::SeaIceColumn, i, j, q, Tᵦ, Sˢⁱ, properties)
    ρᵒᶜ = properties.reference_density
    @inbounds begin
        Eᵢ = column.ice_ocean_mass_flux[i, j, 1]
        Eₛ = column.snow_ocean_mass_flux[i, j, 1]
    end
    Jʷ = - (Eᵢ + Eₛ) / ρᵒᶜ
    Jˢ = Eᵢ * Sˢⁱ / ρᵒᶜ
    Jᴴ = Tᵦ * q / ρᵒᶜ
    return Jʷ, Jˢ, Jᴴ
end

@inline store_interface_state!(::SeaIceColumn, flux_formulation, T★, S★, i, j, Tᵦ, Sᵦ, u★) =
    store_interface_state!(flux_formulation, T★, S★, i, j, Tᵦ, Sᵦ)

"""
$(TYPEDSIGNATURES)

Return the height of the top of wet cell `k` in column `(i, j)`, which lies below the top face
of `k` when an immersed top cuts the cell partially.
"""
@inline function ice_base_height(i, j, k, grid)
    rᵏ  = rnode(i, j, k,   grid, Center(), Center(), Face())
    rᵏ⁺ = rnode(i, j, k+1, grid, Center(), Center(), Face())
    Δr  = Δrᶜᶜᶜ(i, j, k, grid)
    # A partial cell over a wet cell is cut from above; over an immersed cell it is cut from below
    top_cut = (Δr < full_Δrᶜᶜᶜ(i, j, k, grid)) & !immersed_cell(i, j, k-1, grid)
    return ifelse(top_cut, rᵏ + Δr, rᵏ⁺)
end

@inline full_Δrᶜᶜᶜ(i, j, k, grid) = Δrᶜᶜᶜ(i, j, k, grid)
@inline full_Δrᶜᶜᶜ(i, j, k, ibg::ImmersedBoundaryGrid) = Δrᶜᶜᶜ(i, j, k, ibg.underlying_grid)
