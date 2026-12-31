using DocStringExtensions: TYPEDSIGNATURES

#####
##### Melt-rate computation at the ice shelf base
#####

"""
$(TYPEDSIGNATURES)

Compute the heat, salt and freshwater fluxes and the stress at the ice shelf-ocean
interface, storing them in `interface.fluxes` (and the interface temperature,
salinity, and friction velocity in the corresponding `interface` fields).
The stress has magnitude ``u_*^2`` and the direction of the ocean velocity averaged
over the boundary layer, so the drag on the ocean is the one that sets the melt.

`ocean` may be a `Simulation` or the ocean model itself. For each cavity
column the three-equation system is solved with the ocean state averaged over
the top `boundary_layer_thickness` meters of the wet column, using the
liquidus evaluated at the depth of the ice base (the top face of that cell),
see [`ice_ocean_interface_heat_flux`](@ref InterfaceComputations.ice_ocean_interface_heat_flux).

Call this every time step, for example with
`add_callback!(simulation, sim -> compute_ice_shelf_fluxes!(interface, sim), IterationInterval(1))`,
so that the fluxes applied by [`ice_shelf_forcing`](@ref) stay in sync
with the ocean state.
"""
compute_ice_shelf_fluxes!(interface::IceShelfOceanInterface, ocean::Simulation) =
    compute_ice_shelf_fluxes!(interface, ocean.model)

function compute_ice_shelf_fluxes!(interface::IceShelfOceanInterface, model)
    grid = model.grid

    Tᵒᶜ = model.tracers.T
    Sᵒᶜ = model.tracers.S
    U²  = KernelFunctionOperation{Center, Center, Center}(U²ᶜᶜᶜ, grid, model.velocities.u, model.velocities.v)

    column = IceShelfColumn(interface.k_draft, interface.ice_concentration, interface.friction_velocity, U²)

    compute_ice_ocean_fluxes!(column, interface.fluxes, interface.temperature, interface.salinity, grid,
                              interface.flux_formulation, ice_shelf_liquidus(interface, model),
                              Tᵒᶜ, Sᵒᶜ, interface.properties, interface.properties.latent_heat)

    fill_halo_regions!(interface.fluxes.freshwater)

    ū = KernelFunctionOperation{Center, Center, Center}(ℑxᶜᵃᵃ, grid, model.velocities.u)
    v̄ = KernelFunctionOperation{Center, Center, Center}(ℑyᵃᶜᵃ, grid, model.velocities.v)

    τˣ = interface.fluxes.x_stress
    τʸ = interface.fluxes.y_stress
    launch!(architecture(grid), grid, :xy, _compute_ice_shelf_stress!, τˣ, τʸ, grid, interface.k_draft,
            interface.friction_velocity, ū, v̄, interface.properties.boundary_layer_thickness)

    fill_halo_regions!((τˣ, τʸ))

    return nothing
end

# The stress has magnitude u★² and the direction of the boundary-layer-mean velocity, so |τ| = u★² exactly
@kernel function _compute_ice_shelf_stress!(τˣ, τʸ, grid, k_draft, u★, ū, v̄, H)
    i, j = @index(Global, NTuple)

    kd = @inbounds k_draft[i, j, 1]
    k  = max(kd, 1)

    Ū = surface_layer_average(i, j, k, grid, Center(), Center(), ū, H)
    V̄ = surface_layer_average(i, j, k, grid, Center(), Center(), v̄, H)
    S = sqrt(Ū^2 + V̄^2)

    τ = ifelse((kd > 0) & (S > 0), @inbounds(u★[i, j, 1])^2 / S, zero(grid))

    @inbounds begin
        τˣ[i, j, 1] = τ * Ū
        τʸ[i, j, 1] = τ * V̄
    end
end

#####
##### Ice shelves in the shared ice–ocean column kernel
#####

# Ice shelf over the cavity columns; `k_draft` is 0 where there is no ice shelf
struct IceShelfColumn{K, A, U, V}
    k_draft :: K
    ice_concentration :: A
    friction_velocity :: U
    U² :: V
end

Adapt.adapt_structure(to, column::IceShelfColumn) =
    IceShelfColumn(Adapt.adapt(to, column.k_draft),
                   Adapt.adapt(to, column.ice_concentration),
                   Adapt.adapt(to, column.friction_velocity),
                   Adapt.adapt(to, column.U²))

@inline interface_cell(column::IceShelfColumn, i, j, grid) = @inbounds column.k_draft[i, j, 1]

@inline function interface_inputs(column::IceShelfColumn, i, j, k, grid, flux_formulation, fluxes, Tᵒᶜ, Sᵒᶜ, properties)
    FT = eltype(grid)
    H  = properties.boundary_layer_thickness

    Tᵈ = surface_layer_average(i, j, k, grid, Center(), Center(), Tᵒᶜ, H)
    Sᵈ = surface_layer_average(i, j, k, grid, Center(), Center(), Sᵒᶜ, H)

    ocean_state = (; T = Tᵈ, S = Sᵈ)
    ice_state = (; S = properties.ice_salinity, h = zero(FT), hc = zero(FT), ℵ = @inbounds(column.ice_concentration[i, j, 1]), T = zero(FT))

    u★ = ice_ocean_friction_velocity(flux_formulation.friction_velocity, column, i, j, k, grid, fluxes, properties)

    zᵈ = ice_base_height(i, j, k, grid)

    return zᵈ, ocean_state, ice_state, u★
end

@inline relative_speed²(column::IceShelfColumn, i, j, k, grid, properties) =
    surface_layer_average(i, j, k, grid, Center(), Center(), column.U², properties.boundary_layer_thickness)

@inline function meltwater_fluxes(::IceShelfColumn, i, j, q, Tᵦ, Sˢⁱ, properties)
    Jʷ = q / properties.reference_density
    Jˢ = - Jʷ * Sˢⁱ
    return Jʷ, Jˢ, Tᵦ * Jʷ
end

@inline function store_interface_state!(column::IceShelfColumn, flux_formulation, T★, S★, i, j, Tᵦ, Sᵦ, u★)
    @inbounds begin
        T★[i, j, 1] = Tᵦ
        S★[i, j, 1] = Sᵦ
        column.friction_velocity[i, j, 1] = u★
    end
    return nothing
end
