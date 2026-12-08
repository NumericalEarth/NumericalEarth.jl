using DocStringExtensions: TYPEDEF, TYPEDFIELDS, TYPEDSIGNATURES

#####
##### Melt-rate computation at the ice shelf base
#####

"""
$(TYPEDSIGNATURES)

Compute the heat, salt and freshwater fluxes at the ice shelf-ocean
interface, storing them in `interface.fluxes` (and the interface temperature,
salinity, and friction velocity in the corresponding `interface` fields).

`ocean` may be a `Simulation` or the ocean model itself. For each cavity
column the three-equation system is solved with the ocean state averaged over
the top `boundary_layer_thickness` meters of the wet column, using the
liquidus evaluated at the depth of the ice base (the top face of that cell),
see [`ice_ocean_interface_heat_flux`](@ref InterfaceComputations.ice_ocean_interface_heat_flux).

Call this every time step, for example with
`add_callback!(simulation, sim -> compute_ice_shelf_fluxes!(interface, sim), IterationInterval(1))`,
so that the fluxes applied by [`ice_shelf_tracer_forcing`](@ref) stay in sync
with the ocean state.
"""
compute_ice_shelf_fluxes!(interface::IceShelfOceanInterface, ocean::Simulation) =
    compute_ice_shelf_fluxes!(interface, ocean.model)

function compute_ice_shelf_fluxes!(interface::IceShelfOceanInterface, model)
    grid = model.grid
    FT = eltype(grid)

    Tᵒᶜ = model.tracers.T
    Sᵒᶜ = model.tracers.S
    U²  = KernelFunctionOperation{Center, Center, Center}(U²ᶜᶜᶜ, grid, model.velocities.u, model.velocities.v)

    column = IceShelfColumn(interface.k_draft, interface.ice_concentration, interface.friction_velocity, U²)

    compute_ice_ocean_fluxes!(column, interface.fluxes, interface.temperature, interface.salinity, grid,
                              interface.flux_formulation, ice_shelf_liquidus(interface, model),
                              Tᵒᶜ, Sᵒᶜ, interface.properties, interface.properties.latent_heat,
                              convert(FT, model.clock.last_Δt))

    fill_halo_regions!(interface.fluxes.freshwater)

    return nothing
end

#####
##### Ice shelves in the shared ice–ocean column kernel
#####

"""
$(TYPEDEF)

Ice shelf over the cavity columns of the ocean, for `compute_ice_ocean_fluxes!`.
The ocean receives the melt diagnosed at the ice base.

$(TYPEDFIELDS)
"""
struct IceShelfColumn{K, A, U, V}
    "index of the ocean cell under the ice base, `0` where there is no ice shelf"
    k_draft :: K
    "ice shelf concentration"
    ice_concentration :: A
    "friction velocity at the ice base"
    friction_velocity :: U
    "squared ocean speed"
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

@inline function meltwater_fluxes(::IceShelfColumn, i, j, 𝒬, q, Tᵦ, Sˢⁱ, properties, ℰ, Δt)
    Jʷ = q / properties.reference_density
    Jˢ = - Jʷ * Sˢⁱ
    return 𝒬, Jʷ, Jˢ, Tᵦ * Jʷ
end

@inline function store_interface_state!(column::IceShelfColumn, flux_formulation, T★, S★, i, j, Tᵦ, Sᵦ, u★)
    @inbounds begin
        T★[i, j, 1] = Tᵦ
        S★[i, j, 1] = Sᵦ
        column.friction_velocity[i, j, 1] = u★
    end
    return nothing
end
