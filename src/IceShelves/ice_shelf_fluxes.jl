using DocStringExtensions: TYPEDSIGNATURES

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
    arch = architecture(grid)

    Tᵒᶜ = model.tracers.T
    Sᵒᶜ = model.tracers.S
    uᵒᶜ = model.velocities.u
    vᵒᶜ = model.velocities.v
    U²  = KernelFunctionOperation{Center, Center, Center}(U²ᶜᶜᶜ, grid, uᵒᶜ, vᵒᶜ)

    launch!(arch, grid, :xy, _compute_ice_shelf_fluxes!,
            interface.fluxes, interface.temperature, interface.salinity,
            interface.friction_velocity, interface.k_draft, interface.ice_concentration, grid,
            interface.flux_formulation, interface.melt_physics, ice_shelf_liquidus(interface, model),
            Tᵒᶜ, Sᵒᶜ, U², interface.properties, model.coriolis)

    return nothing
end

@kernel function _compute_ice_shelf_fluxes!(fluxes, T★, S★, u★_field, k_draft, ℵ, grid,
                                            flux_formulation, melt_physics, liquidus,
                                            Tᵒᶜ, Sᵒᶜ, U², properties, coriolis)
    i, j = @index(Global, NTuple)

    FT = eltype(grid)
    kd = @inbounds k_draft[i, j, 1]

    𝒬  = zero(FT)
    Jʷ = zero(FT)
    Jˢ = zero(FT)
    Tᵦ = zero(FT)
    Sᵦ = zero(FT)
    u★ = zero(FT)

    if kd > 0
        zᵈ = ice_base_height(i, j, kd, grid)

        H_TBL = properties.boundary_layer_thickness
        Tᵈ = surface_layer_average(i, j, kd, grid, Center(), Center(), Tᵒᶜ, H_TBL)
        Sᵈ = surface_layer_average(i, j, kd, grid, Center(), Center(), Sᵒᶜ, H_TBL)

        ρᵒᶜ = properties.reference_density
        ℰ   = properties.latent_heat
        Sˢⁱ = properties.ice_salinity

        u★ = ice_shelf_friction_velocity(flux_formulation.friction_velocity, i, j, kd, grid, U², H_TBL)

        f = interface_coriolis_parameter(melt_physics.transfer_coefficients, i, j, kd, grid, coriolis)
        ocean_state = (; T = Tᵈ, S = Sᵈ, f)
        ice_state = (; S = Sˢⁱ, h = zero(FT), hc = zero(FT), ℵ = @inbounds(ℵ[i, j, 1]), T = zero(FT))
        𝒬, q, Tᵦ, Sᵦ = ice_ocean_interface_fluxes(melt_physics, i, j, flux_formulation, ocean_state, ice_state,
                                                 liquidus, zᵈ, properties, ℰ, u★)

        Jʷ = q / ρᵒᶜ
        Jˢ = - Jʷ * Sˢⁱ
    end

    @inbounds begin
        fluxes.interface_heat[i, j, 1]          = 𝒬
        fluxes.salt[i, j, 1]                    = Jˢ
        fluxes.freshwater[i, j, 1]              = Jʷ
        fluxes.freshwater_heat_content[i, j, 1] = Tᵦ * Jʷ
        T★[i, j, 1] = Tᵦ
        S★[i, j, 1] = Sᵦ
        u★_field[i, j, 1] = u★
    end
end

@inline interface_coriolis_parameter(transfer_coefficients, i, j, k, grid, coriolis) = zero(grid)
@inline interface_coriolis_parameter(::RotatingBoundaryLayerTransfer, i, j, k, grid, coriolis) =
    convert(eltype(grid), fᶜᶜᵃ(i, j, k, grid, coriolis))
@inline interface_coriolis_parameter(::RotatingBoundaryLayerTransfer, i, j, k, grid, ::Nothing) = zero(grid)
