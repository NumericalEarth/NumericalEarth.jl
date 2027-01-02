#####
##### Melt-rate computation at the ice shelf base
#####

# ρ₀ and cₚ come from the ocean's equation of state; without one, from a default TEOS-10 one, like the liquidus
ocean_equation_of_state(FT, buoyancy) = TEOS10EquationOfState(FT)
ocean_equation_of_state(FT, buoyancy::BuoyancyForce) = ocean_equation_of_state(FT, buoyancy.formulation)
ocean_equation_of_state(FT, buoyancy::SeawaterBuoyancy) = buoyancy.equation_of_state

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

    equation_of_state = ocean_equation_of_state(eltype(grid), model.buoyancy)
    properties = merge(interface.properties, (reference_density = reference_density(equation_of_state),
                                              heat_capacity = heat_capacity(equation_of_state)))

    launch!(arch, grid, :xy, _compute_ice_shelf_fluxes!,
            interface.fluxes, interface.temperature, interface.salinity,
            interface.friction_velocity, interface.ice_concentration, grid,
            interface.flux_formulation, ice_shelf_liquidus(interface, model),
            Tᵒᶜ, Sᵒᶜ, U², properties)

    ū = KernelFunctionOperation{Center, Center, Center}(ℑxᶜᵃᵃ, grid, uᵒᶜ)
    v̄ = KernelFunctionOperation{Center, Center, Center}(ℑyᵃᶜᵃ, grid, vᵒᶜ)
    τˣ = interface.fluxes.x_stress
    τʸ = interface.fluxes.y_stress

    launch!(arch, grid, :xy, _compute_ice_shelf_stress!, τˣ, τʸ, grid,
            interface.friction_velocity, ū, v̄, interface.properties.boundary_layer_thickness)

    fill_halo_regions!((τˣ, τʸ))

    return nothing
end

# The stress has magnitude u★² and the direction of the boundary-layer-mean velocity
@kernel function _compute_ice_shelf_stress!(τˣ, τʸ, grid, u★, ū, v̄, H_TBL)
    i, j = @index(Global, NTuple)

    kd = ice_draft_cell(i, j, grid)
    k  = max(kd, 1)

    Ū = surface_layer_average(i, j, k, grid, Center(), Center(), ū, H_TBL)
    V̄ = surface_layer_average(i, j, k, grid, Center(), Center(), v̄, H_TBL)
    S = sqrt(Ū^2 + V̄^2)

    τ = ifelse((kd > 0) & (S > 0), @inbounds(u★[i, j, 1])^2 / S, zero(grid))

    @inbounds begin
        τˣ[i, j, 1] = τ * Ū
        τʸ[i, j, 1] = τ * V̄
    end
end

@kernel function _compute_ice_shelf_fluxes!(fluxes, T★, S★, u★_field, ℵ, grid,
                                            flux_formulation, liquidus,
                                            Tᵒᶜ, Sᵒᶜ, U², properties)
    i, j = @index(Global, NTuple)

    FT = eltype(grid)
    kd = ice_draft_cell(i, j, grid)

    𝒬  = zero(FT)
    Jʷ = zero(FT)
    Jˢ = zero(FT)
    Jᵀ = zero(FT)
    Tᵦ = zero(FT)
    Sᵦ = zero(FT)
    u★ = zero(FT)

    if kd > 0
        zᵈ = immersed_top_height(i, j, grid)

        H_TBL = properties.boundary_layer_thickness
        Tᵈ = surface_layer_average(i, j, kd, grid, Center(), Center(), Tᵒᶜ, H_TBL)
        Sᵈ = surface_layer_average(i, j, kd, grid, Center(), Center(), Sᵒᶜ, H_TBL)

        ρᵒᶜ = properties.reference_density
        cᵒᶜ = properties.heat_capacity
        ℰ   = properties.latent_heat
        Sˢⁱ = properties.ice_salinity

        u★ = ice_shelf_friction_velocity(flux_formulation.friction_velocity, i, j, kd, grid, U², H_TBL)

        ocean_state = (; T = Tᵈ, S = Sᵈ)
        ice_state = (; S = Sˢⁱ, h = zero(FT), hc = zero(FT), T = zero(FT))
        𝒬, q, Tᵦ, Sᵦ = ice_ocean_interface_fluxes(nothing, i, j, flux_formulation, ocean_state, ice_state,
                                                 liquidus, zᵈ, properties, ℰ, u★)

        # The interface solve is per unit area of ice, the stored fluxes per unit cell area
        𝒬 *= @inbounds ℵ[i, j, 1]
        q *= @inbounds ℵ[i, j, 1]

        Jʷ = q / ρᵒᶜ
        Jˢ = - Jʷ * Sˢⁱ
        Jᵀ = 𝒬 / (ρᵒᶜ * cᵒᶜ)
    end

    @inbounds begin
        fluxes.interface_heat[i, j, 1] = 𝒬
        fluxes.temperature[i, j, 1] = Jᵀ
        fluxes.salt[i, j, 1] = Jˢ
        fluxes.freshwater[i, j, 1] = Jʷ
        fluxes.freshwater_heat_content[i, j, 1] = Tᵦ * Jʷ
        T★[i, j, 1] = Tᵦ
        S★[i, j, 1] = Sᵦ
        u★_field[i, j, 1] = u★
    end
end
