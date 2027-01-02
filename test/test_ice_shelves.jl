include("runtests_setup.jl")

using NumericalEarth: IceShelfOceanInterface,
                      TEOS10Liquidus,
                      VelocityBasedFrictionVelocity,
                      compute_ice_shelf_fluxes!,
                      ice_shelf_boundary_conditions,
                      ice_shelf_forcing

using NumericalEarth.IceShelves: ice_shelf_friction_velocity, ice_shelf_liquidus, ocean_equation_of_state, ice_draft_cell, ice_shelf_drag,
                                 melting_temperature_salinity_derivative, U²ᶜᶜᶜ

using NumericalEarth.EarthSystemModels.InterfaceComputations: ice_ocean_interface_heat_flux

using NumericalEarth.EarthSystemModels: ThreeEquationHeatFlux, reference_density, heat_capacity

using ClimaSeaIce.SeaIceThermodynamics: melting_temperature

using Oceananigans
using Oceananigans.BoundaryConditions: fill_halo_regions!
using SeawaterPolynomials.TEOS10: TEOS10EquationOfState

function ice_draft_cells(grid, j)
    cpu_grid = on_architecture(CPU(), grid)
    return [ice_draft_cell(i, j, cpu_grid) for i in 1:size(cpu_grid, 1)]
end

# Ice wedge whose draft rises from -0.95 at x = 0 to the surface at x ≈ 0.59.
cavity_test_top_height(x) = min(0.0, -0.95 + 1.6x)

@testset "TEOS10Liquidus" begin
    # Reference values from GibbsSeaWater's gsw_ct_freezing_poly, with p = -1020 g z / 10⁴ dbar
    liquidus = TEOS10Liquidus()
    @test melting_temperature(liquidus, 34.5, -500.0) ≈ -2.267114932771106 atol = 1e-12
    @test melting_temperature(liquidus, 20.0, -2000.0) ≈ -2.652151046532734 atol = 1e-12
    @test melting_temperature(liquidus, 35.0, 0.0) ≈ -1.908782848445280 atol = 1e-12

    air_free = TEOS10Liquidus(; saturation_fraction = 0)
    @test melting_temperature(air_free, 34.5, -500.0) ≈ -2.265205873885675 atol = 1e-12
    @test melting_temperature(air_free, 0.0, 0.0) ≈ 0.017947064327969 atol = 1e-12

    # The salinity derivative matches a central difference
    for S in (5.0, 34.5), z in (0.0, -1000.0)
        δ = 1e-5
        ∂S = (melting_temperature(liquidus, S + δ, z) - melting_temperature(liquidus, S - δ, z)) / 2δ
        @test melting_temperature_salinity_derivative(liquidus, S, z) ≈ ∂S rtol = 1e-8
    end

    # Relinearizing converges onto the nonlinear liquidus, melting or freezing
    flux = ThreeEquationHeatFlux()
    ocean_properties = (reference_density = 1020.0, heat_capacity = 3991.0)
    ice_state = (; S = 0.0, h = 0.0, hc = 0.0, ℵ = 1.0, T = 0.0)

    for ocean_state in ((; T = 1.0, S = 34.5), (; T = -2.5, S = 34.5)), z in (-100.0, -1000.0)
        𝒬, Tᵦ, Sᵦ = ice_ocean_interface_heat_flux(flux, ocean_state, ice_state, liquidus, z,
                                                  ocean_properties, 334e3, 0.002)
        @test Tᵦ ≈ melting_temperature(liquidus, Sᵦ, z) atol = 1e-12
    end

    once = TEOS10Liquidus(; iterations = 1)
    _, Tᵦ, Sᵦ = ice_ocean_interface_heat_flux(flux, (; T = 1.0, S = 34.5), ice_state, once, -100.0,
                                              ocean_properties, 334e3, 0.002)
    @test abs(Tᵦ - melting_temperature(once, Sᵦ, -100.0)) > 1e-3

    liquidus32 = TEOS10Liquidus(Float32)
    @test melting_temperature(liquidus32, 34.5f0, -500f0) isa Float32
    @test melting_temperature(liquidus32, 34.5f0, -500f0) ≈ -2.267114932771106 atol = 1e-5

    # The default is TEOS-10, consistent with the ocean's equation of state and gravity
    interface = (; liquidus = nothing)
    teos10 = SeawaterBuoyancy(equation_of_state = TEOS10EquationOfState(reference_density = 1030))
    @test ice_shelf_liquidus(interface, (; grid = RectilinearGrid(size = (1, 1, 1), extent = (1, 1, 1)), buoyancy = teos10)) isa TEOS10Liquidus{Float64}
    @test ice_shelf_liquidus(interface.liquidus, Float64, teos10).reference_density == 1030
    @test ice_shelf_liquidus(nothing, Float64, SeawaterBuoyancy(gravitational_acceleration = 9.8)).gravitational_acceleration == 9.8
    @test ice_shelf_liquidus(nothing, Float64, nothing) isa TEOS10Liquidus{Float64}
    @test ice_shelf_liquidus(liquidus32, Float64, teos10) === liquidus32
end

@testset "Three-equation solve with pressure-dependent liquidus" begin
    liquidus = TEOS10Liquidus()
    flux = ThreeEquationHeatFlux()

    ℰ = 334e3
    u★ = 0.002
    ocean_properties = (reference_density = 1028.0, heat_capacity = 3991.0)

    ocean_state = (; T = 1.0, S = 34.5)
    ice_state = (; S = 0.0, h = 0.0, hc = 0.0, ℵ = 1.0, T = 0.0)

    𝒬₁, Tᵦ₁, Sᵦ₁ = ice_ocean_interface_heat_flux(flux, ocean_state, ice_state, liquidus, -100.0,
                                                 ocean_properties, ℰ, u★)

    # Warm water under shallow draft: melting
    @test 𝒬₁ > 0

    # Interface sits on the liquidus, cooler and fresher than the ambient ocean
    @test Tᵦ₁ ≈ melting_temperature(liquidus, Sᵦ₁, -100.0) atol = 1e-10
    @test Tᵦ₁ < ocean_state.T
    @test Sᵦ₁ < ocean_state.S

    # Deeper draft: lower freezing point, larger thermal driving, more melt
    𝒬₂, Tᵦ₂, _ = ice_ocean_interface_heat_flux(flux, ocean_state, ice_state, liquidus, -900.0,
                                               ocean_properties, ℰ, u★)
    @test 𝒬₂ > 𝒬₁
    @test Tᵦ₂ < Tᵦ₁

    # Supercooled ocean: freezing (negative melt rate)
    cold_state = (; T = -3.0, S = 34.5)
    𝒬₃, _, _ = ice_ocean_interface_heat_flux(flux, cold_state, ice_state, liquidus, 0.0,
                                             ocean_properties, ℰ, u★)
    @test 𝒬₃ < 0
end

@testset "VelocityBasedFrictionVelocity" begin
    # Constant friction velocity passes through untouched
    @test ice_shelf_friction_velocity(0.01, 1, 1, 1, nothing, nothing, nothing) == 0.01

    fv = VelocityBasedFrictionVelocity()
    @test fv.drag_coefficient == 0.0015
    @test VelocityBasedFrictionVelocity(Float32).drag_coefficient isa Float32

    grid = RectilinearGrid(size = (4, 4, 4), extent = (1, 1, 1))
    u = XFaceField(grid)
    v = YFaceField(grid)
    set!(u, 0.1)
    set!(v, 0.2)
    fill_halo_regions!(u)
    fill_halo_regions!(v)

    # Uniform velocities: interpolation and boundary-layer averaging are both
    # exact for a uniform field, u★ = √(Cd (u² + v²))
    H_TBL = 1.0
    U² = KernelFunctionOperation{Center, Center, Center}(U²ᶜᶜᶜ, grid, u, v)
    u★ = ice_shelf_friction_velocity(fv, 2, 2, 2, grid, U², H_TBL)
    @test u★ ≈ sqrt(0.0015 * (0.1^2 + 0.2^2))

    # Tidal RMS velocity keeps u★ from vanishing at rest (ISOMIP+, Eq. 27)
    fv_background = VelocityBasedFrictionVelocity(drag_coefficient = 2.5e-3, background_velocity = 0.01)
    u₀ = XFaceField(grid)
    v₀ = YFaceField(grid)
    U²₀ = KernelFunctionOperation{Center, Center, Center}(U²ᶜᶜᶜ, grid, u₀, v₀)
    u★₀ = ice_shelf_friction_velocity(fv_background, 2, 2, 2, grid, U²₀, H_TBL)
    @test u★₀ ≈ sqrt(2.5e-3) * 0.01
    u★₁ = ice_shelf_friction_velocity(fv_background, 2, 2, 2, grid, U², H_TBL)
    @test u★₁ ≈ sqrt(2.5e-3 * (0.1^2 + 0.2^2 + 0.01^2))
end

# Immersed-top grids need an Oceananigans release with CliMA/Oceananigans.jl#6175
if isdefined(Oceananigans, :TopPressure)

for arch in test_architectures
    @testset "IceShelfOceanInterface draft cells [$(typeof(arch))]" begin
        # Four column types along x, z ∈ (-1, 0) with Δz = 1/4:
        # 1. open ocean          → no draft cell (0)
        # 2. iced, draft -0.5    → topmost wet cell k = 2
        # 3. closed, draft -0.99 → no wet cell (0)
        # 4. raised bottom -0.6, no ice → 0
        underlying_grid = RectilinearGrid(arch, size = (4, 3, 4),
                                          x = (0, 4), y = (0, 3), z = (-1, 0),
                                          topology = (Bounded, Periodic, Bounded))

        bottom(x, y)  = x < 3 ? -1.0 : -0.6
        top_height(x, y) = x < 1 ? 0.0 : (x < 2 ? -0.5 : (x < 3 ? -0.99 : 0.0))

        grid = ImmersedBoundaryGrid(underlying_grid, GridFittedVerticalBoundaries(; bottom_height = bottom, top_height))
        interface = IceShelfOceanInterface(grid)

        @test ice_draft_cells(grid, 2) == [0, 2, 0, 0]

        # An immersed top with zero ice concentration is inert; fluxes scale with the concentration
        rock_interface = IceShelfOceanInterface(grid; ice_concentration = (x, y) -> x > 2,
                                                flux_formulation = ThreeEquationHeatFlux(friction_velocity = 0.002))
        half_interface = IceShelfOceanInterface(grid; ice_concentration = 1/2,
                                                flux_formulation = ThreeEquationHeatFlux(friction_velocity = 0.002))

        # Melt fluxes with a constant friction velocity and quiescent warm water
        interface = IceShelfOceanInterface(grid; flux_formulation = ThreeEquationHeatFlux(friction_velocity = 0.002))
        model = HydrostaticFreeSurfaceModel(grid; tracers = (:T, :S))
        set!(model, T = 1.0, S = 34.5)

        compute_ice_shelf_fluxes!(interface, model)
        compute_ice_shelf_fluxes!(rock_interface, model)
        compute_ice_shelf_fluxes!(half_interface, model)
        for name in keys(rock_interface.fluxes)
            @test all(Array(interior(rock_interface.fluxes[name])) .== 0)
        end

        for name in (:interface_heat, :freshwater)
            @test Array(interior(half_interface.fluxes[name]))[2, 2, 1] ≈
                  Array(interior(interface.fluxes[name]))[2, 2, 1] / 2
        end

        interface_heat = Array(interior(interface.fluxes.interface_heat))[:, 2, 1]
        freshwater     = Array(interior(interface.fluxes.freshwater))[:, 2, 1]
        heat_content   = Array(interior(interface.fluxes.freshwater_heat_content))[:, 2, 1]

        # Melting only in the iced column
        @test interface_heat[2] > 0
        @test freshwater[2] > 0

        for i in (1, 3, 4)
            @test interface_heat[i] == 0
            @test freshwater[i] == 0
        end

        # Interface state on the liquidus at the discrete ice base (z = -0.5)
        T★ = Array(interior(interface.temperature))[2, 2, 1]
        S★ = Array(interior(interface.salinity))[2, 2, 1]
        @test T★ ≈ melting_temperature(ice_shelf_liquidus(interface, model), S★, -0.5) atol = 1e-10
        @test Array(interior(interface.friction_velocity))[2, 2, 1] == 0.002

        # Meltwater enters at the interface temperature
        @test heat_content[2] ≈ T★ * freshwater[2]

        # The kinematic heat flux uses the ocean's ρ₀ and cₚ
        equation_of_state = ocean_equation_of_state(Float64, model.buoyancy)
        ρ₀cₚ = reference_density(equation_of_state) * heat_capacity(equation_of_state)
        @test Array(interior(interface.fluxes.temperature))[:, 2, 1] ≈ interface_heat ./ ρ₀cₚ

        # With a TEOS-10 ocean the interface sits on the TEOS-10 liquidus
        buoyancy = SeawaterBuoyancy(equation_of_state = TEOS10EquationOfState())
        teos10_model = HydrostaticFreeSurfaceModel(grid; tracers = (:T, :S), buoyancy)
        set!(teos10_model, T = 1.0, S = 34.5)

        compute_ice_shelf_fluxes!(interface, teos10_model)

        liquidus = ice_shelf_liquidus(interface, teos10_model)
        @test liquidus isa TEOS10Liquidus
        T★ = Array(interior(interface.temperature))[2, 2, 1]
        S★ = Array(interior(interface.salinity))[2, 2, 1]
        @test T★ ≈ melting_temperature(liquidus, S★, -0.5) atol = 1e-10
        @test Array(interior(interface.fluxes.freshwater))[2, 2, 1] > 0
    end

    @testset "Drag consistent with the friction velocity [$(typeof(arch))]" begin
        underlying_grid = RectilinearGrid(arch, size = (4, 3, 4),
                                          x = (0, 4), y = (0, 3), z = (-1, 0),
                                          topology = (Bounded, Periodic, Bounded))

        top_height(x, y) = x < 1 ? 0.0 : -0.5
        grid = ImmersedBoundaryGrid(underlying_grid, GridFittedVerticalBoundaries(; bottom_height = -1, top_height))

        interface = IceShelfOceanInterface(grid)
        model = HydrostaticFreeSurfaceModel(grid; tracers = (:T, :S))
        set!(model, T = 1.0, S = 34.5)

        # No flow, no drag
        compute_ice_shelf_fluxes!(interface, model)
        @test all(Array(interior(interface.fluxes.x_stress)) .== 0)
        @test all(Array(interior(interface.fluxes.y_stress)) .== 0)

        set!(model, u = 0.3, v = -0.1)
        compute_ice_shelf_fluxes!(interface, model)

        u★ = Array(interior(interface.friction_velocity))[3, 2, 1]
        τˣ = Array(interior(interface.fluxes.x_stress))[:, 2, 1]
        τʸ = Array(interior(interface.fluxes.y_stress))[:, 2, 1]

        # |τ| = u★² along the boundary-layer-mean velocity, and zero in the open column
        @test u★ > 0
        @test sqrt(τˣ[3]^2 + τʸ[3]^2) ≈ u★^2
        @test τˣ[3] ≈ -3 * τʸ[3]
        @test τˣ[1] == τʸ[1] == 0

        # The drag spread over the boundary layer integrates to the stress
        drag = Field(KernelFunctionOperation{Center, Center, Center}(ice_shelf_drag, grid, interface.fluxes.x_stress,
                                                                     interface.properties.boundary_layer_thickness))
        compute!(drag)
        Gᵘ = Array(interior(drag))[3, 2, :]
        @test sum(Gᵘ) * 0.25 ≈ -τˣ[3]
        @test Gᵘ[3] == Gᵘ[4] == 0
        @test Gᵘ[1] ≈ Gᵘ[2]
    end

    @testset "Partial-cell drafts [$(typeof(arch))]" begin
        # Open; thin draft cutting k = Nz; draft cutting k = 2; shallow partial bottom without ice
        underlying_grid = RectilinearGrid(arch, size = (4, 3, 4),
                                          x = (0, 4), y = (0, 3), z = (-1, 0),
                                          topology = (Bounded, Periodic, Bounded))

        bottom(x, y)  = x < 3 ? -1.0 : -0.15
        top_height(x, y) = x < 1 ? 0.0 : (x < 2 ? -0.1 : (x < 3 ? -0.6 : 0.0))

        grid = ImmersedBoundaryGrid(underlying_grid, PartialCellVerticalBoundaries(; bottom_height = bottom, top_height))
        interface = IceShelfOceanInterface(grid; flux_formulation = ThreeEquationHeatFlux(friction_velocity = 0.002))

        @test ice_draft_cells(grid, 2) == [0, 4, 2, 0]

        model = HydrostaticFreeSurfaceModel(grid; tracers = (:T, :S))
        set!(model, T = 1.0, S = 34.5)
        compute_ice_shelf_fluxes!(interface, model)

        Jʷ = Array(interior(interface.fluxes.freshwater))[:, 2, 1]
        T★ = Array(interior(interface.temperature))[:, 2, 1]
        S★ = Array(interior(interface.salinity))[:, 2, 1]
        liquidus = ice_shelf_liquidus(interface, model)

        @test all(Jʷ[2:3] .> 0)
        @test Jʷ[1] == Jʷ[4] == 0
        @test T★[2] ≈ melting_temperature(liquidus, S★[2], -0.1) atol = 1e-10
        @test T★[3] ≈ melting_temperature(liquidus, S★[3], -0.6) atol = 1e-10
    end

    @testset "Melting cavity simulation [$(typeof(arch))]" begin
        Nx, Nz = 16, 20
        underlying_grid = RectilinearGrid(arch, size = (Nx, Nz),
                                          x = (0, 1), z = (-1, 0),
                                          topology = (Bounded, Flat, Bounded),
                                          halo = (4, 4))

        T₀, S₀ = 1.0, 34.5
        buoyancy = SeawaterBuoyancy()
        top_pressure = TopPressure((; T = (x, z) -> T₀, S = (x, z) -> S₀))
        grid = ImmersedBoundaryGrid(underlying_grid, GridFittedVerticalBoundaries(; bottom_height = -1, top_height = cavity_test_top_height))

        # Constant u★: melt starts from rest and spins up the cavity circulation
        interface = IceShelfOceanInterface(grid; flux_formulation = ThreeEquationHeatFlux(friction_velocity = 0.002))
        boundary_conditions = ice_shelf_boundary_conditions(interface)
        forcing = ice_shelf_forcing(interface)

        closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(), ν = 1e-3, κ = 1e-4)

        model = HydrostaticFreeSurfaceModel(grid;
                                            tracers = (:T, :S),
                                            buoyancy,
                                            top_pressure,
                                            closure,
                                            boundary_conditions,
                                            forcing)

        set!(model, T = T₀, S = S₀)

        simulation = Simulation(model; Δt = 0.05, stop_iteration = 200, verbose = false)
        add_callback!(simulation, sim -> compute_ice_shelf_fluxes!(interface, sim), IterationInterval(1))

        compute_ice_shelf_fluxes!(interface, model)
        run!(simulation)

        u, v, w = model.velocities
        T, S = model.tracers.T, model.tracers.S

        @test all(isfinite, interior(T))
        @test all(isfinite, interior(S))
        @test all(isfinite, interior(u))
        @test all(isfinite, interior(w))
        @test all(isfinite, interior(interface.fluxes.freshwater))

        k_draft    = ice_draft_cells(grid, 1)
        freshwater = Array(interior(interface.fluxes.freshwater))[:, 1, 1]
        Tᵢ = Array(interior(T))[:, 1, :]
        Sᵢ = Array(interior(S))[:, 1, :]

        iced = findall(k_draft .> 0)
        @test length(iced) > 5

        # Meltwater volume flux in m s⁻¹ to m of ice per year
        ρᵒᶜ = reference_density(buoyancy.equation_of_state)
        melt_rate_m_yr = freshwater[iced] .* ρᵒᶜ ./ 918 .* 3.156e7
        @test all(melt_rate_m_yr .> 0.1)
        @test all(melt_rate_m_yr .< 1000)

        # Meltwater cools and freshens the cell beneath the ice
        @test all(Tᵢ[i, k_draft[i]] < T₀ for i in iced)
        @test all(Sᵢ[i, k_draft[i]] < S₀ for i in iced)

        # The buoyant meltwater plume drives a circulation
        @test maximum(abs, interior(u)) > 0
    end
end

else
    @warn "Skipping the ice shelf cavity tests: this Oceananigans has no immersed tops"
end
