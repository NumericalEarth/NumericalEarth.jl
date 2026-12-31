include("runtests_setup.jl")

using NumericalEarth.EarthSystemModels: frazil_heat, IceBathHeatFlux,
                                        ThreeEquationHeatFlux,
                                        MomentumBasedFrictionVelocity

using NumericalEarth.EarthSystemModels.InterfaceComputations: compute_interface_heat_flux,
                                                              get_friction_velocity,
                                                              solve_interface_conditions,
                                                              SeaIceOceanInterface,
                                                              ComponentInterfaces,
                                                              ZeroHeatContentMeltwater,
                                                              InterfaceTemperatureMeltwater,
                                                              compute_sea_ice_ocean_fluxes!

using ClimaSeaIce.SeaIceThermodynamics: LinearLiquidus, melting_temperature, ConductiveFlux
using ClimaSeaIce.SeaIceDynamics: SemiImplicitStress
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Fields: ConstantField, ZeroField
using Oceananigans.Utils: launch!
using KernelAbstractions: @kernel, @index

@kernel function _compute_friction_velocity!(u★, friction_velocity, grid, τₛ, clock, fields, ρᵒᶜ)
    i, j = @index(Global, NTuple)
    @inbounds u★[i, j, 1] = get_friction_velocity(friction_velocity, i, j, 1, grid, τₛ, clock, fields, ρᵒᶜ)
end

@testset "Ocean-sea ice heat flux formulations" begin

    @testset "IceBathHeatFlux construction" begin
        flux = IceBathHeatFlux()
        @test flux.heat_transfer_coefficient == 0.006
        @test flux.friction_velocity isa MomentumBasedFrictionVelocity
        @test flux.friction_velocity.minimum_friction_velocity == 0.005

        flux2 = IceBathHeatFlux(heat_transfer_coefficient = 0.01,
                                friction_velocity = MomentumBasedFrictionVelocity())

        @test flux2.heat_transfer_coefficient == 0.01
        @test flux2.friction_velocity isa MomentumBasedFrictionVelocity

        flux3 = IceBathHeatFlux(Float32)
        @test flux3.heat_transfer_coefficient isa Float32
        @test flux3.friction_velocity.minimum_friction_velocity isa Float32

        deprecated = @test_logs (:warn, r"deprecated") IceBathHeatFlux(friction_velocity = 0.01)
        @test deprecated.friction_velocity == 0.01
    end

    @testset "ThreeEquationHeatFlux construction" begin
        flux = ThreeEquationHeatFlux()
        @test flux.heat_transfer_coefficient == 0.0095  # Default from Hieronymus et al. (2021)
        @test flux.salt_transfer_coefficient ≈ 0.0095 / 35  # R = 35
        @test flux.friction_velocity isa MomentumBasedFrictionVelocity

        flux2 = ThreeEquationHeatFlux(heat_transfer_coefficient = 0.01,
                                      salt_transfer_coefficient = 0.001,
                                      friction_velocity = MomentumBasedFrictionVelocity())
        @test flux2.heat_transfer_coefficient == 0.01
        @test flux2.salt_transfer_coefficient == 0.001
        @test flux2.friction_velocity isa MomentumBasedFrictionVelocity

        flux3 = ThreeEquationHeatFlux(Float32)
        @test flux3.heat_transfer_coefficient isa Float32
        @test flux3.salt_transfer_coefficient isa Float32
    end

    @testset "solve_interface_conditions" begin
        liquidus = LinearLiquidus(Float64)
        αₕ = 0.0095  # Heat transfer coefficient
        αₛ = αₕ / 35  # Salt transfer coefficient (R = 35)
        u★ = 0.002   # Friction velocity
        L  = 334e3   # Latent heat of fusion (J/kg)
        ρᵒᶜ = 1025.0  # Ocean reference density (kg/m³)
        cᵒᶜ = 3991.0  # Ocean heat capacity (J/kg/K)

        # Create a ThreeEquationHeatFlux without internal flux for testing
        flux = ThreeEquationHeatFlux()

        # Default ice state values (not used for NoInternalFluxTEF except for S)
        default_h = 1.0
        default_hc = 0.1
        default_ℵ = 1.0
        default_Tⁱⁿ = 0.0

        @testset "Warm ocean (melting conditions)" begin
            Tᵒᶜ = 2.0    # Ocean temperature well above freezing
            Sᵒᶜ = 35.0   # Ocean salinity
            Sˢⁱ = 5.0    # Ice salinity

            ice_state = (; S = Sˢⁱ, h = default_h, hc = default_hc, ℵ = default_ℵ, T = default_Tⁱⁿ)
            Tb, Sb, q = solve_interface_conditions(flux, Tᵒᶜ, Sᵒᶜ, ice_state, αₕ, αₛ, u★, L, ρᵒᶜ, cᵒᶜ, liquidus)

            # Interface salinity should be between ice and ocean salinity
            @test Sb ≥ Sˢⁱ
            @test Sb ≤ Sᵒᶜ

            # Interface temperature should be at freezing point of interface salinity
            Tₘ = melting_temperature(liquidus, Sb)
            @test Tb ≈ Tₘ

            # Warm ocean should cause melting (q > 0)
            @test q > 0
        end

        @testset "Cool ocean (weak melting)" begin
            # Ocean just above freezing - weak melting conditions
            Sᵒᶜ = 35.0
            Tₘ_ocean = melting_temperature(liquidus, Sᵒᶜ)
            Tᵒᶜ = Tₘ_ocean + 0.5  # Ocean 0.5°C above freezing
            Sˢⁱ = 5.0

            ice_state = (; S = Sˢⁱ, h = default_h, hc = default_hc, ℵ = default_ℵ, T = default_Tⁱⁿ)
            Tb, Sb, q = solve_interface_conditions(flux, Tᵒᶜ, Sᵒᶜ, ice_state, αₕ, αₛ, u★, L, ρᵒᶜ, cᵒᶜ, liquidus)

            # Interface salinity should be between ice and ocean salinity
            @test Sb ≥ Sˢⁱ
            @test Sb ≤ Sᵒᶜ

            # Interface temperature should be at freezing point
            Tₘ = melting_temperature(liquidus, Sb)
            @test Tb ≈ Tₘ

            # Ocean above freezing should still cause melting (q > 0)
            @test q > 0
        end

        @testset "Ocean at freezing point" begin
            Sᵒᶜ = 35.0
            Tᵒᶜ = melting_temperature(liquidus, Sᵒᶜ)
            Sˢⁱ = 5.0

            ice_state = (; S = Sˢⁱ, h = default_h, hc = default_hc, ℵ = default_ℵ, T = default_Tⁱⁿ)
            Tb, Sb, q = solve_interface_conditions(flux, Tᵒᶜ, Sᵒᶜ, ice_state, αₕ, αₛ, u★, L, ρᵒᶜ, cᵒᶜ, liquidus)

            @test Sb ≈ Sᵒᶜ
            @test Tb ≈ Tᵒᶜ
            @test abs(q) < eps(eltype(q))
        end

        @testset "Various salinity conditions" begin
            Tᵒᶜ = 1.0  # Warm ocean

            for Sᵒᶜ in [30.0, 33.0, 35.0, 37.0, 40.0]
                Sˢⁱ = 5.0
                ice_state = (; S = Sˢⁱ, h = default_h, hc = default_hc, ℵ = default_ℵ, T = default_Tⁱⁿ)
                Tb, Sb, q = solve_interface_conditions(flux, Tᵒᶜ, Sᵒᶜ, ice_state, αₕ, αₛ, u★, L, ρᵒᶜ, cᵒᶜ, liquidus)

                # Interface salinity must always be bounded
                @test Sb ≥ Sˢⁱ
                @test Sb ≤ Sᵒᶜ

                # Interface temperature at freezing point
                Tₘ = melting_temperature(liquidus, Sb)
                @test Tb ≈ Tₘ
            end
        end

        @testset "Zero ice salinity" begin
            Tᵒᶜ = 1.0
            Sᵒᶜ = 35.0
            Sˢⁱ = 0.0  # Fresh ice

            ice_state = (; S = Sˢⁱ, h = default_h, hc = default_hc, ℵ = default_ℵ, T = default_Tⁱⁿ)
            Tb, Sb, q = solve_interface_conditions(flux, Tᵒᶜ, Sᵒᶜ, ice_state, αₕ, αₛ, u★, L, ρᵒᶜ, cᵒᶜ, liquidus)

            @test Sb ≥ Sˢⁱ
            @test Sb ≤ Sᵒᶜ
            @test Tb ≈ melting_temperature(liquidus, Sb)
        end

        @testset "High friction velocity" begin
            Tᵒᶜ = 1.0
            Sᵒᶜ = 35.0
            Sˢⁱ = 5.0
            u★_high = 0.1  # High turbulence

            ice_state = (; S = Sˢⁱ, h = default_h, hc = default_hc, ℵ = default_ℵ, T = default_Tⁱⁿ)
            Tb, Sb, q = solve_interface_conditions(flux, Tᵒᶜ, Sᵒᶜ, ice_state, αₕ, αₛ, u★_high, L, ρᵒᶜ, cᵒᶜ, liquidus)

            @test Sb ≥ Sˢⁱ
            @test Sb ≤ Sᵒᶜ
            @test Tb ≈ melting_temperature(liquidus, Sb)
        end

        @testset "Low friction velocity" begin
            Tᵒᶜ = 1.0
            Sᵒᶜ = 35.0
            Sˢⁱ = 5.0
            u★_low = 0.0001  # Very low turbulence

            ice_state = (; S = Sˢⁱ, h = default_h, hc = default_hc, ℵ = default_ℵ, T = default_Tⁱⁿ)
            Tb, Sb, q = solve_interface_conditions(flux, Tᵒᶜ, Sᵒᶜ, ice_state, αₕ, αₛ, u★_low, L, ρᵒᶜ, cᵒᶜ, liquidus)

            @test Sb ≥ Sˢⁱ
            @test Sb ≤ Sᵒᶜ
            @test Tb ≈ melting_temperature(liquidus, Sb)
        end
    end

    @testset "Interface heat flux excludes conduction through the ice" begin
        liquidus = LinearLiquidus(Float64)
        ocean_properties = (reference_density = 1025.0, heat_capacity = 3991.0)
        ρᵒᶜ = ocean_properties.reference_density
        cᵒᶜ = ocean_properties.heat_capacity
        αₕ = 0.0095
        αₛ = αₕ / 35
        u★ = 0.002
        ℰ  = 334e3
        k  = 2.0
        hˢⁱ = 1.0
        ℵ  = 0.8
        Tˢⁱ = -15.0

        ocean_state = (; T = -1.0, S = 34.0)
        ice_state = (; S = 5.0, h = hˢⁱ, hc = 0.1, ℵ, T = Tˢⁱ)

        bare = ThreeEquationHeatFlux()
        conducting = ThreeEquationHeatFlux(ConductiveFlux(conductivity=k), ConstantField(Tˢⁱ), αₕ, αₛ, u★)

        for (flux, kᵢ) in ((bare, 0.0), (conducting, k))
            Q, T★, S★, q★ = compute_interface_heat_flux(flux, ocean_state, ice_state, liquidus, ocean_properties, ℰ, u★)
            T★′, S★′, q = solve_interface_conditions(flux, ocean_state.T, ocean_state.S, ice_state,
                                                     αₕ, αₛ, u★, ℰ, ρᵒᶜ, cᵒᶜ, liquidus)

            Fᵒ = ρᵒᶜ * cᵒᶜ * αₕ * u★ * (ocean_state.T - T★)
            Fᶜ = kᵢ * (Tˢⁱ - T★) / hˢⁱ

            @test T★ ≈ T★′
            @test S★ ≈ S★′
            @test Q ≈ Fᵒ
            @test ℰ * q ≈ Fᵒ + Fᶜ
        end

        Q_bare, T★_bare, = compute_interface_heat_flux(bare, ocean_state, ice_state, liquidus, ocean_properties, ℰ, u★)
        Q_cond, T★_cond, = compute_interface_heat_flux(conducting, ocean_state, ice_state, liquidus, ocean_properties, ℰ, u★)
        # (trailing comma intentionally discards the remaining Sb, q return values)

        # Cold ice draws the interface colder, so the ocean loses more heat, not less
        @test T★_cond < T★_bare
        @test Q_cond > Q_bare > 0
    end
end

@testset "Salt flux sign conventions in coupled model" begin
    # The sea-ice/ocean exchange splits into a freshwater volume flux Jʷ and the salt the ice itself
    # holds, Jˢ = Eᵢ Sˢⁱ / ρᵒᶜ. The Sᴺ-weighted dilution rides on Jʷ and is applied live in the ocean
    # salinity boundary condition, so Jˢ carries the ice salinity alone.
    # Sign conventions: Jˢ > 0 extracts salt from the ocean, Jʷ > 0 adds volume to it.
    # - Warm ocean (T > Tₘ) → melting → Jʷ > 0, and the melting ice releases its salt, so Jˢ < 0

    for arch in test_architectures
        A = typeof(arch)
        @info "Testing salt flux sign conventions on $A"

        grid = LatitudeLongitudeGrid(arch,
                                     size = (4, 4, 1),
                                     latitude = (-10, 10),
                                     longitude = (0, 10),
                                     z = (-100, 0))

        ocean = ocean_simulation(grid, momentum_advection=nothing, closure=nothing, tracer_advection=nothing)
        sea_ice = sea_ice_simulation(grid, ocean)

        atmosphere = synthetic_prescribed_atmosphere(arch)
        radiation = synthetic_prescribed_radiation(arch)

        for sea_ice_ocean_heat_flux in [IceBathHeatFlux(), ThreeEquationHeatFlux()]
            @testset "Salt flux with $(nameof(typeof(sea_ice_ocean_heat_flux)))" begin
                interfaces = ComponentInterfaces(atmosphere, ocean, sea_ice;
                                                 radiation,
                                                 sea_ice_ocean_heat_flux)
                coupled_model = OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation, interfaces)

                # Test melting conditions: warm ocean above freezing
                # Freezing point at S=35 is about -1.9°C
                set!(ocean.model, T=2.0, S=35.0)  # Warm ocean
                set!(sea_ice.model, h=1.0, ℵ=1.0)

                time_step!(coupled_model, 60)

                # Get the computed fluxes
                Jˢ = coupled_model.interfaces.sea_ice_ocean_interface.fluxes.salt
                Jʷ = coupled_model.interfaces.sea_ice_ocean_interface.fluxes.freshwater
                𝒬ⁱⁿ = coupled_model.interfaces.sea_ice_ocean_interface.fluxes.interface_heat

                # Warm ocean should cause melting → Qᵢ > 0 (heat into ice)
                𝒬ⁱⁿ_cpu = Array(interior(𝒬ⁱⁿ, :, :, 1))
                @test all(𝒬ⁱⁿ_cpu .> 0)

                # Melting adds meltwater volume to the ocean
                Jʷ_cpu = Array(interior(Jʷ, :, :, 1))
                @test all(Jʷ_cpu .> 0)

                # ... and releases the salt held in the ice into it
                Jˢ_cpu = Array(interior(Jˢ, :, :, 1))
                @test all(Jˢ_cpu .< 0)
            end
        end
    end
end

@testset "Interface heat flux and meltwater under partial sea ice cover" begin
    # The interface heat flux is per unit area of ice, so it does not depend on the ice concentration,
    # while the bottom meltwater heat content is per unit cell area and scales linearly with it.

    for arch in test_architectures
        A = typeof(arch)
        @info "Testing interface fluxes under partial sea ice cover on $A"

        grid = LatitudeLongitudeGrid(arch,
                                     size = (4, 4, 1),
                                     latitude = (-10, 10),
                                     longitude = (0, 10),
                                     z = (-100, 0))

        ocean = ocean_simulation(grid, momentum_advection=nothing, closure=nothing, tracer_advection=nothing)
        sea_ice = sea_ice_simulation(grid, ocean)

        atmosphere = synthetic_prescribed_atmosphere(arch)
        radiation = synthetic_prescribed_radiation(arch)

        for sea_ice_ocean_heat_flux in (IceBathHeatFlux(), ThreeEquationHeatFlux())
            @testset "$(nameof(typeof(sea_ice_ocean_heat_flux)))" begin
                interfaces = ComponentInterfaces(atmosphere, ocean, sea_ice;
                                                 radiation,
                                                 sea_ice_ocean_heat_flux,
                                                 ice_meltwater_enthalpy = InterfaceTemperatureMeltwater())
                coupled_model = OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation, interfaces)
                fluxes = coupled_model.interfaces.sea_ice_ocean_interface.fluxes

                𝒬ⁱⁿ = Dict()
                Jᴴ = Dict()

                for ℵ in (1.0, 0.5)
                    set!(ocean.model, T=2.0, S=35.0)
                    set!(sea_ice.model, h=1.0, ℵ=ℵ)
                    compute_sea_ice_ocean_fluxes!(coupled_model)
                    𝒬ⁱⁿ[ℵ] = Array(interior(fluxes.interface_heat, :, :, 1))
                    Jᴴ[ℵ] = Array(interior(fluxes.freshwater_heat_content, :, :, 1))
                end

                @test all(𝒬ⁱⁿ[1.0] .> 0)
                @test 𝒬ⁱⁿ[0.5] ≈ 𝒬ⁱⁿ[1.0]
                @test all(Jᴴ[1.0] .!= 0)
                @test Jᴴ[0.5] ≈ Jᴴ[1.0] / 2
            end
        end
    end
end

@testset "Salt flux unit consistency" begin
    # The salt flux Jˢ = Eᵢ Sˢⁱ / ρᵒᶜ comes out in psu m s⁻¹: Eᵢ is a mass flux (kg m⁻² s⁻¹),
    # dividing by ρᵒᶜ (kg m⁻³) gives a volume flux (m s⁻¹), and the ice salinity (psu) scales it.

    for arch in test_architectures
        A = typeof(arch)
        @info "Testing salt flux unit consistency on $A"

        grid = LatitudeLongitudeGrid(arch,
                                     size = (4, 4, 1),
                                     latitude = (-10, 10),
                                     longitude = (0, 10),
                                     z = (-100, 0))

        ocean = ocean_simulation(grid, momentum_advection=nothing, closure=nothing, tracer_advection=nothing)
        sea_ice = sea_ice_simulation(grid, ocean)

        atmosphere = synthetic_prescribed_atmosphere(arch)
        radiation = synthetic_prescribed_radiation(arch)

        for sea_ice_ocean_heat_flux in [IceBathHeatFlux(), ThreeEquationHeatFlux()]
            @testset "Flux magnitude with $(nameof(typeof(sea_ice_ocean_heat_flux)))" begin
                interfaces = ComponentInterfaces(atmosphere, ocean, sea_ice;
                                                 radiation,
                                                 sea_ice_ocean_heat_flux)
                coupled_model = OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation, interfaces)

                # Set up melting conditions
                set!(ocean.model, T=2.0, S=35.0)  # Warm ocean
                set!(sea_ice.model, h=1.0, ℵ=1.0)

                time_step!(coupled_model, 60)

                # Get the computed fluxes
                Jˢ = coupled_model.interfaces.sea_ice_ocean_interface.fluxes.salt
                𝒬ⁱⁿ = coupled_model.interfaces.sea_ice_ocean_interface.fluxes.interface_heat

                Jˢ_cpu = Array(interior(Jˢ, :, :, 1))
                𝒬ⁱⁿ_cpu = Array(interior(𝒬ⁱⁿ, :, :, 1))

                # Heat flux should be O(100-1000) W/m² for strong melting
                @test all(𝒬ⁱⁿ_cpu .> 0)
                @test all(𝒬ⁱⁿ_cpu .< 1e5)  # Should not be unreasonably large

                # Jˢ ~ (Q / (ρᵒᶜ c ℰ)) ΔS ~ (1000 / (1025 · 4000 · 3e5)) · 30 ~ 2e-7 psu m s⁻¹
                @test all(abs.(Jˢ_cpu) .< 1e-3)
                @test all(abs.(Jˢ_cpu) .> 1e-10) # Should not be zero
            end
        end
    end
end

@testset "Salt flux density scaling" begin
    # This test verifies that the salt flux scales correctly with ocean reference density
    # Salt flux formula: Jˢ = (q / ρᵒᶜ) * (Sᵒᶜ - Sˢⁱ)

    liquidus = LinearLiquidus(Float64)
    αₕ = 0.0095
    αₛ = αₕ / 35
    u★ = 0.002
    L  = 334e3
    ρᵒᶜ = 1025.0
    cᵒᶜ = 3991.0

    Tᵒᶜ = 2.0
    Sᵒᶜ = 35.0
    Sˢⁱ = 5.0

    # Create a ThreeEquationHeatFlux without internal flux for testing
    flux = ThreeEquationHeatFlux()

    # Compute interface conditions
    ice_state = (; S = Sˢⁱ, h = 1.0, hc = 0.1, ℵ = 1.0, T = 0.0)
    Tb, Sb, q = solve_interface_conditions(flux, Tᵒᶜ, Sᵒᶜ, ice_state, αₕ, αₛ, u★, L, ρᵒᶜ, cᵒᶜ, liquidus)

    # q is a mass flux (kg/m²/s)
    # Salt flux with density conversion: Jˢ = (q / ρᵒᶜ) * (Sᵒᶜ - Sˢⁱ)
    ρᵒᶜ_standard = 1025.0
    ρᵒᶜ_altered  = 1030.0

    Jˢ_standard = (q / ρᵒᶜ_standard) * (Sᵒᶜ - Sˢⁱ)
    Jˢ_altered  = (q / ρᵒᶜ_altered)  * (Sᵒᶜ - Sˢⁱ)

    # Salt flux should scale inversely with ocean density
    @test Jˢ_standard / Jˢ_altered ≈ ρᵒᶜ_altered / ρᵒᶜ_standard

    # Verify the salt flux has reasonable magnitude
    # For typical conditions: q ~ 1e-5 kg/m²/s, ΔS ~ 30 psu, ρᵒᶜ ~ 1025 kg/m³
    # Jˢ ~ (1e-5 / 1025) * 30 ~ 3e-7 psu m/s
    @test abs(Jˢ_standard) < 1e-4  # Should be small
    @test abs(Jˢ_standard) > 1e-10 # Should not be negligible
end

@testset "Heat and salt flux consistency" begin
    # Verify that heat flux and salt flux are computed consistently
    # Key relationship: Q = ℰ * q, so q = Q / ℰ
    # Salt flux: Jˢ = (q / ρᵒᶜ) * (Sᵒᶜ - Sˢⁱ)

    liquidus = LinearLiquidus(Float64)
    αₕ = 0.0095
    αₛ = αₕ / 35
    u★ = 0.002
    ℰ  = 334e3   # Latent heat (J/kg)
    ρᵒᶜ = 1025.0
    cᵒᶜ = 3991.0

    Tᵒᶜ = 2.0
    Sᵒᶜ = 35.0
    Sˢⁱ = 5.0

    # Create a ThreeEquationHeatFlux without internal flux for testing
    flux = ThreeEquationHeatFlux()

    ice_state = (; S = Sˢⁱ, h = 1.0, hc = 0.1, ℵ = 1.0, T = 0.0)
    Tb, Sb, q = solve_interface_conditions(flux, Tᵒᶜ, Sᵒᶜ, ice_state, αₕ, αₛ, u★, ℰ, ρᵒᶜ, cᵒᶜ, liquidus)

    # Compute heat flux from melt rate
    Q = ℰ * q  # W/m² (without ice concentration scaling for this unit test)

    # Compute salt flux with ocean density conversion
    ΔS = Sᵒᶜ - Sˢⁱ
    Jˢ = (q / ρᵒᶜ) * ΔS

    # Verify the relationship: Jˢ * ρᵒᶜ * ℰ / ΔS should equal Q
    Q_from_salt = Jˢ * ρᵒᶜ * ℰ / ΔS
    @test Q_from_salt ≈ Q

    # Also verify that temperature flux and salt flux have consistent scaling
    # Jᵀ = Q / (ρᵒᶜ * cᵒᶜ) has units K × m/s
    Jᵀ = Q / (ρᵒᶜ * cᵒᶜ)

    # Both Jᵀ and Jˢ should be O(1e-7) for these conditions
    @test abs(Jᵀ) > 1e-10
    @test abs(Jᵀ) < 1e-4
    @test abs(Jˢ) > 1e-10
    @test abs(Jˢ) < 1e-4
end

@testset "Frazil ice formation and salt flux" begin
    # When the ocean drops below freezing, frazil forms and its contribution enters the salt flux.

    for arch in test_architectures
        A = typeof(arch)
        @info "Testing frazil ice formation on $A"

        grid = LatitudeLongitudeGrid(arch,
                                     size = (4, 4, 1),
                                     latitude = (-10, 10),
                                     longitude = (0, 10),
                                     z = (-400, 0))

        ocean = ocean_simulation(grid, momentum_advection=nothing, closure=nothing, tracer_advection=nothing)
        sea_ice = sea_ice_simulation(grid, ocean)

        atmosphere = synthetic_prescribed_atmosphere(arch)
        radiation = synthetic_prescribed_radiation(arch)

        for sea_ice_ocean_heat_flux in [IceBathHeatFlux(), ThreeEquationHeatFlux()]
            @testset "Frazil with $(nameof(typeof(sea_ice_ocean_heat_flux)))" begin
                interfaces = ComponentInterfaces(atmosphere, ocean, sea_ice;
                                                 radiation,
                                                 sea_ice_ocean_heat_flux)
                coupled_model = OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation, interfaces)

                # Set up conditions where frazil might form:
                # Cold ocean near freezing with ice present
                # Freezing point at S=35 is about -1.9°C
                set!(ocean.model, T=-1.5, S=35.0)  # Cold but above freezing
                set!(sea_ice.model, h=1.0, ℵ=0.5)

                time_step!(coupled_model, 60)

                # Get the computed fluxes
                Jˢ = coupled_model.interfaces.sea_ice_ocean_interface.fluxes.salt
                𝒬ᶠʳᶻ = frazil_heat(ocean)

                Jˢ_cpu = Array(interior(Jˢ, :, :, 1))
                𝒬ᶠʳᶻ_cpu = Array(interior(𝒬ᶠʳᶻ, :, :, 1))

                # Salt flux should be finite and reasonably bounded
                @test all(isfinite.(Jˢ_cpu))
                @test all(abs.(Jˢ_cpu) .< 1e-3)

                # Frazil heat flux should be finite
                @test all(isfinite.(𝒬ᶠʳᶻ_cpu))
            end
        end
    end
end

@testset "Frazil as an ocean-only callback" begin
    for arch in test_architectures
        A = typeof(arch)
        @info "Testing the ocean's Frazil on $A"

        grid = RectilinearGrid(arch; size=(2, 2, 4), extent=(100e3, 100e3, 100), topology=(Periodic, Periodic, Bounded))
        kw = (; momentum_advection=nothing, tracer_advection=nothing, closure=nothing, coriolis=nothing, warn=false)
        Δt = 60

        # The first step initializes the simulation, which runs the frazil callback once before stepping
        ocean = ocean_simulation(grid; kw...)
        time_step!(ocean, Δt)
        set!(ocean.model, T=-2.5, S=35)
        time_step!(ocean, Δt)

        frazil = ocean.callbacks[:frazil].func
        z = reshape(Array(znodes(grid, Center())), 1, 1, :)
        Tₘ = melting_temperature.(Ref(frazil.liquidus), 35, z)
        ρᵒᶜ = NumericalEarth.EarthSystemModels.reference_density(ocean)
        cᵒᶜ = NumericalEarth.EarthSystemModels.heat_capacity(ocean)
        𝒬ᶠʳᶻ = - ρᵒᶜ * cᵒᶜ * sum(Tₘ .+ 2.5) * 25 / Δt

        @test all(Array(interior(ocean.model.tracers.T)) .≈ Tₘ)
        @test all(Array(interior(frazil.heat, :, :, 1)) .≈ 𝒬ᶠʳᶻ)

        unclipped = ocean_simulation(grid; frazil=nothing, kw...)
        time_step!(unclipped, Δt)
        set!(unclipped.model, T=-2.5, S=35)
        time_step!(unclipped, Δt)

        @test !haskey(unclipped.callbacks, :frazil)
        @test all(Array(interior(unclipped.model.tracers.T)) .≈ -2.5)

        # The coupled sea ice reads the ocean's frazil heat, which must freeze at the ice's liquidus
        fresh = ocean_simulation(grid; kw...)
        coupled_model = OceanSeaIceModel(fresh, sea_ice_simulation(grid, fresh))
        @test frazil_heat(fresh) === fresh.callbacks[:frazil].func.heat
        @test frazil_heat(unclipped) isa ZeroField
        @test !hasproperty(coupled_model.interfaces.sea_ice_ocean_interface.fluxes, :frazil_heat)

        mismatched = ocean_simulation(grid; frazil=Frazil(liquidus=LinearLiquidus(Float64; salinity_slope=0.06)), kw...)
        @test_throws ArgumentError OceanSeaIceModel(mismatched, sea_ice_simulation(grid, mismatched))
    end
end

# Needs an Oceananigans release with CliMA/Oceananigans.jl#6175
if isdefined(Oceananigans, :TopPressure)

@testset "No sea ice or frazil under an ice shelf" begin
    for arch in test_architectures
        A = typeof(arch)
        @info "Testing frazil masking under an ice shelf on $A"

        underlying_grid = LatitudeLongitudeGrid(arch,
                                                size = (4, 4, 4),
                                                latitude = (-10, 10),
                                                longitude = (0, 10),
                                                z = (-400, 0))

        # An ice shelf with its draft at -200 m covers the western half (i = 1, 2).
        ice_draft(λ, φ) = λ < 5 ? -200 : 0
        grid = ImmersedBoundaryGrid(underlying_grid, GridFittedVerticalBoundaries(; bottom_height = -400, top_height = ice_draft))

        ocean = ocean_simulation(grid, momentum_advection=nothing, closure=nothing, tracer_advection=nothing)
        sea_ice = sea_ice_simulation(grid, ocean)
        atmosphere = synthetic_prescribed_atmosphere(arch)
        radiation = synthetic_prescribed_radiation(arch)
        coupled_model = OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation)

        set!(ocean.model, T=-2.5, S=35)
        set!(sea_ice.model, h=1, ℵ=0.5)
        ocean.model.clock.last_Δt = 600
        ocean.callbacks[:frazil](ocean)

        liquidus = sea_ice.model.phase_transitions.liquidus
        z = reshape(Array(znodes(grid, Center())), 1, 1, :)
        Tₘ = melting_temperature.(Ref(liquidus), 35, z)
        T = Array(interior(ocean.model.tracers.T))
        𝒬ᶠʳᶻ = Array(interior(frazil_heat(ocean), :, :, 1))

        @test all(T[3:4, :, :] .≈ Tₘ)
        @test all(T[1:2, :, 1:2] .== -2.5)
        @test all(𝒬ᶠʳᶻ[1:2, :] .== 0)
        @test all(𝒬ᶠʳᶻ[3:4, :] .< 0)

        time_step!(coupled_model, 600)

        h = Array(interior(sea_ice.model.ice_thickness, :, :, 1))
        ℵ = Array(interior(sea_ice.model.ice_concentration, :, :, 1))
        fluxes = coupled_model.interfaces.sea_ice_ocean_interface.fluxes

        @test all(h[1:2, :] .== 0)
        @test all(ℵ[1:2, :] .== 0)
        @test all(h[3:4, :] .> 0)

        bottom_heat = coupled_model.interfaces.net_fluxes.sea_ice.bottom.heat

        for flux in (bottom_heat, frazil_heat(ocean), fluxes.salt, fluxes.freshwater)
            J = Array(interior(flux, :, :, 1))
            @test all(J[1:2, :] .== 0)
        end
    end
end

else
    @warn "Skipping the ice shelf frazil-masking test: this Oceananigans has no immersed tops"
end

@testset "Coupled model with different heat flux formulations" begin
    for arch in test_architectures
        A = typeof(arch)
        @info "Testing heat flux formulations on $A"

        grid = LatitudeLongitudeGrid(arch,
                                     size = (4, 4, 1),
                                     latitude = (-10, 10),
                                     longitude = (0, 10),
                                     z = (-400, 0))

        ocean = ocean_simulation(grid, momentum_advection=nothing, closure=nothing, tracer_advection=nothing)
        sea_ice = sea_ice_simulation(grid, ocean)

        atmosphere = synthetic_prescribed_atmosphere(arch)
        radiation = synthetic_prescribed_radiation(arch)

        # Test with ThreeEquationHeatFlux (default)
        @test begin
            coupled_model = OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation)
            flux_form = coupled_model.interfaces.sea_ice_ocean_interface.flux_formulation
            flux_form isa ThreeEquationHeatFlux
        end

        # Test with IceBathHeatFlux via ComponentInterfaces
        @test begin
            flux = IceBathHeatFlux()
            interfaces = ComponentInterfaces(atmosphere, ocean, sea_ice;
                                              radiation,
                                              sea_ice_ocean_heat_flux = flux)
            coupled_model = OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation, interfaces)
            flux_form = coupled_model.interfaces.sea_ice_ocean_interface.flux_formulation
            flux_form isa IceBathHeatFlux
        end

        for sea_ice_ocean_heat_flux in [IceBathHeatFlux(),
                                        ThreeEquationHeatFlux(),
                                        ThreeEquationHeatFlux(friction_velocity = MomentumBasedFrictionVelocity(minimum_friction_velocity = 0.002))]

            @testset "Time stepping with $(nameof(typeof(sea_ice_ocean_heat_flux))), u★ = $(sea_ice_ocean_heat_flux.friction_velocity)" begin
                interfaces = ComponentInterfaces(atmosphere, ocean, sea_ice;
                                                 radiation,
                                                 sea_ice_ocean_heat_flux)
                coupled_model = OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation, interfaces)
                @test begin
                    time_step!(coupled_model, 60)
                    true
                end
            end
        end
    end
end

@testset "Ice meltwater heat content" begin
    # Jᴴ is the heat content the ice meltwater carries into the ocean. It must vanish in open water
    # (h = ℵ = 0) for any friction velocity: the interface melt rate q is per unit ice area, so it is
    # scaled by ℵ. Note Jᴴ only reaches the temperature equation on mutable (z★) grids, so we check
    # the flux field itself rather than the ocean temperature.
    for arch in test_architectures
        A = typeof(arch)
        @info "Testing ice meltwater heat content on $A"

        grid = LatitudeLongitudeGrid(arch,
                                     size = (4, 4, 1),
                                     latitude = (-10, 10),
                                     longitude = (0, 10),
                                     z = (-100, 0))

        ocean = ocean_simulation(grid, momentum_advection=nothing, closure=nothing, tracer_advection=nothing)
        sea_ice = sea_ice_simulation(grid, ocean)

        atmosphere = synthetic_prescribed_atmosphere(arch)
        radiation = synthetic_prescribed_radiation(arch)

        for friction_velocity in (0.002, MomentumBasedFrictionVelocity()),
            ice_meltwater_enthalpy in (ZeroHeatContentMeltwater(), InterfaceTemperatureMeltwater())

            u★_name = friction_velocity isa Number ? "constant u★" : "momentum-based u★"
            @testset "$(nameof(typeof(ice_meltwater_enthalpy))) with $u★_name" begin
                sea_ice_ocean_heat_flux = ThreeEquationHeatFlux(; friction_velocity)
                interfaces = ComponentInterfaces(atmosphere, ocean, sea_ice;
                                                 radiation,
                                                 sea_ice_ocean_heat_flux,
                                                 ice_meltwater_enthalpy)
                coupled_model = OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation, interfaces)

                Jᴴ = coupled_model.interfaces.sea_ice_ocean_interface.fluxes.freshwater_heat_content

                # Open water: warm, moving ocean and no ice
                set!(ocean.model, T=10.0, S=35.0, u=0.4)
                set!(sea_ice.model, h=0, ℵ=0)
                time_step!(coupled_model, 60)
                @test all(Array(interior(Jᴴ, :, :, 1)) .== 0)

                # Melting ice: meltwater at Conservative Temperature 0 carries no heat content;
                # meltwater at the interface temperature Tᵦ < 0 removes heat from the ocean
                set!(ocean.model, T=2.0, S=35.0, u=0)
                set!(sea_ice.model, h=1, ℵ=1)
                time_step!(coupled_model, 60)
                Jᴴ_cpu = Array(interior(Jᴴ, :, :, 1))
                if ice_meltwater_enthalpy isa ZeroHeatContentMeltwater
                    @test all(Jᴴ_cpu .== 0)
                else
                    @test all(Jᴴ_cpu .< 0)
                end
            end
        end
    end
end

@testset "Momentum-based friction velocity uses the ice-ocean velocity difference" begin
    for arch in test_architectures
        A = typeof(arch)
        @info "Testing MomentumBasedFrictionVelocity on $A"

        grid = RectilinearGrid(arch, size = (4, 4), extent = (1, 1), topology = (Periodic, Periodic, Flat))

        uᵒ = XFaceField(grid)
        vᵒ = YFaceField(grid)
        uⁱ = XFaceField(grid)
        vⁱ = YFaceField(grid)

        ρₑ  = 1026.0
        Cᴰ  = 5.5e-3
        ρᵒᶜ = 1026.0
        τₛ  = SemiImplicitStress(uₑ = uᵒ, vₑ = vᵒ, ρₑ = ρₑ, Cᴰ = Cᴰ)

        fields = (; u = uⁱ, v = vⁱ)
        clock  = Clock{Float64}(time = 0)
        u★     = CenterField(grid)

        function friction_velocity(uᵒ₀, uⁱ₀; u★ₘᵢₙ = 0)
            set!(uᵒ, uᵒ₀)
            set!(uⁱ, uⁱ₀)
            fill_halo_regions!((uᵒ, vᵒ, uⁱ, vⁱ))
            launch!(arch, grid, :xy, _compute_friction_velocity!,
                    u★, MomentumBasedFrictionVelocity(minimum_friction_velocity = u★ₘᵢₙ), grid, τₛ, clock, fields, ρᵒᶜ)
            return Array(interior(u★))
        end

        Δu = 0.1
        expected = sqrt(ρₑ * Cᴰ / ρᵒᶜ) * Δu

        # Stationary ice under a moving ocean
        @test all(friction_velocity(Δu, 0) .≈ expected)

        # Ice drifting with the ocean: no shear, so only the floor remains
        @test all(friction_velocity(Δu, Δu) .== 0)
        @test all(friction_velocity(Δu, Δu; u★ₘᵢₙ = 0.005) .== 0.005)
        @test all(friction_velocity(Δu, 0; u★ₘᵢₙ = 0.005) .≈ max(expected, 0.005))

        # Only the velocity difference matters
        @test all(friction_velocity(0.3, 0.3 - Δu) .≈ expected)

        # Without sea-ice dynamics there is no stress, so only the floor remains
        launch!(arch, grid, :xy, _compute_friction_velocity!,
                u★, MomentumBasedFrictionVelocity(), grid, nothing, clock, fields, ρᵒᶜ)
        @test all(Array(interior(u★)) .== 0.005)
    end
end
