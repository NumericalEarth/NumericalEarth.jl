include("runtests_setup.jl")

using ClimaSeaIce.SeaIceThermodynamics: melting_temperature
using NumericalEarth.EarthSystemModels.InterfaceComputations:
    NestedFrictionVelocitySolver, FixedPointSolver, DefaultInterfaceSolver, SimilarityTheoryFluxes, ComponentInterfaces, CanopyInterface, SoilConductiveFlux,
    BulkTemperature, SoilSkinTemperature, ConvectiveGustiness, AirLandInterfaceState,
    default_atmosphere_ocean_fluxes, atmosphere_sea_ice_similarity_theory, default_atmosphere_land_fluxes,
    MomentumRoughnessLength, ScalarRoughnessLength, atmosphere_land_stability_functions,
    atmosphere_sea_ice_stability_functions,
    atmosphere_land_solve_inputs, local_atmosphere_land_state, temperature_formulation,
    compute_interface_state, interface_state_on_search_lines,
    similarity_transfer_coefficients, buoyancy_scale, monin_obukhov_length,
    velocity_difference, vsgs², surface_atmosphere_temperature

# Skin temperature (K) of a bare soil tile, the imbalance of its energy budget (W m⁻²), and its friction velocity
# (m s⁻¹) and sensible and latent heat fluxes (W m⁻²).
function bare_soil_skin(arch, FT, solver; ℓ, ℓˢ = ℓ / 10, wet_soil_resistance = nothing, column...)
    conductivity, thickness = 0.625, 0.05
    soil = CanopyInterface(FT; soil_humidity = bare_soil_humidity(FT; wet_soil_resistance),
                           ground_heat_flux = SoilConductiveFlux(FT(conductivity), FT(thickness)))
    fluxes = SimilarityTheoryFluxes(FT; stability_functions = atmosphere_land_stability_functions(FT),
                                    momentum_roughness_length = ℓ, temperature_roughness_length = ℓˢ,
                                    water_vapor_roughness_length = ℓˢ, solver)
    model = tiled_land_model(arch, FT; vegetated = soil, cover_fraction = 0.0, interface_kw = (; bare_fluxes = fluxes), column...)
    skin = model.interfaces.atmosphere_land_interface.bare
    radiation = model.interfaces.exchanger.radiation.state
    T = scalar(skin.state.temperature)

    σ = model.radiation.stefan_boltzmann_constant
    α = model.radiation.surface_properties.land.albedo
    ϵ = model.radiation.surface_properties.land.emissivity
    net_radiation = - (1 - α) * scalar(radiation.ℐꜜˢʷ) - ϵ * (scalar(radiation.ℐꜜˡʷ) + σ * T^4)
    ground_heat_flux = conductivity / thickness * (T - scalar(model.land.temperature))
    turbulent_heat_flux = scalar(skin.fluxes.sensible_heat) + scalar(skin.fluxes.latent_heat)
    fluxes = (scalar(skin.fluxes.friction_velocity), scalar(skin.fluxes.sensible_heat), scalar(skin.fluxes.latent_heat))
    return T, net_radiation - ground_heat_flux - turbulent_heat_flux, fluxes
end

# A bare soil tile with a massless skin in a dry column at the air temperature, and the pointwise arguments
# of its interface solver.
function soil_skin_column(arch, FT, solver; ℓ, ℓθ = ℓ / 10, ℓq = ℓ / 10, subgrid_velocities = ConvectiveGustiness{FT}(), column...)
    soil = CanopyInterface(FT; soil_humidity = bare_soil_humidity(FT), ground_heat_flux = SoilConductiveFlux(FT(0.625), FT(0.05)))
    fluxes = SimilarityTheoryFluxes(FT; stability_functions = atmosphere_land_stability_functions(FT),
                                    momentum_roughness_length = ℓ, temperature_roughness_length = ℓθ,
                                    water_vapor_roughness_length = ℓq, subgrid_velocities, solver)
    model = tiled_land_model(arch, FT; vegetated = soil, cover_fraction = 0.0, interface_kw = (; bare_fluxes = fluxes),
                             air_temperature = 290.0, land_temperature = 290.0, water = 5.0, column...)
    skin = model.interfaces.atmosphere_land_interface.bare
    inputs = atmosphere_land_solve_inputs(model, skin.formulation)
    Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ = @allowscalar local_atmosphere_land_state(1, 1, inputs, skin.state)
    return skin, (; Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ = inputs.atmosphere_properties)
end

# Skin temperature (K), friction velocity (m s⁻¹) and sensible heat flux (W m⁻²) of the tile, and the relative
# misses of the similarity relations u★ = Ξu U, θ★ = Ξθ Δθ and q★ = Ξq Δq by its stored state, with the transfer
# coefficients and the bulk speed U evaluated at the stability and the gustiness that the stored scales imply.
# Then the imbalance of the energy budget of the skin (W m⁻²).
function soil_skin_similarity(arch, FT, solver; column...)
    skin, (; Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ) = soil_skin_column(arch, FT, solver; column...)
    fluxes, ℂᵃᵗ = ℙⁱⁿ.turbulent_fluxes, ℙₐ.thermodynamics_parameters
    u★, θ★, q★ = scalar(skin.fluxes.friction_velocity), scalar(skin.fluxes.temperature_scale), scalar(skin.fluxes.water_vapor_scale)
    T, q = scalar(skin.state.temperature), scalar(skin.state.specific_humidity)

    b★ = buoyancy_scale(θ★, q★, ℂᵃᵗ, T, q, ℙₐ.gravitational_acceleration)
    Δu, Δv = velocity_difference(ℙⁱⁿ.velocity_difference, Ψₐ, (; u = zero(FT), v = zero(FT)))
    U = sqrt(Δu^2 + Δv^2 + vsgs²(fluxes.subgrid_velocities, u★, b★, Ψₐ.h_bℓ))
    L = monin_obukhov_length(u★, b★, fluxes.von_karman_constant)
    Ξu, Ξθ, Ξq = similarity_transfer_coefficients(fluxes, u★, U, L, T, Ψₐ.z, ℂᵃᵗ)
    Δθ = surface_atmosphere_temperature(Ψₐ, ℙₐ) - T
    misses = (u★ / (Ξu * U) - 1, θ★ / (Ξθ * Δθ) - 1, q★ / (Ξq * (Ψₐ.q - q)) - 1)

    net_radiation = - (1 - Ψᵣ.α) * Ψᵣ.ℐꜜˢʷ - Ψᵣ.ϵ * (Ψᵣ.ℐꜜˡʷ + Ψᵣ.σ * T^4)
    ground_heat_flux = FT(0.625) / FT(0.05) * (T - Ψˡᵃ.T)
    imbalance = net_radiation - ground_heat_flux - scalar(skin.fluxes.sensible_heat) - scalar(skin.fluxes.latent_heat)

    return (T, u★, scalar(skin.fluxes.sensible_heat)), misses, imbalance
end

# Friction velocity (m s⁻¹) and sensible and latent heat fluxes (W m⁻²) of a bare soil column whose interface is
# held at the land temperature. Calm air has several fixed points, so the reference is root-solved too, but held
# at a temperature rather than closing an energy budget.
function bulk_soil_fluxes(arch, FT; ℓ, ℓˢ = ℓ / 10, wet_soil_resistance = nothing, column...)
    fluxes = SimilarityTheoryFluxes(FT; stability_functions = atmosphere_land_stability_functions(FT),
                                    momentum_roughness_length = ℓ, temperature_roughness_length = ℓˢ,
                                    water_vapor_roughness_length = ℓˢ, solver = NestedFrictionVelocitySolver(FT))
    state = (; temperature = BulkTemperature(), specific_humidity = bare_soil_humidity(FT; wet_soil_resistance))
    model = coupled_land_model(arch, FT; atmosphere_land_fluxes = fluxes, atmosphere_land_interface_state = state, column...)
    interface = model.interfaces.atmosphere_land_interface
    return scalar(interface.fluxes.friction_velocity), scalar(interface.fluxes.sensible_heat), scalar(interface.fluxes.latent_heat)
end

# A single column of ocean beneath a steady atmosphere and steady downwelling radiation.
function ocean_column_components(arch, FT; air_temperature, air_specific_humidity, wind, shortwave, longwave)
    grid = LatitudeLongitudeGrid(arch, FT; size = 1, latitude = 10, longitude = 10, z = (-1, 0),
                                 topology = (Flat, Flat, Bounded))
    atmosphere = PrescribedAtmosphere(grid; surface_layer_height = 10, boundary_layer_height = 600)
    fill!(parent(atmosphere.temperature), air_temperature)
    fill!(parent(atmosphere.specific_humidity), air_specific_humidity)
    fill!(parent(atmosphere.velocities.u), wind)
    fill!(parent(atmosphere.pressure), 101325)
    radiation = PrescribedRadiation(grid)
    fill!(parent(radiation.downwelling_shortwave), shortwave)
    fill!(parent(radiation.downwelling_longwave), longwave)
    ocean = ocean_simulation(grid; momentum_advection = nothing, tracer_advection = nothing, closure = nothing,
                             bottom_drag_coefficient = 0)
    return grid, atmosphere, radiation, ocean
end

# Skin temperature (K) of bare sea ice and the imbalance of its energy budget (W m⁻²).
function sea_ice_skin(arch, FT; solver = NestedFrictionVelocitySolver(FT), ℓ, thickness, salinity = 33, conductivity = 2, shortwave, longwave, column...)
    grid, atmosphere, radiation, ocean = ocean_column_components(arch, FT; shortwave, longwave, column...)
    set!(ocean.model, T = -1.8, S = salinity)
    sea_ice = sea_ice_simulation(grid, ocean; dynamics = nothing, snow_thermodynamics = nothing, conductivity)
    set!(sea_ice.model, h = thickness, ℵ = 1)
    fluxes = SimilarityTheoryFluxes(FT; stability_functions = atmosphere_sea_ice_stability_functions(FT),
                                    momentum_roughness_length = ℓ, temperature_roughness_length = ℓ / 10,
                                    water_vapor_roughness_length = ℓ / 10,
                                    solver)
    interfaces = ComponentInterfaces(atmosphere, ocean, sea_ice; radiation, atmosphere_sea_ice_fluxes = fluxes)
    model = OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation, interfaces)
    skin = model.interfaces.atmosphere_sea_ice_interface
    T = scalar(skin.state.temperature) + convert(FT, 273.15)

    σ = model.radiation.stefan_boltzmann_constant
    α = model.radiation.surface_properties.sea_ice.albedo
    ϵ = model.radiation.surface_properties.sea_ice.emissivity
    net_radiation = (1 - α) * shortwave + ϵ * (longwave - σ * T^4)
    base_temperature = melting_temperature(sea_ice.model.phase_transitions.liquidus, salinity) + 273.15
    conductive_heat_flux = conductivity / thickness * (T - base_temperature)
    turbulent_heat_flux = scalar(skin.fluxes.sensible_heat) + scalar(skin.fluxes.latent_heat)
    return T, net_radiation - conductive_heat_flux - turbulent_heat_flux
end

# Friction velocity (m s⁻¹) and sensible and latent heat fluxes (W m⁻²) over an ocean at 20 ᵒC.
function ocean_fluxes(arch, FT, solver; column...)
    grid, atmosphere, radiation, ocean = ocean_column_components(arch, FT; column...)
    set!(ocean.model, T = 20, S = 35)
    fluxes = SimilarityTheoryFluxes(FT; solver)
    interfaces = ComponentInterfaces(atmosphere, ocean; radiation, atmosphere_ocean_fluxes = fluxes)
    model = OceanOnlyModel(ocean; atmosphere, radiation, interfaces)
    fluxes = model.interfaces.atmosphere_ocean_interface.fluxes
    return scalar(fluxes.friction_velocity), scalar(fluxes.sensible_heat), scalar(fluxes.latent_heat)
end

@testset "NestedFrictionVelocitySolver closes the energy balance of a massless land skin in calm air" begin
    # Rough surfaces under light wind: sunny over cool wet soil, hot and dry over drier soil, and at night. Then
    # still, sunny air over a surface whose roughness lengths depend on u★.
    calm_columns = ((; ℓ = 1.0, wind = 0.3,  shortwave = 1000.0, air_temperature = 305.0, air_specific_humidity = 0.002,
                       land_temperature = 295.0, water = 150.0),
                    (; ℓ = 1.5, wind = 0.04, shortwave = 200.0,  air_temperature = 318.0, air_specific_humidity = 0.012,
                       land_temperature = 328.0, water = 45.0),
                    (; ℓ = 1.5, wind = 1.0,  shortwave = 0.0,    air_temperature = 305.0, air_specific_humidity = 0.006,
                       land_temperature = 305.0, water = 150.0),
                    (; ℓ = MomentumRoughnessLength(Float64), ℓˢ = ScalarRoughnessLength(Float64), wind = 0.0,
                       shortwave = 1000.0, air_temperature = 305.0, air_specific_humidity = 0.006,
                       land_temperature = 315.0, water = 45.0))

    for arch in test_architectures, column in calm_columns, wet_soil_resistance in (nothing, ExponentialSoilResistance(Float64))
        T, imbalance, fluxes = bare_soil_skin(arch, Float64, NestedFrictionVelocitySolver(Float64); wet_soil_resistance, column...)
        @test imbalance ≈ 0 atol=1e-2

        # The skin's fluxes are those of a surface held at its temperature, over wet soil whose humidity does not
        # depend on the land temperature that the reference changes.
        if column.water == 150
            reference = bulk_soil_fluxes(arch, Float64; wet_soil_resistance, column..., land_temperature = T)
            @test all(isapprox.(fluxes, reference; rtol = 1e-6))
        end
    end

    for arch in test_architectures
        column = (; first(calm_columns)..., ℓ = 1f0)
        T, imbalance, fluxes = bare_soil_skin(arch, Float32, NestedFrictionVelocitySolver(Float32); column...)
        reference = bulk_soil_fluxes(arch, Float32; column..., land_temperature = T)
        @test T isa Float32
        @test imbalance ≈ 0 atol=5e-2
        @test all(isapprox.(fluxes, reference; rtol = 1e-2))
    end
end

@testset "NestedFrictionVelocitySolver satisfies the similarity relations over a massless land skin in free convection" begin
    # In light wind under strong sun, the momentum transfer coefficient of the land stability functions peaks at a
    # moderately unstable stability, so a friction velocity has two stationary stabilities unless the gustiness
    # outweighs the fall of the coefficient, and the skin lies on the free-convective one.
    gustiness = ((; subgrid_velocities = nothing),
                 (; subgrid_velocities = 0.5),
                 (; subgrid_velocities = ConvectiveGustiness{Float64}()),
                 (; subgrid_velocities = ConvectiveGustiness{Float64}(), surface_layer_height = 100, boundary_layer_height = 100),
                 (; subgrid_velocities = ConvectiveGustiness{Float64}(gustiness_parameter = 0.5), boundary_layer_height = 100))

    for arch in test_architectures, setting in gustiness, wind in (0.25, 0.75, 1.5), shortwave in (500.0, 1000.0), ℓ in (0.01, 0.1, 0.5)
        column = (; ℓ, wind, shortwave, setting...)
        state, misses = soil_skin_similarity(arch, Float64, NestedFrictionVelocitySolver(Float64); column...)
        @test all(abs.(misses) .< 1e-6)

        # The solver of the default satisfies them too, at the same state.
        reference, reference_misses = soil_skin_similarity(arch, Float64, DefaultInterfaceSolver(Float64); column...)
        @test all(abs.(reference_misses) .< 1e-6)
        @test all(isapprox.(state, reference; rtol = 1e-6))
    end

    for arch in test_architectures
        # The skin of #1000: without gustiness the stationary layer is at the bound of the stability functions,
        # where u★ is well below the largest u★ of a stationary layer.
        worst = (; ℓ = 0.1, wind = 0.75, shortwave = 1000.0, subgrid_velocities = nothing)
        (T, u★, 𝒬ᵀ), misses = soil_skin_similarity(arch, Float64, NestedFrictionVelocitySolver(Float64); worst...)
        (T₀, u★₀, 𝒬ᵀ₀), _ = soil_skin_similarity(arch, Float64, DefaultInterfaceSolver(Float64); worst...)
        @test all(abs.(misses) .< 1e-6)
        @test T ≈ T₀ rtol=1e-8
        @test u★ ≈ u★₀ rtol=1e-6
        @test 𝒬ᵀ ≈ 𝒬ᵀ₀ rtol=1e-6

        # Columns with several interface states, with their skin temperature (K) and friction velocity (m s⁻¹).
        # The search returns the first state along the stationary layers from the neutral one, which is less
        # unstable than the state that the default solver returns.
        several = ((; ℓ = 0.5, wind = 0.5, shortwave = 1000.0, subgrid_velocities = 0.5) =>
                       ((300.8826071326, 0.1552527630), (300.6886535030, 0.0803555888)),
                   (; ℓ = 1.5, wind = 0.25, shortwave = 1000.0, subgrid_velocities = nothing, water = 150.0,
                      air_temperature = 295.0, land_temperature = 295.0) =>
                       ((295.1907698242, 0.0952472060), (296.5633246692, 0.0312568933)))

        for (column, (nested_state, default_state)) in several
            (T, u★, _), misses = soil_skin_similarity(arch, Float64, NestedFrictionVelocitySolver(Float64); column...)
            (T₀, u★₀, _), default_misses = soil_skin_similarity(arch, Float64, DefaultInterfaceSolver(Float64); column...)
            @test all(abs.(misses) .< 1e-6)
            @test all(abs.(default_misses) .< 1e-6)
            @test T ≈ nested_state[1] rtol=1e-8
            @test u★ ≈ nested_state[2] rtol=1e-6
            @test T₀ ≈ default_state[1] rtol=1e-8
            @test u★₀ ≈ default_state[2] rtol=1e-6
        end

        # Both searches are type stable and do not allocate, in either precision.
        for FT in (Float64, Float32)
            column = (; ℓ = FT(0.1), wind = 0.75, shortwave = 1000.0, subgrid_velocities = nothing)
            state, misses = soil_skin_similarity(arch, FT, NestedFrictionVelocitySolver(FT); column...)
            reference, _ = soil_skin_similarity(arch, FT, DefaultInterfaceSolver(FT); column...)
            @test first(state) isa FT
            @test all(abs.(misses) .< ifelse(FT == Float64, 1e-6, 1e-3))
            @test all(isapprox.(state, reference; rtol = ifelse(FT == Float64, 1e-6, 1e-3)))

            _, (; Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ) = soil_skin_column(CPU(), FT, NestedFrictionVelocitySolver(FT); column...)
            Ψ⁰ = AirLandInterfaceState(FT(1e-4), FT(1e-4), FT(1e-4), zero(FT), zero(FT), Ψˡᵃ.T, FT(0.01))
            Ψ  = @inferred compute_interface_state(ℙⁱⁿ, Ψ⁰, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ, (;))
            @test Ψ.temperature isa FT
            @test Ψ.temperature ≈ first(state) rtol=ifelse(FT == Float64, 1e-8, 1e-4)
            allocated_bytes(ℙⁱⁿ, Ψ⁰, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ) =
                @allocated compute_interface_state(ℙⁱⁿ, Ψ⁰, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ, (;))
            @test allocated_bytes(ℙⁱⁿ, Ψ⁰, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ) == 0
        end
    end
end

@testset "NestedFrictionVelocitySolver satisfies the similarity relations where a search line has several stationary layers" begin
    warm = (; air_temperature = 295.0, land_temperature = 295.0)
    weak_gustiness(β) = ConvectiveGustiness{Float64}(gustiness_parameter = β)
    rough_ocean = MomentumRoughnessLength(Float64; wave_formulation = 0.5, maximum_roughness_length = 5)

    # Still and nearly still air over rough surfaces with weak convective gustiness, where the momentum relation
    # holds at three stabilities whatever the friction velocity. Then a roughness length that grows with u★,
    # the most unstable layers past ζ = −10⁶, a stationary layer at the stable bound, and unequal roughness
    # lengths for temperature and humidity.
    columns = ((; ℓ = 3.0, wind = 0.0,  shortwave = 300.0, water = 150.0, boundary_layer_height = 200, subgrid_velocities = weak_gustiness(0.3), warm...),
               (; ℓ = 2.0, wind = 0.0,  shortwave = 300.0, water = 150.0, boundary_layer_height = 200, subgrid_velocities = weak_gustiness(0.2), warm...),
               (; ℓ = 3.0, wind = 0.05, shortwave = 300.0, subgrid_velocities = weak_gustiness(0.2), warm...),
               (; ℓ = 3.0, wind = 0.02, shortwave = 400.0, boundary_layer_height = 1000, subgrid_velocities = weak_gustiness(0.15), warm...),
               (; ℓ = rough_ocean, ℓθ = ScalarRoughnessLength(Float64), ℓq = ScalarRoughnessLength(Float64), wind = 0.1,
                  shortwave = 1000.0, boundary_layer_height = 50, warm...),
               (; ℓ = 1e-4, wind = 0.0, shortwave = 600.0, water = 150.0, surface_layer_height = 100, boundary_layer_height = 50,
                  subgrid_velocities = weak_gustiness(0.2), warm...),
               (; ℓ = 0.1, wind = 5.0, shortwave = 0.0, water = 150.0, surface_layer_height = 30, boundary_layer_height = 1500,
                  subgrid_velocities = 0.5, warm...),
               (; ℓ = 0.1, ℓθ = 0.01, ℓq = 5e-4, wind = 0.25, shortwave = 500.0, water = 150.0, warm...),
               (; ℓ = 3.0, ℓθ = 0.01, ℓq = 5e-4, wind = 0.0, shortwave = 300.0, water = 150.0, boundary_layer_height = 200,
                  subgrid_velocities = weak_gustiness(0.3), warm...))

    for arch in test_architectures, column in columns
        _, (momentum_miss, temperature_miss, humidity_miss), imbalance =
            soil_skin_similarity(arch, Float64, NestedFrictionVelocitySolver(Float64); column...)
        @test abs(momentum_miss) < 1e-6
        @test abs(temperature_miss) < 1e-6
        @test abs(humidity_miss) < 1e-6
        @test imbalance ≈ 0 atol=1e-6
    end

    # The search over the most unstable stationary layers reaches the state of the default solver in the first
    # column, where the search from the neutral layer reaches a less unstable one, and does not allocate.
    for arch in test_architectures
        column = first(columns)
        (T, u★, _), _ = soil_skin_similarity(arch, Float64, NestedFrictionVelocitySolver(Float64); column...)
        (T₀, u★₀, _), _ = soil_skin_similarity(arch, Float64, DefaultInterfaceSolver(Float64); column...)
        @test u★ > 3 * u★₀

        _, (; Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ) = soil_skin_column(CPU(), Float64, NestedFrictionVelocitySolver(Float64); column...)
        t  = temperature_formulation(ℙⁱⁿ.state)
        Ψ⁰ = AirLandInterfaceState(1e-4, 1e-4, 1e-4, 0.0, 0.0, Ψˡᵃ.T, 0.01)
        Ψ, residual = @inferred interface_state_on_search_lines(true, t, ℙⁱⁿ, Ψ⁰, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ, (;))
        @test residual ≈ 0 atol=1e-7
        @test Ψ.temperature ≈ T₀ rtol=1e-8
        @test Ψ.fluxes.u★ ≈ u★₀ rtol=1e-4
        allocated_bytes(t, ℙⁱⁿ, Ψ⁰, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ) =
            @allocated interface_state_on_search_lines(true, t, ℙⁱⁿ, Ψ⁰, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ, (;))
        @test allocated_bytes(t, ℙⁱⁿ, Ψ⁰, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ) == 0
    end

    for arch in test_architectures
        column = (; ℓ = 3f0, wind = 0.0, shortwave = 300.0, water = 150.0, boundary_layer_height = 200,
                    subgrid_velocities = ConvectiveGustiness{Float32}(gustiness_parameter = 0.3), warm...)
        (T, _, _), misses, imbalance = soil_skin_similarity(arch, Float32, NestedFrictionVelocitySolver(Float32); column...)
        @test T isa Float32
        @test all(abs.(misses) .< 1e-3)
        @test imbalance ≈ 0 atol=5e-2
    end
end

@testset "NestedFrictionVelocitySolver closes the energy balance of a sea-ice skin in still air" begin
    # Still air under a cloudy night sky: the skin is warmer than the air and loses heat by free convection.
    for arch in test_architectures, (FT, tolerance) in ((Float64, 1e-2), (Float32, 5e-2))
        T, imbalance = sea_ice_skin(arch, FT; ℓ = 1e-2, thickness = 2, wind = 0, air_temperature = 263,
                                    air_specific_humidity = 0.0015, shortwave = 0, longwave = 300)
        @test T isa FT
        @test T > 263
        @test imbalance ≈ 0 atol=tolerance
    end
end

@testset "NestedFrictionVelocitySolver agrees with the fixed point over the ocean" begin
    column = (; wind = 5, air_temperature = 290, air_specific_humidity = 0.008, shortwave = 0, longwave = 350)
    for arch in test_architectures, (FT, tolerance) in ((Float64, 1e-6), (Float32, 1e-4))
        root_fluxes = ocean_fluxes(arch, FT, NestedFrictionVelocitySolver(FT); column...)
        fixed_point_fluxes = ocean_fluxes(arch, FT, FixedPointSolver(FT); column...)
        @test first(root_fluxes) isa FT
        @test all(isapprox.(root_fluxes, fixed_point_fluxes; rtol = tolerance))
    end

    # Still air over an ocean colder than the air has no stationary layer within the friction velocities of the
    # search, and the solver returns the fixed point.
    for arch in test_architectures
        still = (; column..., wind = 0, air_temperature = 298)
        root_fluxes = ocean_fluxes(arch, Float64, NestedFrictionVelocitySolver(Float64); still...)
        fixed_point_fluxes = ocean_fluxes(arch, Float64, FixedPointSolver(Float64); still...)
        @test all(isapprox.(root_fluxes, fixed_point_fluxes; rtol = 1e-6, atol = 1e-12))
    end
end

@testset "Default tolerance of the atmosphere-ocean solver" begin
    column = (; wind = 5, air_temperature = 290, air_specific_humidity = 0.008, shortwave = 0, longwave = 350)
    for arch in test_architectures, (FT, tolerance) in ((Float64, 1e-8), (Float32, 1f-7))
        grid, atmosphere, radiation, ocean = ocean_column_components(arch, FT; column...)
        interfaces = ComponentInterfaces(atmosphere, ocean; radiation)
        solver = interfaces.atmosphere_ocean_interface.formulation.turbulent_fluxes.solver
        @test solver === DefaultInterfaceSolver(FT; tolerance)

        # The other interfaces keep the tolerance of the solver
        @test atmosphere_sea_ice_similarity_theory(FT).solver === DefaultInterfaceSolver(FT)
        @test default_atmosphere_land_fluxes(true, FT).solver === DefaultInterfaceSolver(FT)

        fluxes = ocean_fluxes(arch, FT, default_atmosphere_ocean_fluxes(FT).solver; column...)
        reference = ocean_fluxes(arch, FT, DefaultInterfaceSolver(FT; tolerance = 1e-8); column...)
        @test all(isapprox.(fluxes, reference; rtol = 1e-5))
    end
end

@testset "Interface solver selection" begin
    calm = (; ℓ = 1.0, wind = 0.3, shortwave = 1000.0, air_temperature = 305.0, air_specific_humidity = 0.002,
              land_temperature = 295.0, water = 150.0)

    for arch in test_architectures
        # The default solver solves a massless land skin by its own nested searches, not by the friction-velocity
        # root search, and both close the energy budget...
        T₀, imbalance₀, fluxes₀ = bare_soil_skin(arch, Float64, DefaultInterfaceSolver(Float64); calm...)
        Tʳ, imbalanceʳ, fluxesʳ = bare_soil_skin(arch, Float64, NestedFrictionVelocitySolver(Float64); calm...)
        @test imbalance₀ ≈ 0 atol=1e-2
        @test imbalanceʳ ≈ 0 atol=1e-2
        @test fluxes₀ !== fluxesʳ
        @test T₀ ≈ Tʳ rtol=1e-6
        @test all(isapprox.(fluxes₀, fluxesʳ; rtol = 1e-6))

        # ...and the FixedPointSolver forces the fixed point, which does not close the budget in calm air.
        Tᶠ, _, fluxesᶠ = bare_soil_skin(arch, Float64, FixedPointSolver(Float64); calm...)
        @test fluxesᶠ !== fluxesʳ
        @test fluxesᶠ !== fluxes₀
        @test Tᶠ != Tʳ
        @test Tᶠ != T₀
    end

    # The nested solver over sea ice finds this skin temperature (ᵒC).
    for arch in test_architectures
        T, imbalance = sea_ice_skin(arch, Float64; ℓ = 1e-2, thickness = 2, wind = 0, air_temperature = 263,
                                    air_specific_humidity = 0.0015, shortwave = 0, longwave = 300)
        Tᶠ, _ = sea_ice_skin(arch, Float64; solver = FixedPointSolver(Float64), ℓ = 1e-2, thickness = 2, wind = 0,
                             air_temperature = 263, air_specific_humidity = 0.0015, shortwave = 0, longwave = 300)
        @test T ≈ -7.533190710304893 + convert(Float64, 273.15) rtol=1e-8
        @test Tᶠ != T
    end

    # Surfaces the nested search does not solve are rejected when the interface is built.
    for arch in test_architectures
        root = SimilarityTheoryFluxes(Float64; stability_functions = atmosphere_land_stability_functions(Float64),
                                      solver = NestedFrictionVelocitySolver(Float64))
        prognostic = (; temperature = SoilSkinTemperature(1.5, 0.05; heat_capacity = 1e5),
                        specific_humidity = bare_soil_humidity(Float64))
        column = Base.structdiff(calm, NamedTuple{(:ℓ,)})
        canopy = CanopyInterface(Float64; soil_humidity = bare_soil_humidity(Float64))
        @test_throws "NestedFrictionVelocitySolver solves" coupled_land_model(arch; atmosphere_land_fluxes = root,
                                                                              atmosphere_land_interface_state = prognostic,
                                                                              column...)
        @test_throws "NestedFrictionVelocitySolver solves" tiled_land_model(arch, Float64; vegetated = canopy, cover_fraction = 0.6,
                                                                            interface_kw = (; vegetated_fluxes = root), column...)
        coefficient_fluxes = CoefficientBasedFluxes(solver = NestedFrictionVelocitySolver(Float64))
        grid, atmosphere, radiation, ocean = ocean_column_components(arch, Float64; wind = 1, air_temperature = 290,
                                                                     air_specific_humidity = 0.008, shortwave = 0, longwave = 350)
        @test_throws "requires SimilarityTheoryFluxes" ComponentInterfaces(atmosphere, ocean; radiation, atmosphere_ocean_fluxes = coefficient_fluxes)
    end

    # The default solver of a land skin needs bounded stability functions and a closed-form gustiness, which the
    # nested search and the fixed point do not.
    for arch in test_architectures, heat_capacity in (nothing, 1e5)
        skin = (; temperature = SoilSkinTemperature(1.5, 0.05; heat_capacity), specific_humidity = bare_soil_humidity(Float64))
        column = Base.structdiff(calm, NamedTuple{(:ℓ,)})
        unbounded(solver) = SimilarityTheoryFluxes(Float64; solver)
        @test_throws "requires atmosphere_land_stability_functions" coupled_land_model(arch; atmosphere_land_fluxes = unbounded(DefaultInterfaceSolver(Float64)),
                                                                                       atmosphere_land_interface_state = skin, column...)
        model = coupled_land_model(arch; atmosphere_land_fluxes = unbounded(FixedPointSolver(Float64)), atmosphere_land_interface_state = skin, column...)
        @test isfinite(scalar(model.interfaces.atmosphere_land_interface.state.temperature))
        if isnothing(heat_capacity)
            model = coupled_land_model(arch; atmosphere_land_fluxes = unbounded(NestedFrictionVelocitySolver(Float64)), atmosphere_land_interface_state = skin, column...)
            @test isfinite(scalar(model.interfaces.atmosphere_land_interface.state.temperature))
        end
    end
end
