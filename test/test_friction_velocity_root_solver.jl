include("runtests_setup.jl")

using ClimaSeaIce.SeaIceThermodynamics: melting_temperature
using NumericalEarth.EarthSystemModels.InterfaceComputations:
    FrictionVelocityRootSolver, SimilarityTheoryFluxes, ComponentInterfaces, CanopyInterface, SoilConductiveFlux,
    MomentumRoughnessLength, ScalarRoughnessLength, ConvectiveGustiness, atmosphere_land_stability_functions,
    atmosphere_sea_ice_stability_functions

# Skin temperature (K) of a bare soil tile, the imbalance of its energy budget (W m⁻²), and its friction velocity (m s⁻¹).
function bare_soil_skin(arch, FT, solver_stop_criteria; ℓ, ℓˢ = ℓ / 10, wet_soil_resistance = nothing,
                        subgrid_velocities = ConvectiveGustiness{FT}(), column...)
    conductivity, thickness = 0.625, 0.05
    soil = CanopyInterface(FT; soil_humidity = bare_soil_humidity(FT; wet_soil_resistance),
                           ground_heat_flux = SoilConductiveFlux(FT(conductivity), FT(thickness)))
    fluxes = SimilarityTheoryFluxes(FT; stability_functions = atmosphere_land_stability_functions(FT),
                                    momentum_roughness_length = ℓ, temperature_roughness_length = ℓˢ,
                                    water_vapor_roughness_length = ℓˢ, subgrid_velocities, solver_stop_criteria)
    model = tiled_land_model(arch, FT; vegetated = soil, cover_fraction = 0.0, interface_kw = (; bare_fluxes = fluxes), column...)
    skin = model.interfaces.atmosphere_land_interface.bare
    radiation = model.interfaces.exchanger.radiation.state
    T = scalar(skin.temperature)

    σ = model.radiation.stefan_boltzmann_constant
    α = model.radiation.surface_properties.land.albedo
    ϵ = model.radiation.surface_properties.land.emissivity
    net_radiation = - (1 - α) * scalar(radiation.ℐꜜˢʷ) - ϵ * (scalar(radiation.ℐꜜˡʷ) + σ * T^4)
    ground_heat_flux = conductivity / thickness * (T - scalar(model.land.temperature))
    turbulent_heat_flux = scalar(skin.fluxes.sensible_heat) + scalar(skin.fluxes.latent_heat)
    return T, net_radiation - ground_heat_flux - turbulent_heat_flux, scalar(skin.fluxes.friction_velocity)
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
function sea_ice_skin(arch, FT; ℓ, thickness, salinity = 33, conductivity = 2, shortwave, longwave, column...)
    grid, atmosphere, radiation, ocean = ocean_column_components(arch, FT; shortwave, longwave, column...)
    set!(ocean.model, T = -1.8, S = salinity)
    sea_ice = sea_ice_simulation(grid, ocean; dynamics = nothing, snow_thermodynamics = nothing, conductivity)
    set!(sea_ice.model, h = thickness, ℵ = 1)
    fluxes = SimilarityTheoryFluxes(FT; stability_functions = atmosphere_sea_ice_stability_functions(FT),
                                    momentum_roughness_length = ℓ, temperature_roughness_length = ℓ / 10,
                                    water_vapor_roughness_length = ℓ / 10,
                                    solver_stop_criteria = FrictionVelocityRootSolver(FT))
    interfaces = ComponentInterfaces(atmosphere, ocean, sea_ice; radiation, atmosphere_sea_ice_fluxes = fluxes)
    model = OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation, interfaces)
    skin = model.interfaces.atmosphere_sea_ice_interface
    T = scalar(skin.temperature) + convert(FT, 273.15)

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
function ocean_fluxes(arch, FT, solver_stop_criteria; column...)
    grid, atmosphere, radiation, ocean = ocean_column_components(arch, FT; column...)
    set!(ocean.model, T = 20, S = 35)
    fluxes = SimilarityTheoryFluxes(FT; solver_stop_criteria)
    interfaces = ComponentInterfaces(atmosphere, ocean; radiation, atmosphere_ocean_fluxes = fluxes)
    model = OceanOnlyModel(ocean; atmosphere, radiation, interfaces)
    fluxes = model.interfaces.atmosphere_ocean_interface.fluxes
    return scalar(fluxes.friction_velocity), scalar(fluxes.sensible_heat), scalar(fluxes.latent_heat)
end

@testset "FrictionVelocityRootSolver closes the energy balance of a massless land skin in calm air" begin
    # Rough surfaces under light wind: sunny over cool wet soil, hot and dry over drier soil, and at night. Then
    # still, sunny air over a surface whose roughness lengths depend on u★, and without gustiness.
    calm_columns = ((; ℓ = 1.0, wind = 0.3,  shortwave = 1000.0, air_temperature = 305.0, air_specific_humidity = 0.002,
                       land_temperature = 295.0, water = 150.0),
                    (; ℓ = 1.5, wind = 0.04, shortwave = 200.0,  air_temperature = 318.0, air_specific_humidity = 0.012,
                       land_temperature = 328.0, water = 45.0),
                    (; ℓ = 1.5, wind = 1.0,  shortwave = 0.0,    air_temperature = 305.0, air_specific_humidity = 0.006,
                       land_temperature = 305.0, water = 150.0),
                    (; ℓ = MomentumRoughnessLength(Float64), ℓˢ = ScalarRoughnessLength(Float64), wind = 0.0,
                       shortwave = 1000.0, air_temperature = 305.0, air_specific_humidity = 0.006,
                       land_temperature = 315.0, water = 45.0),
                    (; ℓ = 0.1, wind = 0.0, subgrid_velocities = nothing, shortwave = 1000.0, air_temperature = 290.0,
                       air_specific_humidity = 0.004, land_temperature = 290.0, water = 1.0))

    for arch in test_architectures, column in calm_columns, wet_soil_resistance in (nothing, ExponentialSoilResistance(Float64))
        T, imbalance = bare_soil_skin(arch, Float64, FrictionVelocityRootSolver(Float64); wet_soil_resistance, column...)
        Tᶠ, _ = bare_soil_skin(arch, Float64, nothing; wet_soil_resistance, column...)
        @test imbalance ≈ 0 atol=1e-2
        @test T ≈ Tᶠ atol=1e-3
    end

    for arch in test_architectures
        column = (; first(calm_columns)..., ℓ = 1f0)
        T, imbalance = bare_soil_skin(arch, Float32, FrictionVelocityRootSolver(Float32); column...)
        Tᶠ, _ = bare_soil_skin(arch, Float32, nothing; column...)
        @test T isa Float32
        @test imbalance ≈ 0 atol=5e-2
        @test T ≈ Tᶠ atol=1e-2
    end
end

@testset "FrictionVelocityRootSolver agrees with the massless-skin solver toward free convection" begin
    # Light wind over dry soil in strong sunshine, where the momentum transfer coefficient falls toward free
    # convection, without gustiness and with a constant gustiness.
    column = (; ℓ = 0.1, wind = 0.75, shortwave = 1000.0, air_temperature = 290.0, air_specific_humidity = 0.004,
                land_temperature = 290.0, water = 1.0)
    for arch in test_architectures, (FT, subgrid_velocities, tolerance) in ((Float64, nothing, 1e-6), (Float64, 0.5, 1e-6),
                                                                           (Float32, nothing, 1e-4))
        T, _, u★ = bare_soil_skin(arch, FT, FrictionVelocityRootSolver(FT); subgrid_velocities, column...)
        Tᶠ, _, u★ᶠ = bare_soil_skin(arch, FT, nothing; subgrid_velocities, column...)
        @test T ≈ Tᶠ rtol=tolerance
        @test u★ ≈ u★ᶠ rtol=10tolerance
    end
end

@testset "FrictionVelocityRootSolver closes the energy balance of a sea-ice skin in still air" begin
    # Still air under a cloudy night sky: the skin is warmer than the air and loses heat by free convection.
    for arch in test_architectures, (FT, tolerance) in ((Float64, 1e-2), (Float32, 5e-2))
        T, imbalance = sea_ice_skin(arch, FT; ℓ = 1e-2, thickness = 2, wind = 0, air_temperature = 263,
                                    air_specific_humidity = 0.0015, shortwave = 0, longwave = 300)
        @test T isa FT
        @test T > 263
        @test imbalance ≈ 0 atol=tolerance
    end
end

@testset "FrictionVelocityRootSolver agrees with the fixed point over the ocean" begin
    column = (; wind = 5, air_temperature = 290, air_specific_humidity = 0.008, shortwave = 0, longwave = 350)
    for arch in test_architectures, (FT, tolerance) in ((Float64, 1e-6), (Float32, 1e-4))
        root_fluxes = ocean_fluxes(arch, FT, FrictionVelocityRootSolver(FT); column...)
        fixed_point_fluxes = ocean_fluxes(arch, FT, nothing; column...)
        @test first(root_fluxes) isa FT
        @test all(isapprox.(root_fluxes, fixed_point_fluxes; rtol = tolerance))
    end
end
