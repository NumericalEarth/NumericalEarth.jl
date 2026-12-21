include("runtests_setup.jl")

using Breeze
using NumericalEarth
using Oceananigans
using Oceananigans.Units
using Oceananigans.TimeSteppers: update_state!
using NumericalEarth.Radiations: SurfaceRadiationProperties
using Statistics
using Test

NumericalEarthBreezeExt = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
@test !isnothing(NumericalEarthBreezeExt)

# Tiny coupled Breeze + variably saturated SlabLand on the atmosphere's grid for CI. Verifies the end-to-end wiring
# (interface ↔ hydrology ↔ energy), then runs short enough to keep CI under a few seconds. With `land_optics` the
# land emits against Breeze's zero downwelling radiation.
function build_coupled_test_model(arch; M₀, T₀, land_optics = nothing)
    grid = RectilinearGrid(arch,
                           size = (8, 8), halo = (5, 5),
                           x = (-1kilometer, 1kilometer),
                           z = (0, 1kilometer),
                           topology = (Periodic, Flat, Bounded))

    θ₀ = 295.0
    atmosphere = atmosphere_simulation(grid; potential_temperature = θ₀)
    set!(atmosphere.model, θ = atmosphere.model.dynamics.reference_state.surface_potential_temperature, u = 2)

    hydrology = VariablySaturatedHydrology(eltype(grid);
        slab_depth = 1.0, porosity = 0.4,
        residual_liquid_fraction = 0.0,
        storage_height = 1000,
        retention_curve = VanGenuchtenRetention(inverse_air_entry_head = 1.0, pore_size_uniformity = 2.0),
        hydraulic_conductivity = VanGenuchtenConductivity(matching_point_conductivity = 1e-6, pore_size_uniformity = 2.0),
        deep_liquid_water_flux = NoDeepLiquidWaterFlux(),
        runoff = NoRunoff())
    energy = WaterCoupledEnergy(eltype(grid);
        dry_heat_capacity = 1e6,
        liquid_heat_capacity = 4186,
        reference_temperature = 273.15,
        deep_temperature = T₀,
        deep_time_scale = 12hours,
        advect_deep_liquid_energy = true,
        advect_surface_liquid_energy = false)
    land = SlabLand(grid; hydrology, energy)
    set!(land; T = T₀, M = M₀)

    # `BulkTemperature()` on the temperature side: Tᵍʳⁿᵈ = Tˡᵃ, and the χ-interpolation in the humidity formulation
    # collapses to Tᵉ = Tˡᵃ.
    specific_humidity = DryLayerHumidity(;
        dry_layer_depth = StorageBasedDryLayerDepth(
            maximum_dry_layer_depth = 0.05,
            dry_layer_onset_saturation = 0.5,
            dry_layer_exponent = 2.0),
        vapor_exchange = DryLayerVaporPistonVelocity(
            minimum_dry_layer_depth = 1e-4,
            molecular_diffusivity = 2.5e-5,
            tortuosity = PowerLawTortuosity()))

    interface_state = (temperature = BulkTemperature(), specific_humidity)
    interfaces = (; atmosphere_land = (; interface_state, radiative_properties = land_optics))

    return EarthSystemModel((; atmosphere, land); interfaces)
end

@testset "Breeze + DryLayerHumidity wiring" begin
    for arch in test_architectures
        A = typeof(arch)

        @testset "Coupled construction and time stepping on $A" begin
            model = build_coupled_test_model(arch; M₀ = 200.0, T₀ = 295.0)

            @test model isa EarthSystemModel
            @test model.components.atmosphere isa Simulation
            @test model.components.atmosphere.model isa Breeze.AtmosphereModel
            @test model.components.land isa SlabLand
            @test model.components.land.hydrology isa VariablySaturatedHydrology
            @test model.components.land.energy isa WaterCoupledEnergy

            simulation = Simulation(model; Δt = 0.2, stop_iteration = 10)
            run!(simulation)

            @test model.clock.iteration == 10
            @test model.clock.time > 0

            # End-to-end: turbulent fluxes are nonzero, no NaNs anywhere.
            land = model.components.land
            T₁ = Array(interior(land.temperature))
            M₁ = Array(interior(land.water_storage))
            Jv = Array(interior(land.fluxes.vapor_flux))
            @test !any(isnan, T₁)
            @test !any(isnan, M₁)
            @test !any(isnan, Jv)
            # Atmosphere is initialized warm and unsaturated, so we expect evaporation upward: Jᵛ ≥ 0 everywhere.
            @test all(Jv .>= 0)
            # Some cell actually evaporates.
            @test maximum(Jv) > 0
        end

        @testset "Drydown reduces M on $A" begin
            model = build_coupled_test_model(arch; M₀ = 200.0, T₀ = 295.0)
            land  = model.components.land

            M₀ = Array(interior(land.water_storage))
            simulation = Simulation(model; Δt = 0.2, stop_iteration = 100)
            run!(simulation)
            M₁ = Array(interior(land.water_storage))

            # Even with a tiny number of steps, dry-down should drop M.
            @test all(M₁ .<= M₀)
            @test mean(M₁) < mean(M₀)
        end

        @testset "Radiation adds to surface_energy_flux, not overwritten, on $A" begin
            # The radiative flux is added to the turbulent `surface_energy_flux` that `WaterCoupledEnergy` reads,
            # rather than either one overwriting the other.
            land_optics = SurfaceRadiationProperties(0.2, 0.95)
            model_with_radiation = build_coupled_test_model(arch; M₀ = 200.0, T₀ = 295.0, land_optics)
            update_state!(model_with_radiation)
            surface_energy_with_radiation = Array(interior(model_with_radiation.components.land.fluxes.surface_energy_flux))[:, :, 1]

            # Net upward radiative flux of the land.
            outputs = model_with_radiation.interfaces.atmosphere_land.state
            ΣQʳᵃᵈ = Array(interior(outputs.upwelling_longwave))[:, :, 1] .+
                    Array(interior(outputs.absorbed_longwave))[:, :, 1] .+
                    Array(interior(outputs.transmitted_shortwave))[:, :, 1]

            model_without_radiation = build_coupled_test_model(arch; M₀ = 200.0, T₀ = 295.0)
            update_state!(model_without_radiation)
            surface_energy_without_radiation = Array(interior(model_without_radiation.components.land.fluxes.surface_energy_flux))[:, :, 1]

            @test maximum(abs, ΣQʳᵃᵈ) > 0   # radiation contributes a nonzero flux
            # ... which actually changed the surface energy flux (not dropped):
            @test surface_energy_with_radiation != surface_energy_without_radiation
            @test surface_energy_with_radiation ≈ surface_energy_without_radiation .+ ΣQʳᵃᵈ
        end
    end
end
