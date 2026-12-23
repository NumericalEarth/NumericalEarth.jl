include("runtests_setup.jl")

using Oceananigans
using Oceananigans: set!, interior, CenterField
using Oceananigans.TimeSteppers: update_state!, time_step!
using NumericalEarth.EarthSystemModels.InterfaceComputations:
    CanopyInterface, CanopyConductanceHumidity, CriticalSaturation, AbsorbedPhotosyntheticallyActiveRadiation,
    SoilConductiveFlux,
    SimilarityTheoryFluxes, atmosphere_land_stability_functions,
    saturation_specific_humidity, AtmosphericThermodynamics
using NumericalEarth.Atmospheres: AtmosphereThermodynamicsParameters

tiled_canopy(FT) = CanopyInterface(FT;
    soil_humidity = bare_soil_humidity(FT),
    canopy_humidity = CanopyConductanceHumidity(FT; leaf_area_index = 3.0, moisture_stress = CriticalSaturation(0.5),
                                                absorbed_par = AbsorbedPhotosyntheticallyActiveRadiation(FT)),
    ground_heat_flux = SoilConductiveFlux(1.5, 0.05))

land_roughness(ℓᵐ, ℓˢ) = SimilarityTheoryFluxes(Float64; stability_functions = atmosphere_land_stability_functions(Float64),
    momentum_roughness_length = ℓᵐ, temperature_roughness_length = ℓˢ, water_vapor_roughness_length = ℓˢ)

tiled_canopy_model(arch, FT = Float64; cover_fraction, wind = 3.0, interface_kw...) =
    tiled_land_model(arch, FT; vegetated = tiled_canopy(FT), cover_fraction, wind, interface_kw = (; interface_kw...))

# The outputs of one tile of a tiled model: the same components coupled by that tile's formulation alone.
function tile_outputs(model, tile; wind = 3.0)
    _, atmosphere, land, _ = coupled_land_components(architecture(model); wind)
    update_state!(land)
    formulation = getproperty(land_interface(model).formulation, tile)
    return land_outputs(EarthSystemModel((; atmosphere, land); interfaces = (; atmosphere_land = formulation)))
end

@testset "Tiled surface-layer diagnostics" begin
    for arch in test_architectures
        grid, _, _, _ = coupled_land_components(arch)
        cover_fraction = Field{Center, Center, Nothing}(grid)
        set!(cover_fraction, 0.6)
        model = tiled_canopy_model(arch; cover_fraction)

        for include_subgrid_velocities in (false, true), height in (identity, AboveDisplacement)
            heights = (; velocity_height = height(2), temperature_height = height(5),
                         specific_humidity_height = height(5), include_subgrid_velocities)
            diagnostics = (surface_layer_diagnostics(model; heights...),
                           surface_layer_diagnostics(model; tile = :vegetated, heights...),
                           surface_layer_diagnostics(model; tile = :bare, heights...))
            for f in (0.0, 0.6, 1.0)
                set!(cover_fraction, f)
                for name in keys(diagnostics[1])
                    blended, vegetated, bare = (Array(interior(compute!(Field(d[name])))) for d in diagnostics)
                    @test blended ≈ f .* vegetated .+ (1 - f) .* bare
                end
            end
        end
    end
end

@testset "Zero-area tiles do not contaminate surface-layer diagnostics" begin
    for arch in test_architectures, f in (0.0, 1.0)
        rough, smooth = land_roughness(3.0, 3.0), land_roughness(0.01, 0.001)
        model = tiled_canopy_model(arch; cover_fraction = f,
                                 vegetated_fluxes = f == 0 ? rough : smooth,
                                 bare_fluxes = f == 0 ? smooth : rough)
        active = f == 0 ? :bare : :vegetated
        absent = f == 0 ? :vegetated : :bare
        for include_subgrid_velocities in (false, true)
            heights = (; velocity_height = 2, temperature_height = 2, specific_humidity_height = 2, include_subgrid_velocities)
            blended = surface_layer_diagnostics(model; heights...)
            expected = surface_layer_diagnostics(model; tile = active, heights...)
            undefined = surface_layer_diagnostics(model; tile = absent, heights...)
            @test isnan(scalar(compute!(Field(undefined.T))))
            for name in keys(blended)
                @test scalar(compute!(Field(blended[name]))) == scalar(compute!(Field(expected[name])))
            end
        end
    end
end

@testset "TiledLandInterface" begin
    flux_names = (:sensible_heat, :latent_heat, :water_vapor, :x_wind_stress, :y_wind_stress)
    for arch in test_architectures
        f, Λ = 0.6, 1.5 / 0.05
        model = tiled_canopy_model(arch; cover_fraction = f)
        land  = model.components.land
        T = tiled = land_outputs(model)
        veg, bare = tile_outputs(model, :vegetated), tile_outputs(model, :bare)
        @test all(isfinite, scalar.((tiled.sensible_heat, tiled.latent_heat, T.ground_heat_flux, T.effective_temperature)))
        @test 285 < scalar(T.interface_temperature) < 320
        # Radiation is internalized per tile, so the slab receives only the conduction.
        @test scalar(land.fluxes.surface_energy_flux) ≈ -scalar(T.ground_heat_flux) atol = 1e-10

        for name in flux_names
            @test scalar(tiled[name]) ≈ f * scalar(veg[name]) + (1 - f) * scalar(bare[name]) rtol = 1e-12
        end
        Tᵇ = scalar(bare.interface_temperature)
        blend(name, bare_value) = f * scalar(veg[name]) + (1 - f) * bare_value
        @test scalar(T.interface_temperature) ≈ blend(:interface_temperature, Tᵇ) rtol = 1e-12
        @test scalar(T.ground_temperature) ≈ blend(:ground_temperature, Tᵇ) rtol = 1e-12
        @test scalar(T.ground_heat_flux) ≈ blend(:ground_heat_flux, Λ * (Tᵇ - scalar(land.temperature))) rtol = 1e-12
        @test scalar(T.ground_latent_heat) ≈ blend(:ground_latent_heat, scalar(bare.latent_heat)) rtol = 1e-12
        @test scalar(T.canopy_latent_heat) == scalar(veg.canopy_latent_heat)
        @test scalar(T.canopy_temperature) == scalar(veg.canopy_temperature)
        σ = model.exchanger.values.atmosphere.stefan_boltzmann_constant
        ϵ = land_interface(model).formulation.bare.radiative_properties.emissivity
        ℐꜜˡʷ = 350.0
        @test σ * scalar(T.effective_temperature)^4 ≈
              f * σ * scalar(veg.effective_temperature)^4 + (1 - f) * (ϵ * σ * Tᵇ^4 + (1 - ϵ) * ℐꜜˡʷ) rtol = 1e-12
        @test scalar(T.effective_albedo) ≈ blend(:effective_albedo, land_interface(model).formulation.bare.radiative_properties.albedo)

        @test scalar(veg.ground_temperature) < scalar(veg.canopy_temperature)
        @test scalar(veg.canopy_latent_heat) > scalar(veg.ground_latent_heat)
        @test scalar(veg.ground_latent_heat) < scalar(bare.latent_heat)

        # Each tile's profile states are kept.
        @test scalar(T.vegetated_friction_velocity) == scalar(veg.friction_velocity)
        @test scalar(T.bare_interface_temperature) == Tᵇ

        # Endpoints reduce bit-for-bit to one tile, and f = 1 to a standalone CanopyInterface.
        m1, m0 = tiled_canopy_model(arch; cover_fraction = 1.0), tiled_canopy_model(arch; cover_fraction = 0.0)
        t1, t0 = land_outputs(m1), land_outputs(m0)
        veg1, bare0 = tile_outputs(m1, :vegetated), tile_outputs(m0, :bare)
        for name in flux_names
            @test scalar(t1[name]) == scalar(veg1[name])
            @test scalar(t0[name]) == scalar(bare0[name])
        end
        @test scalar(t1.ground_heat_flux) == scalar(veg1.ground_heat_flux)
        @test scalar(t0.ground_temperature) == scalar(bare0.interface_temperature)
        @test scalar(m0.components.land.fluxes.surface_energy_flux) ≈
              -Λ * (scalar(bare0.interface_temperature) - scalar(m0.components.land.temperature)) atol = 1e-10

        s = land_outputs(coupled_land_model(arch; interface_state = tiled_canopy(Float64)))
        @test scalar(t1.sensible_heat) == scalar(s.sensible_heat)
        @test scalar(t1.latent_heat) == scalar(s.latent_heat)
        @test scalar(t1.ground_heat_flux) == scalar(s.ground_heat_flux)

        rough = tiled_canopy_model(arch; cover_fraction = 0.5, wind = 6.0,
                                 vegetated_fluxes = land_roughness(1.0, 0.1), bare_fluxes = land_roughness(1e-3, 1e-4))
        @test scalar(land_outputs(rough).vegetated_friction_velocity) > scalar(land_outputs(rough).bare_friction_velocity)

        cover_field = CenterField(land.grid)
        set!(cover_field, f)
        tf = land_outputs(tiled_canopy_model(arch; cover_fraction = cover_field))
        @test scalar(tf.sensible_heat) ≈ scalar(tiled.sensible_heat) rtol = 1e-12
        @test scalar(tf.latent_heat) ≈ scalar(tiled.latent_heat) rtol = 1e-12

        M₀ = scalar(land.water_storage)
        for _ in 1:20
            time_step!(model, 600.0)
        end
        @test scalar(land.water_storage) < M₀
        @test all(isfinite, scalar.((tiled.sensible_heat, tiled.latent_heat, land.temperature)))
    end

    for FT in (Float32, Float64)
        model = tiled_canopy_model(CPU(), FT; cover_fraction = FT(0.5))
        𝒬ᵀ = scalar(land_outputs(model).sensible_heat)
        @test 𝒬ᵀ isa FT && isfinite(𝒬ᵀ)
    end
end

@testset "Bare tile evaporates through the wet soil resistance" begin
    for arch in test_architectures
        air_temperature, air_specific_humidity, pressure = 305.0, 0.008, 101325.0
        resistance = ExponentialSoilResistance(Float64)
        canopy = CanopyInterface(Float64; soil_humidity = bare_soil_humidity(Float64; wet_soil_resistance = resistance))
        bare_tile_model(; interface_kw...) =
            tiled_land_model(arch; vegetated = canopy, cover_fraction = 0.0, water = 100.0,
                             air_temperature, air_specific_humidity, pressure, interface_kw = (; interface_kw...))
        # With no vegetated cover the blended fluxes are the bare tile's.
        model = bare_tile_model()
        bare  = land_outputs(model)

        # Above the dry-layer onset the vapor leaves the saturated skin through rˢᵒⁱ = exp(a - b 𝒮).
        ℂ = AtmosphereThermodynamicsParameters(Float64)
        ρᵃᵗ = AtmosphericThermodynamics.air_density(ℂ, air_temperature, pressure, air_specific_humidity)
        qᵛ⁺ = saturation_specific_humidity(ℂ, scalar(bare.bare_interface_temperature), pressure, canopy.soil_humidity.phase)
        rˢᵒⁱ = exp(resistance.intercept - resistance.slope * scalar(model.components.land.saturation))
        @test scalar(bare.water_vapor) ≈ ρᵃᵗ / rˢᵒⁱ * (qᵛ⁺ - scalar(bare.bare_interface_specific_humidity)) rtol = 1e-2

        unresisted = bare_tile_model(bare = (temperature = EnergyBalanceTemperature(canopy.ground_heat_flux),
                                             specific_humidity = bare_soil_humidity(Float64)))
        @test scalar(bare.water_vapor) < scalar(land_outputs(unresisted).water_vapor)
    end
end

@testset "Bare tile soil resistance: drier soil evaporates less, dew is unresisted" begin
    for arch in test_architectures
        resisted   = CanopyInterface(Float64; soil_humidity = bare_soil_humidity(Float64; wet_soil_resistance = ExponentialSoilResistance(Float64)))
        unresisted = CanopyInterface(Float64; soil_humidity = bare_soil_humidity(Float64))
        bare_vapor_flux(canopy; kw...) =
            scalar(land_outputs(tiled_land_model(arch; vegetated = canopy, cover_fraction = 0.0, kw...)).water_vapor)

        # Saturations 0.9 to 0.1 of a 150 kg m⁻² bucket, across the dry-layer onset at 0.5.
        evaporation = [bare_vapor_flux(resisted; water) for water in (135.0, 90.0, 75.0, 60.0, 45.0, 15.0)]
        @test all(evaporation .> 0)
        @test issorted(evaporation, rev = true)

        # A clear night under nearly saturated air: vapor condenses on the cold skin.
        ℂ = AtmosphereThermodynamicsParameters(Float64)
        night = (; shortwave = 0.0, longwave = 260.0, air_temperature = 285.0, land_temperature = 282.0, wind = 2.0, water = 75.0,
                   air_specific_humidity = 0.97 * saturation_specific_humidity(ℂ, 285.0, 101325.0, AtmosphericThermodynamics.Liquid()))
        dew = bare_vapor_flux(resisted; night...)
        @test dew < 0
        @test dew ≈ bare_vapor_flux(unresisted; night...)
    end
end
