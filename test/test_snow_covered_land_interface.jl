include("runtests_setup.jl")

using Oceananigans
using Oceananigans: set!, prognostic_state, restore_prognostic_state!
using Oceananigans.TimeSteppers: time_step!, update_state!
using NumericalEarth.EarthSystemModels: step_interface!, thermodynamics_parameters, AtmosphericThermodynamics
using NumericalEarth.EarthSystemModels.InterfaceComputations: SoilSkinTemperature, SimilarityTheoryFluxes, atmosphere_land_stability_functions,
    CanopyInterface, CanopyConductanceHumidity, CriticalSaturation,
    AbsorbedPhotosyntheticallyActiveRadiation, SoilConductiveFlux, PlantAvailableWaterStress, saturation_specific_humidity,
    snowpack_update
using NumericalEarth.Lands: VariablySaturatedHydrology, VanGenuchtenRetention, VanGenuchtenConductivity

soil_hydrology(FT) = VariablySaturatedHydrology(FT;
    slab_depth = 1.0, porosity = 0.4, storage_height = 0.1,
    retention_curve = VanGenuchtenRetention(FT; inverse_air_entry_head = 2.0, pore_size_uniformity = 1.5),
    hydraulic_conductivity = VanGenuchtenConductivity(FT; matching_point_conductivity = 1e-6, pore_size_uniformity = 1.5))

snow_test_components(arch; water = 300.0, kw...) =
    coupled_land_components(arch, Float64; hydrology = soil_hydrology(Float64), water, kw...)

# `state` is the interface state formulation of the snow-free ground, or with a `cover_fraction` of its vegetated tile.
function snow_model(arch; state = nothing, cover_fraction = nothing, snowpack = Snowpack(Float64), kw...)
    grid, atmosphere, land, radiation = snow_test_components(arch; kw...)
    snow_free = !isnothing(cover_fraction) ? TiledLandInterface(grid, atmosphere, land; vegetated = state, cover_fraction) :
                isnothing(state) ? atmosphere_land_interface(grid, atmosphere, land) :
                                   atmosphere_land_interface(grid, atmosphere, land; state)
    interface = SnowCoveredLandInterface(grid, atmosphere, land; snow_free, snowpack)
    model = AtmosphereLandModel(atmosphere, land; radiation, atmosphere_land_interface = interface)
    update_state!(model.land)
    update_state!(model)
    return model
end

function snow_free_model(arch; kw...)
    _, atmosphere, land, radiation = snow_test_components(arch; kw...)
    model = AtmosphereLandModel(atmosphere, land; radiation)
    update_state!(model.land)
    update_state!(model)
    return model
end

canopy(; moisture_stress = CriticalSaturation(0.5), capacity_per_leaf_area = nothing) =
    CanopyInterface(Float64; capacity_per_leaf_area, soil_humidity = bare_soil_humidity(Float64),
                    canopy_humidity = CanopyConductanceHumidity(Float64; leaf_area_index = 3.0, moisture_stress,
                                                                absorbed_par = AbsorbedPhotosyntheticallyActiveRadiation(Float64)),
                    ground_heat_flux = SoilConductiveFlux(1.5, 0.05))

set_snow!(model, Mˢⁿ, Tˢⁿ; tiles...) = set!(model; atmosphere_land_interface = (; Mˢⁿ, Tˢⁿ, tiles...))

snow_state(model) = model.interfaces.atmosphere_land_interface.state
snow_mass(model) = scalar(snow_state(model).snow_water_storage)

function snow_enthalpy(model)
    snowpack = model.interfaces.atmosphere_land_interface.snowpack
    Tˢⁿ = scalar(snow_state(model).snow_temperature)
    return snow_mass(model) * (snowpack.ice_heat_capacity * (Tˢⁿ - snowpack.freezing_temperature) - snowpack.latent_heat_of_fusion)
end

soil_heat_capacity(land) = land.energy.dry_heat_capacity + land.energy.liquid_heat_capacity * scalar(land.water_storage)

# One coupled step of the interface and the land, leaving the step-mean fluxes in the interface state.
function step_interface_and_land!(model, Δt)
    step_interface!(model, Δt)
    time_step!(model.land, Δt)
    return nothing
end

@testset "Precipitation whose phase the atmosphere does not resolve is split by the temperature ramp" begin
    for arch in test_architectures, (air_temperature, snowfall_fraction) in ((272.0, 1.0), (274.15, 0.5), (276.0, 0.0))
        model = snow_model(arch; air_temperature, rain = 1e-3, lumped_precipitation = true)
        @test scalar(snow_state(model).snowfall) ≈ snowfall_fraction * 1e-3
        @test scalar(snow_state(model).rain) ≈ (1 - snowfall_fraction) * 1e-3
    end
end

@testset "A sharp rain-snow threshold snows at the threshold" begin
    for arch in test_architectures
        phase_partition = LinearRainSnowRamp(Float64; all_snow_temperature = 274.0, all_rain_temperature = 274.0)
        model = snow_model(arch; snowpack = Snowpack(Float64; phase_partition), air_temperature = 274.0, rain = 1e-3,
                           lumped_precipitation = true)
        @test scalar(snow_state(model).snowfall) ≈ 1e-3
    end
end

@testset "Rain and snowfall resolved by the atmosphere are kept" begin
    for arch in test_architectures, air_temperature in (268.0, 278.0)
        model = snow_model(arch; air_temperature, rain = 1e-3, snowfall = 2e-3)
        @test scalar(snow_state(model).rain) ≈ 1e-3
        @test scalar(snow_state(model).snowfall) ≈ 2e-3
    end
end

@testset "A land without a snow layer takes the snowfall as water" begin
    for arch in test_architectures
        model = snow_free_model(arch; rain = 1e-4, snowfall = 2e-4)
        @test scalar(model.land.fluxes.liquid_water_precipitation_flux) ≈ 3e-4
    end
end

@testset "Snow-free ground exchanges as if there were no snow layer" begin
    for arch in test_architectures
        kw = (; air_temperature = 285.0, land_temperature = 280.0, rain = 1e-4)
        snowy, bare = snow_model(arch; kw...), snow_free_model(arch; kw...)
        for model in (snowy, bare), _ in 1:3
            time_step!(model, 60.0)
        end
        @test scalar(snowy.land.temperature) ≈ scalar(bare.land.temperature)
        @test scalar(snowy.land.water_storage) ≈ scalar(bare.land.water_storage)
        @test snow_mass(snowy) == 0
    end
end

@testset "The snow tile is saturated over ice at the snow temperature, with the snow albedo and emissivity" begin
    for arch in test_architectures
        model = snow_model(arch; air_temperature = 268.0, land_temperature = 280.0)
        interface = model.interfaces.atmosphere_land_interface
        set_snow!(model, 2.5, 265)
        ℂᵃᵗ = thermodynamics_parameters(model.atmosphere)
        σ = model.radiation.stefan_boltzmann_constant
        upwelling_longwave(ϵ, T) = ϵ * σ * T^4 + (1 - ϵ) * 350
        @test scalar(interface.state.snow_cover_fraction) ≈ 0.5
        @test scalar(interface.snow.state.temperature) ≈ 265
        @test scalar(interface.snow.state.specific_humidity) ≈ saturation_specific_humidity(ℂᵃᵗ, 265.0, 101325.0, AtmosphericThermodynamics.Ice())
        @test scalar(interface.state.temperature) ≈ (265 + 280) / 2
        @test scalar(interface.state.effective_albedo) ≈ (0.8 + 0.2) / 2
        @test σ * scalar(interface.state.effective)^4 ≈ (upwelling_longwave(0.97, 265) + upwelling_longwave(0.95, 280)) / 2
    end
end

@testset "Snow sublimates with the latent heat of sublimation" begin
    for arch in test_architectures
        model = snow_model(arch; air_temperature = 268.0, air_specific_humidity = 0.001, land_temperature = 270.0)
        snow_fluxes = model.interfaces.atmosphere_land_interface.snow.fluxes
        set_snow!(model, 20, 265)
        ℒⁱ = AtmosphericThermodynamics.latent_heat_sublim(thermodynamics_parameters(model.atmosphere), 268.0)
        @test scalar(snow_fluxes.latent_heat) ≈ ℒⁱ * scalar(snow_fluxes.water_vapor)
    end
end

@testset "Snowfall and sublimation exchange mass at the snow temperature" begin
    _, Tˢⁿ = snowpack_update(Snowpack(Float64), 20.0, 250.0, 250.0, 1e-3, 0.0, 1e-4, 0.0, 0.0, 0.0, nothing, 600.0)
    @test Tˢⁿ ≈ 250
end

@testset "Thin snow conducts to the land no faster than the land's surface conductance" begin
    snowpack, Λᵍʳⁿᵈ, Mˢⁿ = Snowpack(Float64), 30.0, 0.01
    𝒬ˢᵒⁱ = snowpack_update(snowpack, Mˢⁿ, 260.0, 270.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, Λᵍʳⁿᵈ, 1.0)[5]
    fˢⁿ = sqrt(Mˢⁿ / snowpack.critical_water_storage)
    @test 0 < 𝒬ˢᵒⁱ < fˢⁿ * Λᵍʳⁿᵈ * (270 - 260)
end

@testset "Thin snow cools toward the air without overshooting it over a long step" begin
    for arch in test_architectures
        snowpack = Snowpack(Float64; critical_water_storage = 100, density = 100, thermal_conductivity = 0.05)
        model = snow_model(arch; snowpack, air_temperature = 250.0, air_specific_humidity = 0.0005, land_temperature = 270.0,
                           shortwave = 0.0, longwave = 221.5)
        set_snow!(model, 1, 265)
        step_interface!(model, 3 * 3600.0)
        @test 250 < scalar(snow_state(model).snow_temperature) < 265
    end
end

@testset "Snow over a massless skin exchanges at the snow temperature" begin
    for arch in test_architectures
        state = (temperature = SoilSkinTemperature(1.5, 0.05), specific_humidity = bare_soil_humidity(Float64))
        model = snow_model(arch; state, air_temperature = 285.0, land_temperature = 275.0, shortwave = 800.0)
        interface = model.interfaces.atmosphere_land_interface
        set_snow!(model, 20, 272)
        @test scalar(interface.snow.state.temperature) == 272
        @test scalar(interface.snow_free.state.temperature) > 275
        time_step!(model, 600.0)
        @test scalar(interface.snow.state.temperature) <= interface.snowpack.freezing_temperature
    end
end

@testset "Snow without a canopy takes its own roughness" begin
    for arch in test_architectures
        grid, atmosphere, land, radiation = snow_test_components(arch; air_temperature = 268.0, land_temperature = 268.0)
        snow_fluxes = SimilarityTheoryFluxes(Float64; stability_functions = atmosphere_land_stability_functions(Float64),
                                             momentum_roughness_length = 1e-3, temperature_roughness_length = 1e-4,
                                             water_vapor_roughness_length = 1e-4)
        interface = SnowCoveredLandInterface(grid, atmosphere, land; snow_fluxes)
        model = AtmosphereLandModel(atmosphere, land; radiation, atmosphere_land_interface = interface)
        set_snow!(model, 20, 268)
        @test scalar(interface.snow.fluxes.friction_velocity) < scalar(interface.snow_free.fluxes.friction_velocity)
    end
end

@testset "Rain freezes in cold snow" begin
    for arch in test_architectures
        model = snow_model(arch; air_temperature = 260.0, air_specific_humidity = 0.001, land_temperature = 265.0, rain = 1e-4)
        set_snow!(model, 20, 260)
        step_interface!(model, 60.0)
        @test scalar(snow_state(model).throughfall) == 0
        @test snow_mass(model) - 20 ≈ 60 * (1e-4 - scalar(snow_state(model).snow_vapor_flux))
    end
end

@testset "Snow exchanges vapor in place of the soil it covers" begin
    for arch in test_architectures
        model = snow_model(arch; air_temperature = 268.0, land_temperature = 268.0)
        set_snow!(model, 20, 268)
        step_interface!(model, 60.0)
        @test scalar(snow_state(model).snow_vapor_flux) != 0
        @test snow_mass(model) - 20 ≈ -60 * scalar(snow_state(model).snow_vapor_flux)
        @test scalar(model.land.fluxes.vapor_flux) == 0
    end
end

# Accumulation in cold air with snowfall and rain, then melt in warm air to bare ground. Snowfall and sublimation
# carry the snow's enthalpy, the rain reaches the snow at the freezing temperature, and the land takes in the melt
# from the freezing temperature.
@testset "The snow layer and the land conserve water and energy" begin
    for arch in test_architectures,
        surface in ((;), (; state = canopy(), cover_fraction = 0.6)),
        kw in ((; air_temperature = 268.0, land_temperature = 270.0, rain = 1e-4, snowfall = 1e-3, snow = 0.0, steps = 50),
               (; air_temperature = 285.0, land_temperature = 280.0, rain = nothing, snowfall = nothing, snow = 0.2, steps = 400))

        model = snow_model(arch; surface..., kw.air_temperature, kw.land_temperature, kw.rain, kw.snowfall)
        land, interface = model.land, model.interfaces.atmosphere_land_interface
        state, snowpack = interface.state, interface.snowpack
        Tᶠ, ℒᶠ = snowpack.freezing_temperature, snowpack.latent_heat_of_fusion
        eⁱ(T) = snowpack.ice_heat_capacity * (T - Tᶠ) - ℒᶠ
        set_snow!(model, kw.snow, 270)
        Δt = 60.0

        for _ in 1:kw.steps
            water, enthalpy = scalar(land.water_storage) + snow_mass(model), snow_enthalpy(model)
            Tˡᵃ, Tˢⁿ = scalar(land.temperature), scalar(state.snow_temperature)
            𝒬 = scalar(state.soil_energy_flux) + scalar(state.snow_energy_flux)
            step_interface_and_land!(model, Δt)
            P = scalar(state.rain) + scalar(state.snowfall)
            Jˢᵘᵇ  = scalar(interface.fluxes.water_vapor) - scalar(state.soil_vapor_flux)
            Jᵐᵉˡᵗ = scalar(state.throughfall) - (1 - scalar(state.snow_cover_fraction)) * scalar(state.rain)
            Eˡᵃ = soil_heat_capacity(land) * (scalar(land.temperature) - Tˡᵃ) + land.energy.liquid_heat_capacity * (Tˡᵃ - Tᶠ) * Δt * Jᵐᵉˡᵗ

            @test scalar(land.water_storage) + snow_mass(model) - water ≈ Δt * (P - scalar(interface.fluxes.water_vapor)) atol = 1e-10
            @test Eˡᵃ + snow_enthalpy(model) - enthalpy ≈
                  Δt * ((scalar(state.snowfall) - Jˢᵘᵇ) * eⁱ(Tˢⁿ) + ℒᶠ * (scalar(state.snow_vapor_flux) - Jˢᵘᵇ) - 𝒬) rtol = 1e-8
            update_state!(model)
        end

        @test (snow_mass(model) == 0) == (kw.snow > 0)
        @test scalar(state.snow_temperature) <= interface.snowpack.freezing_temperature
    end
end

# Snow of mass M and temperature T under snowfall Pˢⁿ, rain Pʳⁿ, vapor flux Jᵛ and energy flux 𝒬ˢⁿ, over land at Tˡᵃ
step_snow(snowpack, M, T; Tˡᵃ = 270.0, Pˢⁿ = 1e-4, Pʳⁿ = 1e-5, Jᵛ = 1e-5, 𝒬ˢⁿ = -100.0, Σgˢⁿ = 10.0, 𝒬 = 5.0, Λᵍʳⁿᵈ = 30.0, Δt = 600.0) =
    snowpack_update(snowpack, M, T, Tˡᵃ, Pˢⁿ, Pʳⁿ, Jᵛ, 𝒬ˢⁿ, Σgˢⁿ, 𝒬, Λᵍʳⁿᵈ, Δt)

@testset "Limiting the snow that warms and cools conserves water and energy" begin
    Δt, Tˡᵃ, Pˢⁿ, Pʳⁿ, Jᵛ, 𝒬 = 600.0, 270.0, 1e-4, 1e-5, 1e-5, 5.0
    for active_water_storage in (Inf, 100.0), M in (0.0, 0.5, 99.99, 5000.0), T in (250.0, 273.0), 𝒬ˢⁿ in (-2000.0, -100.0, 100.0)
        snowpack = Snowpack(Float64; active_water_storage)
        Tᶠ, ℒᶠ = snowpack.freezing_temperature, snowpack.latent_heat_of_fusion
        enthalpy(M, T) = snowpack.ice_heat_capacity * min(M, active_water_storage) * (T - Tᶠ) - ℒᶠ * M
        M⁺, T⁺, Jᵐᵉˡᵗ, Jˢᵘᵇ, 𝒬ˢᵒⁱ = step_snow(snowpack, M, T; 𝒬ˢⁿ)

        @test M⁺ ≈ M + Δt * (Pˢⁿ + Pʳⁿ - Jˢᵘᵇ - Jᵐᵉˡᵗ) atol = 1e-10
        @test enthalpy(M⁺, T⁺) - enthalpy(M + Δt * (Pˢⁿ - Jˢᵘᵇ), T) ≈
              Δt * (ℒᶠ * (Jᵛ - Jˢᵘᵇ) - 𝒬ˢⁿ + 𝒬ˢᵒⁱ - 𝒬 - snowpack.liquid_heat_capacity * (Tˡᵃ - Tᶠ) * Jᵐᵉˡᵗ) atol = 1e-3
        @test T⁺ <= Tᶠ
    end
end

@testset "Only snow deeper than the active mass warms faster" begin
    whole, limited = Snowpack(Float64), Snowpack(Float64; active_water_storage = 100)
    warming(snowpack) = step_snow(snowpack, 5000.0, 250.0)[2] - 250
    # 5000 / 100 = 50, reduced by the heat the warmer layer loses within the step
    @test 45 < warming(limited) / warming(whole) < 50
    @test step_snow(limited, 50.0, 250.0) === step_snow(whole, 50.0, 250.0)
end

@testset "A water deficit passes to the land instead of a negative snow mass" begin
    snowpack = Snowpack(Float64)
    # A trace of snow that sublimates in the step, under a throughfall that rounds below zero
    rain = -2.251e-16
    M⁺, _, Jᵐᵉˡᵗ, _ = result = step_snow(snowpack, 2.45756e-9, 273.15; Pˢⁿ = 3.564e-12, Pʳⁿ = rain, Jᵛ = 8.456e-11,
                                            𝒬ˢⁿ = 8.948e-4, Σgˢⁿ = 3.542e-4, Δt = 120.0)
    @test M⁺ == 0
    @test Jᵐᵉˡᵗ ≈ rain
    @test all(isfinite, result)
end

@testset "Snow under a canopy takes the ground fluxes and leaves the transpiration to the soil" begin
    for arch in test_architectures
        model = snow_model(arch; state = canopy(), air_temperature = 272.0, air_specific_humidity = 0.001, land_temperature = 272.0)
        interface = model.interfaces.atmosphere_land_interface
        set_snow!(model, 20, 270)
        step_interface!(model, 60.0)
        @test scalar(interface.state.snow_vapor_flux) ≈ scalar(interface.snow.state.ground_vapor_flux)
        @test scalar(model.land.fluxes.vapor_flux) ≈ scalar(interface.snow.state.transpiration)
        @test snow_mass(model) - 20 ≈ -60 * scalar(interface.state.snow_vapor_flux)
    end
end

@testset "A canopy over snow transpires under the moisture stress of the soil" begin
    for arch in test_architectures
        transpiration = map((300.0, 30.0)) do water
            model = snow_model(arch; water, state = canopy(moisture_stress = PlantAvailableWaterStress(Float64)),
                               air_temperature = 272.0, air_specific_humidity = 0.001, land_temperature = 272.0)
            set_snow!(model, 20, 270)
            scalar(model.land.fluxes.vapor_flux)
        end
        @test 0 <= transpiration[2] < transpiration[1]
    end
end

# The snow cover grows from a half to the whole cell under tiles whose canopy water stores differ.
@testset "Canopy water follows the snow cover" begin
    for arch in test_architectures
        model = snow_model(arch; state = canopy(capacity_per_leaf_area = 0.1), air_temperature = 268.0,
                           land_temperature = 270.0, snowfall = 1e-3)
        land, interface = model.land, model.interfaces.atmosphere_land_interface
        set_snow!(model, 2.5, 268; snow_free = (; Mᶜⁿᵖʸ = 0.2), snow = (; Mᶜⁿᵖʸ = 0.05))
        Δt = 600.0

        function total_water()
            fˢⁿ = scalar(interface.state.snow_cover_fraction)
            canopy_water = fˢⁿ * scalar(interface.snow.state.canopy_water_storage) +
                           (1 - fˢⁿ) * scalar(interface.snow_free.state.canopy_water_storage)
            return scalar(land.water_storage) + snow_mass(model) + canopy_water
        end

        for _ in 1:20
            water = total_water()
            step_interface_and_land!(model, Δt)
            Jᵛ = scalar(interface.fluxes.water_vapor)
            update_state!(model)
            @test total_water() - water ≈ Δt * (1e-3 - Jᵛ) atol = 1e-10
        end
        @test scalar(interface.state.snow_cover_fraction) == 1
    end
end

@testset "Snow around a tiled interface takes the area-weighted fluxes of snow around each tile" begin
    skin = (temperature = EnergyBalanceTemperature(canopy().ground_heat_flux), specific_humidity = canopy().soil_humidity)
    fluxes = (:snow_energy_flux, :snow_vapor_flux, :snow_surface_conductance, :soil_energy_flux, :soil_vapor_flux)
    for arch in test_architectures
        weather = (; air_temperature = 272.0, air_specific_humidity = 0.001, land_temperature = 274.0)
        vegetated, bare = snow_model(arch; weather..., state = canopy()), snow_model(arch; weather..., state = skin)
        set_snow!(vegetated, 2.5, 268)
        set_snow!(bare, 2.5, 268)
        for f in (0.0, 0.6, 1.0)
            tiled = snow_model(arch; weather..., state = canopy(), cover_fraction = f)
            set_snow!(tiled, 2.5, 268)
            for name in fluxes
                tiled_flux, vegetated_flux, bare_flux = (scalar(getproperty(snow_state(m), name)) for m in (tiled, vegetated, bare))
                @test tiled_flux ≈ f * vegetated_flux + (1 - f) * bare_flux
            end
        end
    end
end

@testset "Snow around a tiled interface is stepped alike in the halo columns" begin
    for arch in test_architectures
        grid = LatitudeLongitudeGrid(arch; size = (4, 3, 1), longitude = (0, 360), latitude = (-10, 10), z = (-1, 0))
        model = snow_model(arch; grid, state = canopy(capacity_per_leaf_area = 0.1), cover_fraction = 0.6,
                           air_temperature = 268.0, land_temperature = 270.0, rain = 1e-4, snowfall = 1e-3)
        interface = model.interfaces.atmosphere_land_interface
        set_snow!(model, 2.5, 268; snow_free = (; vegetated = (; Mᶜⁿᵖʸ = 0.2)), snow = (; vegetated = (; Mᶜⁿᵖʸ = 0.05)))
        for _ in 1:5
            step_interface_and_land!(model, 60.0)
            update_state!(model)
        end
        Hx, Hy, _ = Oceananigans.halo_size(grid)
        for field in (interface.state.snow_water_storage, interface.state.snow_temperature, interface.fluxes.x_momentum,
                      interface.snow.vegetated.state.canopy_water_storage)
            columns = Array(parent(field))[Hx:Hx+size(grid, 1)+1, Hy:Hy+size(grid, 2)+1, 1]
            @test all(columns .≈ scalar(field))
        end
    end
end

@testset "The snow layer is checkpointed with the interface" begin
    for arch in test_architectures
        model, restored = snow_model(arch), snow_model(arch)
        set_snow!(model, 5, 268)
        restore_prognostic_state!(restored.interfaces, deepcopy(prognostic_state(model.interfaces)))
        @test snow_mass(restored) == 5
        @test scalar(snow_state(restored).snow_temperature) == 268
    end
end
