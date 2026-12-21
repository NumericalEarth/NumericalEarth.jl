include("runtests_setup.jl")

using Oceananigans
using Oceananigans: set!, prognostic_state, restore_prognostic_state!
using Oceananigans.TimeSteppers: time_step!, update_state!
using NumericalEarth.EarthSystemModels: step_interface!, thermodynamics_parameters, AtmosphericThermodynamics
using NumericalEarth.EarthSystemModels.InterfaceComputations: CanopyInterface, CanopyConductanceHumidity, CriticalSaturation,
    AbsorbedPhotosyntheticallyActiveRadiation, SoilConductiveFlux, PlantAvailableWaterStress, saturation_specific_humidity
using NumericalEarth.Lands: VariablySaturatedHydrology, VanGenuchtenRetention, VanGenuchtenConductivity

soil_hydrology(FT) = VariablySaturatedHydrology(FT;
    slab_depth = 1.0, porosity = 0.4, storage_height = 0.1,
    retention_curve = VanGenuchtenRetention(FT; inverse_air_entry_head = 2.0, pore_size_uniformity = 1.5),
    hydraulic_conductivity = VanGenuchtenConductivity(FT; matching_point_conductivity = 1e-6, pore_size_uniformity = 1.5))

snow_test_components(arch; water = 300.0, kw...) =
    coupled_land_components(arch, Float64; hydrology = soil_hydrology(Float64), water, kw...)

# `state` is the interface state formulation of the snow-free ground.
function snow_model(arch; state = nothing, kw...)
    grid, atmosphere, land, radiation = snow_test_components(arch; kw...)
    snow_free = isnothing(state) ? atmosphere_land_interface(grid, atmosphere, land) :
                                   atmosphere_land_interface(grid, atmosphere, land; state)
    interface = SnowCoveredLandInterface(grid, atmosphere, land; snow_free)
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

@testset "Precipitation is split by the temperature ramp" begin
    for arch in test_architectures, (air_temperature, snowfall_fraction) in ((272.0, 1.0), (274.15, 0.5), (276.0, 0.0))
        model = snow_model(arch; air_temperature, rain = 1e-3)
        @test scalar(snow_state(model).snowfall) ≈ snowfall_fraction * 1e-3
        @test scalar(snow_state(model).rain) ≈ (1 - snowfall_fraction) * 1e-3
    end
end

@testset "Refreezing rain heats the atmosphere" begin
    for arch in test_architectures
        kw = (; air_temperature = 270.0, land_temperature = 270.0, rain = 1e-3)
        snowy, bare = snow_model(arch; kw...), snow_free_model(arch; kw...)
        sensible_heat(model) = scalar(model.interfaces.atmosphere_land_interface.fluxes.sensible_heat)
        ℒᶠ = snowy.interfaces.atmosphere_land_interface.snowpack.latent_heat_of_fusion
        @test sensible_heat(snowy) - sensible_heat(bare) ≈ ℒᶠ * 1e-3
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

@testset "The snow tile is saturated over ice at the snow temperature, with the snow albedo" begin
    for arch in test_architectures
        model = snow_model(arch; air_temperature = 268.0, land_temperature = 280.0)
        interface = model.interfaces.atmosphere_land_interface
        set_snow!(model, 2.5, 265)
        ℂᵃᵗ = thermodynamics_parameters(model.atmosphere)
        @test scalar(interface.state.snow_cover_fraction) ≈ 0.5
        @test scalar(interface.snow.state.temperature) ≈ 265
        @test scalar(interface.snow.state.specific_humidity) ≈ saturation_specific_humidity(ℂᵃᵗ, 265.0, 101325.0, AtmosphericThermodynamics.Ice())
        @test scalar(interface.state.temperature) ≈ (265 + 280) / 2
        @test scalar(interface.state.effective_albedo) ≈ (0.8 + 0.2) / 2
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

# Accumulation in cold air with precipitation, then melt in warm air to bare ground.
@testset "The snow layer and the land conserve water and energy" begin
    for arch in test_architectures,
        kw in ((; air_temperature = 268.0, land_temperature = 270.0, rain = 1e-3, snow = 0.0, steps = 50),
               (; air_temperature = 285.0, land_temperature = 275.0, rain = nothing, snow = 0.2, steps = 400))

        model = snow_model(arch; kw.air_temperature, kw.land_temperature, kw.rain)
        land, interface = model.land, model.interfaces.atmosphere_land_interface
        state, ℒᶠ = interface.state, interface.snowpack.latent_heat_of_fusion
        set_snow!(model, kw.snow, 270)
        Δt = 60.0

        for _ in 1:kw.steps
            water, enthalpy, Tˡᵃ = scalar(land.water_storage) + snow_mass(model), snow_enthalpy(model), scalar(land.temperature)
            𝒬 = scalar(state.soil_energy_flux) + scalar(state.snow_energy_flux)
            step_interface_and_land!(model, Δt)
            P = scalar(state.rain) + scalar(state.snowfall)

            @test scalar(land.water_storage) + snow_mass(model) - water ≈ Δt * (P - scalar(interface.fluxes.water_vapor)) atol = 1e-10
            @test soil_heat_capacity(land) * (scalar(land.temperature) - Tˡᵃ) + snow_enthalpy(model) - enthalpy ≈
                  -Δt * (𝒬 + ℒᶠ * scalar(state.snowfall)) rtol = 1e-8
            update_state!(model)
        end

        @test (snow_mass(model) == 0) == (kw.snow > 0)
        @test scalar(state.snow_temperature) <= interface.snowpack.freezing_temperature
    end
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
                           land_temperature = 270.0, rain = 1e-3)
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

@testset "The snow layer is checkpointed with the interface" begin
    for arch in test_architectures
        model, restored = snow_model(arch), snow_model(arch)
        set_snow!(model, 5, 268)
        restore_prognostic_state!(restored.interfaces, deepcopy(prognostic_state(model.interfaces)))
        @test snow_mass(restored) == 5
        @test scalar(snow_state(restored).snow_temperature) == 268
    end
end
