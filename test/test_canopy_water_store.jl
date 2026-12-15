include("runtests_setup.jl")

using Oceananigans
using Oceananigans: set!
using Oceananigans.TimeSteppers: update_state!, time_step!
using Oceananigans.OutputReaders: OnDisk, InMemory
using NumericalEarth.EarthSystemModels: step_interface!
using NumericalEarth.EarthSystemModels.InterfaceComputations:
    CanopyInterface, CanopyConductanceHumidity,
    CriticalSaturation, AbsorbedPhotosyntheticallyActiveRadiation, SoilConductiveFlux,
    canopy_store_update, cover_change_update
using NumericalEarth.Lands: VariablySaturatedHydrology, VanGenuchtenRetention, VanGenuchtenConductivity

soil_hydrology(FT) = VariablySaturatedHydrology(FT;
    slab_depth = 1.0, porosity = 0.4, storage_height = 0.1,
    retention_curve = VanGenuchtenRetention(FT; inverse_air_entry_head = 2.0, pore_size_uniformity = 1.5),
    hydraulic_conductivity = VanGenuchtenConductivity(FT; matching_point_conductivity = 1e-6, pore_size_uniformity = 1.5))

column_grid(arch = CPU()) = LatitudeLongitudeGrid(arch; size = 1, latitude = 10, longitude = 10, z = (-1, 0), topology = (Flat, Flat, Bounded))

# The canopy state: of the interface, or of the vegetated tile per unit vegetated area.
canopy_state(interface) = interface.state
canopy_state(interface::TiledLandInterface) = interface.vegetated.state
canopy_state(model::EarthSystemModel) = canopy_state(model.interfaces.atmosphere_land_interface)
canopy_storage(model) = scalar(canopy_state(model).canopy_water_storage)
vapor_flux(model) = scalar(model.interfaces.atmosphere_land_interface.fluxes.water_vapor)

function canopy_water_model(arch, FT; leaf_area_index = 3.0, capacity = 0.1, rain = 1e-3,
                            cover_fraction = nothing, canopy_air_depth = nothing, time = nothing)
    canopy_humidity = CanopyConductanceHumidity(FT; leaf_area_index, moisture_stress = CriticalSaturation(0.5), absorbed_par = AbsorbedPhotosyntheticallyActiveRadiation(FT))
    surface = CanopyInterface(FT; canopy_air_depth, capacity_per_leaf_area = capacity, soil_humidity = bare_soil_humidity(FT),
                              canopy_humidity, ground_heat_flux = SoilConductiveFlux(1.5, 0.05))
    kw = (; air_temperature = 298, air_specific_humidity = 0.010, wind = 3, rain, hydrology = soil_hydrology(FT),
            land_temperature = 298, water = 300.0, shortwave = 400)
    isnothing(cover_fraction) && return coupled_land_model(arch, FT; time, atmosphere_land_interface_state = surface, kw...)
    return tiled_land_model(arch, FT; vegetated = surface, cover_fraction, kw...)
end

set_canopy_water!(model, Mᶜⁿᵖʸ) = set!(model.interfaces; atmosphere_land_interface = (; Mᶜⁿᵖʸ))
set_canopy_water!(model, Mᶜⁿᵖʸ, ::TiledLandInterface) = set!(model.interfaces; atmosphere_land_interface = (; vegetated = (; Mᶜⁿᵖʸ)))

# The fluxes of a step of length Δt: the interface is stepped, read, put back, and diagnosed again.
function step_fluxes(model, Δt)
    state = deepcopy(Oceananigans.prognostic_state(model.interfaces))
    step_interface!(model.interfaces, model, Δt)
    fluxes = (atmosphere_vapor = vapor_flux(model),
              latent_heat      = scalar(model.interfaces.atmosphere_land_interface.fluxes.latent_heat),
              land_vapor       = scalar(model.land.fluxes.vapor_flux),
              throughfall      = scalar(model.land.fluxes.liquid_water_precipitation_flux),
              Jʷᵉᵗ             = scalar(canopy_state(model).canopy_evaporation))
    Oceananigans.restore_prognostic_state!(model.interfaces, state)
    update_state!(model)
    return fluxes
end

@testset "Tiled canopy water store conserves water" begin
    for arch in test_architectures
        model = canopy_water_model(arch, Float64; cover_fraction = 0.4)
        land = model.land
        before = scalar(land.water_storage) + 0.4 * canopy_storage(model)
        fluxes = step_fluxes(model, 60.0)
        time_step!(model, 60.0)
        @test canopy_storage(model) > 0
        @test scalar(land.water_storage) + 0.4 * canopy_storage(model) - before ≈
              60 * (1e-3 - fluxes.land_vapor - 0.4 * fluxes.Jʷᵉᵗ) atol = 1e-10
    end
end

@testset "Removed leaves shed their water and new leaves start dry" begin
    @test all(cover_change_update(0.8 * 0.2, 0.2, 0.5, 60.0) .≈ (0.2, 0.3 * 0.2 / 60))
    @test all(cover_change_update(0.4 * 0.2, 0.2, 0.8, 60.0) .≈ (0.1, 0))
    @test all(cover_change_update(0.4 * 0.2, 0.2, 0.0, 60.0) .≈ (0, 0.4 * 0.2 / 60))
end

@testset "Changing vegetation cover conserves total water" begin
    covers = (0.2, 0.8, 0.2, 0.0, 0.8)
    for rain in (0.0, 1e-3)
        cover_fraction = FieldTimeSeries{Center, Center, Nothing}(column_grid(), 0.0:60.0:240.0)
        foreach(n -> set!(cover_fraction[n], covers[n]), eachindex(covers))
        model = canopy_water_model(CPU(), Float64; cover_fraction, rain)
        land = model.land
        set_canopy_water!(model, 0.5 * 0.1 * 3, model.interfaces.atmosphere_land_interface)
        update_state!(model)
        for n in 1:4
            before = scalar(land.water_storage) + covers[n] * canopy_storage(model)
            fluxes = step_fluxes(model, 60.0)
            time_step!(model, 60.0)
            after = scalar(land.water_storage) + covers[n+1] * canopy_storage(model)
            @test after - before ≈ 60 * (rain - fluxes.land_vapor - covers[n] * fluxes.Jʷᵉᵗ) atol = 1e-10
            @test 0 ≤ canopy_storage(model) ≤ 0.1 * 3
        end
    end
end

@testset "Buffered canopy properties conserve water across time windows" begin
    grid, times, covers = column_grid(), 0.0:1.0:4.0, (0.2, 0.8, 0.2, 0.0, 0.8)
    path = joinpath(mktempdir(), "lai.jld2")
    on_disk(name) = FieldTimeSeries{Center, Center, Nothing}(grid, times; backend = OnDisk(), path, name)
    lai, fraction = on_disk("lai"), on_disk("fraction")
    field = Field{Center, Center, Nothing}(grid)
    for n in eachindex(times)
        set!(lai, set!(field, 1 + times[n]), n)
        set!(fraction, set!(field, covers[n]), n)
    end

    in_memory(name) = FieldTimeSeries(path, name; backend = InMemory(2), architecture = CPU())
    model = canopy_water_model(CPU(), Float64; leaf_area_index = in_memory("lai"), cover_fraction = in_memory("fraction"))
    land = model.land
    set_canopy_water!(model, 0.05, model.interfaces.atmosphere_land_interface)
    update_state!(model)
    for n in 1:3
        before = scalar(land.water_storage) + covers[n] * canopy_storage(model)
        fluxes = step_fluxes(model, 1.0)
        time_step!(model, 1.0)
        after = scalar(land.water_storage) + covers[n+1] * canopy_storage(model)
        @test after - before ≈ 1e-3 - fluxes.land_vapor - covers[n] * fluxes.Jʷᵉᵗ atol = 1e-10
    end
end

@testset "Canopy store budget closes up to the evaporation limit" begin
    Mᶜⁿᵖʸ, rain, Mᶜⁿᵖʸ⁺, fⁱⁿᵗ, Δt = 0.05, 1e-4, 0.3, 0.6, 600.0
    for Jʷᵉᵗ in (0.0, 1e-4, Mᶜⁿᵖʸ / Δt + fⁱⁿᵗ * rain)
        Mᶜⁿᵖʸⁿ⁺¹, throughfall = canopy_store_update(Mᶜⁿᵖʸ, rain, Jʷᵉᵗ, Mᶜⁿᵖʸ⁺, fⁱⁿᵗ, Δt)
        @test 0 ≤ Mᶜⁿᵖʸⁿ⁺¹ ≤ Mᶜⁿᵖʸ⁺
        @test throughfall ≥ (1 - fⁱⁿᵗ) * rain - 1e-15
        @test rain ≈ (Mᶜⁿᵖʸⁿ⁺¹ - Mᶜⁿᵖʸ) / Δt + Jʷᵉᵗ + throughfall atol = 1e-15
    end
end

@testset "Dry canopy reduces to the CanopyInterface without a store bit-for-bit" begin
    for arch in test_architectures
        with, without = canopy_water_model(arch, Float64), canopy_water_model(arch, Float64; capacity = nothing)
        interface, dry = with.interfaces.atmosphere_land_interface, without.interfaces.atmosphere_land_interface
        @test canopy_storage(with) == 0
        for name in (:temperature, :canopy, :ground, :effective)
            @test scalar(getproperty(interface.state, name)) == scalar(getproperty(dry.state, name))
        end
        for name in (:sensible_heat, :latent_heat, :water_vapor)
            @test scalar(getproperty(interface.fluxes, name)) == scalar(getproperty(dry.fluxes, name))
        end
        @test scalar(interface.state.canopy_evaporation) == 0
        @test scalar(with.land.fluxes.vapor_flux) ≈ vapor_flux(with) rtol = 1e-6
    end
end

@testset "Wet canopy fills to capacity and evaporates" begin
    for arch in test_architectures
        model = canopy_water_model(arch, Float64)
        foreach(_ -> time_step!(model, 600.0), 1:40)
        @test 0 ≤ canopy_storage(model) ≤ 0.1 * 3 + eps(0.1 * 3)
        @test canopy_storage(model) ≈ 0.1 * 3 rtol=1e-6
        Jʷᵉᵗ = scalar(canopy_state(model).canopy_evaporation)
        @test Jʷᵉᵗ > 0
        @test scalar(model.land.fluxes.vapor_flux) ≈ vapor_flux(model) - Jʷᵉᵗ rtol = 1e-5
    end
end

@testset "Canopy water mass conservation" begin
    for arch in test_architectures
        model = canopy_water_model(arch, Float64)
        land = model.land
        set_canopy_water!(model, 0.5 * 0.1 * 3)
        update_state!(model)
        rain = 1e-3
        Mᶜⁿᵖʸⁿ = canopy_storage(model)
        water_before = scalar(land.water_storage) + Mᶜⁿᵖʸⁿ
        fluxes = step_fluxes(model, 600.0)
        time_step!(model, 600.0)
        @test rain ≈ (canopy_storage(model) - Mᶜⁿᵖʸⁿ) / 600 + fluxes.Jʷᵉᵗ + fluxes.throughfall atol=1e-14
        # The water the land loses is the vapor the atmosphere receives.
        @test scalar(land.water_storage) + canopy_storage(model) - water_before ≈ 600 * (rain - fluxes.atmosphere_vapor) rtol = 1e-4
        @test 0 ≤ fluxes.throughfall < rain
    end
end

@testset "Store stays non-negative under aggressive drydown" begin
    for arch in test_architectures
        model = canopy_water_model(arch, Float64; rain = 0.0)
        set_canopy_water!(model, 0.8 * 0.1 * 3)
        update_state!(model)
        for _ in 1:200
            Mᶜⁿᵖʸ⁻ = canopy_storage(model)
            Jʷᵉᵗ = step_fluxes(model, 3600.0).Jʷᵉᵗ
            time_step!(model, 3600.0)
            @test Jʷᵉᵗ ≤ Mᶜⁿᵖʸ⁻ / 3600 * (1 + 1e-5)
            @test canopy_storage(model) ≥ 0
        end
        @test canopy_storage(model) < 1e-3
    end
end

@testset "Wet-canopy evaporation over a step does not exceed the store" begin
    # A first step, and a step longer than the last. Without rain the throughfall is the drip, none.
    for arch in test_architectures, canopy_air_depth in (nothing, 10.0), steps in ((3600.0,), (60.0, 3600.0))
        model = canopy_water_model(arch, Float64; rain = 0.0, canopy_air_depth)
        state = canopy_state(model)
        node = isnothing(canopy_air_depth) ? (;) : (; T = scalar(state.temperature), q = scalar(state.specific_humidity))
        set!(model.interfaces; atmosphere_land_interface = (; node..., Mᶜⁿᵖʸ = 0.02))
        update_state!(model)
        for Δt in steps
            Mᶜⁿᵖʸ = canopy_storage(model)
            throughfall = step_fluxes(model, Δt).throughfall
            time_step!(model, Δt)
            @test Mᶜⁿᵖʸ > 0
            @test Δt * throughfall ≥ -1e-6 * Mᶜⁿᵖʸ
        end
        @test canopy_storage(model) < 1e-6
    end

    # The diagnosed evaporation is uncapped; over the longer step the store caps it, and the latent heat
    # and the vapor that the atmosphere receives are those of the water that the land loses.
    for arch in test_architectures
        model = canopy_water_model(arch, Float64; rain = 0.0)
        land = model.land
        set_canopy_water!(model, 0.02)
        update_state!(model)
        time_step!(model, 60.0)
        Mᶜⁿᵖʸ = canopy_storage(model)
        water = scalar(land.water_storage) + Mᶜⁿᵖʸ
        ℒ = scalar(model.interfaces.atmosphere_land_interface.fluxes.latent_heat) / vapor_flux(model)
        @test 3600 * scalar(canopy_state(model).canopy_evaporation) > 2 * Mᶜⁿᵖʸ

        fluxes = step_fluxes(model, 3600.0)
        @test 3600 * fluxes.Jʷᵉᵗ ≈ Mᶜⁿᵖʸ rtol = 1e-6
        @test fluxes.land_vapor + fluxes.Jʷᵉᵗ ≈ fluxes.atmosphere_vapor rtol = 1e-6
        @test fluxes.latent_heat ≈ ℒ * fluxes.atmosphere_vapor rtol = 1e-12
        time_step!(model, 3600.0)
        @test scalar(land.water_storage) + canopy_storage(model) - water ≈ -3600 * fluxes.atmosphere_vapor rtol = 1e-6
    end
end

@testset "Field- and FieldTimeSeries-valued λˡᵉᵃᶠ cap the store at c λˡᵉᵃᶠ" begin
    for arch in test_architectures
        grid = column_grid(arch)
        lai_field = set!(CenterField(grid), 2.0)
        lai_series = FieldTimeSeries{Center, Center, Nothing}(grid, [0.0, 100.0])
        set!(lai_series[1], 1.0)
        set!(lai_series[2], 3.0)
        # The FieldTimeSeries λˡᵉᵃᶠ is interpolated to λˡᵉᵃᶠ(t = 50) = 2 and runs on CPU only
        for (lai, Δt) in ((lai_field, 600.0), (lai_series, 50.0))
            lai isa FieldTimeSeries && !(arch isa CPU) && continue
            model = canopy_water_model(arch, Float64; leaf_area_index = lai, rain = 0.0, time = 50.0)
            set_canopy_water!(model, 1.0)
            update_state!(model)
            time_step!(model, Δt)
            @test canopy_storage(model) ≈ 0.2 rtol=1e-6
        end
    end
end

@testset "A reset model starts again from an empty canopy water store" begin
    for arch in test_architectures
        model = canopy_water_model(arch, Float64)
        time_step!(model, 600.0)
        @test canopy_storage(model) > 0
        Oceananigans.TimeSteppers.reset!(model)
        update_state!(model)
        @test canopy_storage(model) == 0
    end
end

@testset "Checkpoint round-trip of the canopy water store" begin
    for arch in test_architectures
        model = canopy_water_model(arch, Float64)
        set_canopy_water!(model, 0.17)
        state = Oceananigans.prognostic_state(model.interfaces)
        restored = canopy_water_model(arch, Float64)
        Oceananigans.restore_prognostic_state!(restored.interfaces, state)
        @test canopy_storage(restored) == 0.17
    end
end

@testset "Float32 type stability" begin
    for arch in test_architectures
        model = canopy_water_model(arch, Float32; leaf_area_index = 3.0f0, capacity = 0.1f0)
        time_step!(model, 600)
        Mᶜⁿᵖʸ = canopy_storage(model)
        @test Mᶜⁿᵖʸ isa Float32 && isfinite(Mᶜⁿᵖʸ) && Mᶜⁿᵖʸ ≥ 0
        @test isfinite(scalar(canopy_state(model).canopy_evaporation))
    end
end
