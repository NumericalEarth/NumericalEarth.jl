include("runtests_setup.jl")

using Oceananigans
using Oceananigans: prognostic_state, restore_prognostic_state!
using Oceananigans.TimeSteppers: time_step!
using NumericalEarth.EarthSystemModels.InterfaceComputations:
    CanopyInterface, CanopyConductanceHumidity, CriticalSaturation, AbsorbedPhotosyntheticallyActiveRadiation,
    SoilConductiveFlux, SoilSkinTemperature

checkpoint_canopy() = CanopyInterface(Float64; soil_humidity = bare_soil_humidity(Float64),
    canopy_humidity = CanopyConductanceHumidity(Float64; leaf_area_index = 4.0, moisture_stress = CriticalSaturation(0.5),
                                                absorbed_par = AbsorbedPhotosyntheticallyActiveRadiation(Float64)),
    ground_heat_flux = SoilConductiveFlux(1.5, 0.05))

checkpoint_skin() = SoilSkinTemperature(1.5, 0.05)
# Step `m1`, restore its checkpoint into the fresh `m2`, step both, and return each model's (latent, sensible) heat flux.
function roundtrip!(m1, m2; spinup = 6, continuation = 6, Δt = 300.0)
    foreach(_ -> time_step!(m1, Δt), 1:spinup)
    state = deepcopy(prognostic_state(m1))
    restore_prognostic_state!(m2, state)
    @test prognostic_state(m2).interfaces == state.interfaces
    @test prognostic_state(m2.components.land) == state.components.land
    foreach(_ -> (time_step!(m1, Δt); time_step!(m2, Δt)), 1:continuation)
    return map(m -> (scalar(land_outputs(m).latent_heat), scalar(land_outputs(m).sensible_heat)), (m1, m2))
end

@testset "Checkpoint continuation with changing forcing" begin
    for arch in test_architectures
        m1, m2 = ntuple(2) do _
            grid, _, land, _ = coupled_land_components(arch)
            times = [0.0, 1000.0]
            downwelling_shortwave = FieldTimeSeries{Center, Center, Nothing}(grid, times)
            downwelling_longwave  = FieldTimeSeries{Center, Center, Nothing}(grid, times)
            atmosphere = PrescribedAtmosphere(grid, times; downwelling_shortwave, downwelling_longwave)
            fill!(parent(atmosphere.velocities.u), 3)
            fill!(parent(atmosphere.specific_humidity), 0.008)
            for (n, time) in enumerate(times)
                set!(atmosphere.temperature[n], 280 + 0.04time)
                set!(atmosphere.precipitation_flux.rain[n], 1e-6time)
                set!(atmosphere.downwelling_shortwave[n], 200 + 0.6time)
                set!(atmosphere.downwelling_longwave[n], 300 + 0.1time)
            end
            coupled_atmosphere_land(atmosphere, land)
        end
        fluxes1, fluxes2 = roundtrip!(m1, m2; spinup = 5, continuation = 1, Δt = 100.0)
        @test fluxes1 == fluxes2
        @test Array(interior(m1.components.land.temperature)) == Array(interior(m2.components.land.temperature))
        @test Array(interior(m1.components.land.water_storage)) == Array(interior(m2.components.land.water_storage))
    end
end

@testset "Prognostic land surface checkpointing" begin
    cases = ((checkpoint_canopy(), PrognosticCanopyAir()),
             ((temperature=checkpoint_skin(), specific_humidity=bare_soil_humidity(Float64)), PrognosticSkin()),
             (checkpoint_canopy(), nothing))
    for arch in test_architectures, (state, storage) in cases
        m1, m2 = ntuple(_ -> coupled_land_model(arch; interface_state=state, surface_storage=storage), 2)
        (LE1, H1), (LE2, H2) = roundtrip!(m1, m2)
        @test LE2 ≈ LE1
        @test H2 ≈ H1
        @test prognostic_state(m2).interfaces == prognostic_state(m1).interfaces
    end
end

@testset "Tiled canopy storage restarts" begin
    for arch in test_architectures
        m1, m2 = ntuple(_ -> tiled_land_model(arch; vegetated = checkpoint_canopy(), cover_fraction = 0.6,
                                              surface_storage = PrognosticCanopyAir()), 2)
        fluxes1, fluxes2 = roundtrip!(m1, m2)
        @test fluxes1 == fluxes2
        @test prognostic_state(m2).interfaces == prognostic_state(m1).interfaces
    end
end
