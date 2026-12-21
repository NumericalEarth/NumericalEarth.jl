include("runtests_setup.jl")

using Terrarium
using Oceananigans.TimeSteppers: update_state!, time_step!
using Oceananigans.Fields: interior

# Couple a Terrarium `LandModel` into NumericalEarth's `EarthSystemModel`, with the surface turbulent fluxes computed by
# NumericalEarth (Monin-Obukhov) and consumed by Terrarium. The atmosphere lies on the land's column: the same x faces.
@testset "Terrarium land coupling" begin
    # CPU only: the Terrarium column grid is not yet GPU-backed.
    gpu_test && return

    land_grid = ColumnGrid(CPU(), ExponentialSpacing(Δz_max = 1.0, N = 20))
    soil = SoilEnergyWaterCarbon(eltype(land_grid);
                                 hydrology = SoilHydrology(eltype(land_grid), RichardsEq()))
    land = NumericalEarth.land_simulation(land_grid; soil, vegetation = nothing,
        initializers = (temperature = (x, z) -> 5.0 - 0.02 * z,
                        saturation_water_ice = (x, z) -> 0.5))

    atmosphere_grid = RectilinearGrid(size = 1, x = (0, 1), topology = (Periodic, Flat, Flat))
    atmosphere = NumericalEarth.PrescribedAtmosphere(atmosphere_grid; surface_layer_height = 10, boundary_layer_height = 512)
    fill!(parent(atmosphere.velocities.u), 3)
    fill!(parent(atmosphere.velocities.v), 0)
    fill!(parent(atmosphere.temperature), 288)      # K
    fill!(parent(atmosphere.specific_humidity), 0.005)
    fill!(parent(atmosphere.pressure), 101325)

    model = EarthSystemModel((; atmosphere, land))
    update_state!(model)

    # The land presents its top soil temperature and saturation for the atmosphere-land fluxes.
    values = model.exchanger.values.land
    @test all(isfinite, interior(values.temperature))
    @test all(interior(values.saturation) .≈ 0.5)

    # The fluxes reach Terrarium's inputs, with the atmosphere's wind.
    state = land.model.state
    @test all(isfinite, interior(state.sensible_heat_flux))
    @test all(isfinite, interior(state.latent_heat_flux))
    @test all(interior(state.windspeed) .≈ 3)

    # Advancing the coupled model integrates the soil with the coupler's ground heat flux.
    for _ in 1:3
        time_step!(model, 60.0)
    end
    @test all(isfinite, interior(state.internal_energy))
    @test all(isfinite, interior(state.ground_heat_flux))
    @test any(abs.(Array(interior(state.ground_heat_flux))) .> 0)
end

# With radiation, the coupler assembles the full surface energy budget into Terrarium's prescribed `ground_heat_flux`
# and gives it the upwelling radiation that drove it.
@testset "Terrarium land coupling with radiation" begin
    gpu_test && return

    land_grid = ColumnGrid(CPU(), ExponentialSpacing(Δz_max = 1.0, N = 20))
    land = NumericalEarth.land_simulation(land_grid; vegetation = nothing,
        initializers = (temperature = 5.0, saturation_water_ice = 0.5))

    atmosphere_grid       = RectilinearGrid(size = 1, x = (0, 1), topology = (Periodic, Flat, Flat))
    downwelling_shortwave = FieldTimeSeries{Center, Center, Nothing}(atmosphere_grid, [0.0])
    downwelling_longwave  = FieldTimeSeries{Center, Center, Nothing}(atmosphere_grid, [0.0])
    fill!(parent(downwelling_shortwave), 400)
    fill!(parent(downwelling_longwave), 320)
    atmosphere = NumericalEarth.PrescribedAtmosphere(atmosphere_grid; surface_layer_height = 10, boundary_layer_height = 512,
                                                     downwelling_shortwave, downwelling_longwave)
    fill!(parent(atmosphere.velocities.u), 3)
    fill!(parent(atmosphere.velocities.v), 0)
    fill!(parent(atmosphere.temperature), 288)
    fill!(parent(atmosphere.specific_humidity), 0.005)
    fill!(parent(atmosphere.pressure), 101325)

    α, ϵ = 0.18, 0.95
    interfaces = (; atmosphere_land = (; radiative_properties = SurfaceRadiationProperties(α, ϵ)))
    model = EarthSystemModel((; atmosphere, land); interfaces)
    update_state!(model)

    state  = land.model.state
    fluxes = model.interfaces.atmosphere_land.state

    # Downwelling radiation reaches Terrarium's inputs.
    @test all(interior(state.surface_shortwave_down) .≈ 400)
    @test all(interior(state.surface_longwave_down) .≈ 320)

    # Upwelling radiation is the coupler's, from the same `α`, `ϵ`, and interface temperature as its budget.
    @test all(interior(state.surface_shortwave_up) .≈ α * 400)
    @test all(interior(state.surface_longwave_up) .≈ interior(fluxes.upwelling_longwave))

    # `G` is the coupler's net surface energy flux (positive upward): turbulent plus radiative fluxes.
    G = interior(state.ground_heat_flux)
    expected_G = interior(fluxes.sensible_heat) .+ interior(fluxes.latent_heat) .+
                 interior(fluxes.upwelling_longwave) .+ interior(fluxes.absorbed_longwave) .+
                 interior(fluxes.transmitted_shortwave)
    @test all(G .≈ expected_G)

    # The prescribed surface energy balance leaves `G` untouched through a land step.
    G_before = copy(G)
    time_step!(land, 60.0)
    @test interior(state.ground_heat_flux) == G_before
    @test all(isfinite, interior(state.internal_energy))
end

# A coupled model restored from the checkpoint of another continues exactly as the other.
@testset "Terrarium land checkpoint round trip" begin
    gpu_test && return

    m1, m2 = ntuple(2) do _
        land_grid = ColumnGrid(CPU(), ExponentialSpacing(Δz_max = 1.0, N = 20))
        soil = SoilEnergyWaterCarbon(eltype(land_grid); hydrology = SoilHydrology(eltype(land_grid), RichardsEq()))
        land = NumericalEarth.land_simulation(land_grid; soil, vegetation = nothing,
            initializers = (temperature = (x, z) -> 5.0 - 0.02 * z, saturation_water_ice = (x, z) -> 0.5))

        atmosphere_grid = RectilinearGrid(size = 1, x = (0, 1), topology = (Periodic, Flat, Flat))
        atmosphere = NumericalEarth.PrescribedAtmosphere(atmosphere_grid; surface_layer_height = 10, boundary_layer_height = 512)
        fill!(parent(atmosphere.velocities.u), 3)
        fill!(parent(atmosphere.temperature), 288)
        fill!(parent(atmosphere.specific_humidity), 0.005)
        fill!(parent(atmosphere.pressure), 101325)

        EarthSystemModel((; atmosphere, land))
    end

    foreach(_ -> time_step!(m1, 60.0), 1:3)
    Oceananigans.restore_prognostic_state!(m2, deepcopy(Oceananigans.prognostic_state(m1)))
    foreach(_ -> (time_step!(m1, 60.0); time_step!(m2, 60.0)), 1:3)

    state1, state2 = m1.components.land.model.state, m2.components.land.model.state
    @test Array(interior(state2.internal_energy)) == Array(interior(state1.internal_energy))
    @test Array(interior(state2.ground_heat_flux)) == Array(interior(state1.ground_heat_flux))
    @test m2.components.land.model.clock.time == m1.components.land.model.clock.time
end
