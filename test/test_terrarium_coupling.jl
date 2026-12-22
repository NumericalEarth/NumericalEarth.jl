include("runtests_setup.jl")

using Terrarium
using Oceananigans.TimeSteppers: update_state!, time_step!
using Oceananigans.Fields: interior

# Couple a Terrarium `LandModel` into NumericalEarth's `EarthSystemModel`: Terrarium closes its surface energy balance
# with the coupler's aerodynamic conductance. The atmosphere lies on the land's column: the same x faces.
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
    fill!(parent(atmosphere.precipitation_flux.rain), 2e-4) # kg m⁻² s⁻¹
    fill!(parent(atmosphere.precipitation_flux.snow), 1e-4)

    model = EarthSystemModel((; atmosphere, land))
    update_state!(model)

    # The land presents its top soil temperature and saturation for the atmosphere-land fluxes.
    values = model.exchanger.values.land
    @test all(isfinite, interior(values.temperature))
    @test all(interior(values.saturation) .≈ 0.5)

    # Terrarium's fluxes, with the atmosphere's wind.
    state = land.model.state
    @test all(isfinite, interior(state.sensible_heat_flux))
    @test all(isfinite, interior(state.latent_heat_flux))
    @test all(interior(state.windspeed) .≈ 3)

    # Terrarium takes precipitation as a rate of liquid water (m s⁻¹).
    @test all(interior(state.rainfall) .≈ 2e-7)
    @test all(interior(state.snowfall) .≈ 1e-7)

    # Advancing the coupled model integrates the soil with Terrarium's ground heat flux.
    for _ in 1:3
        time_step!(model, 60.0)
    end
    @test all(isfinite, interior(state.internal_energy))
    @test all(isfinite, interior(state.ground_heat_flux))
    @test any(abs.(Array(interior(state.ground_heat_flux))) .> 0)
end

# Terrarium closes its own surface energy balance: the atmosphere receives its turbulent fluxes, its vapor, and the
# radiation of its skin temperature, albedo and emissivity at the current downwelling, and Terrarium takes the
# coupler's aerodynamic conductance.
@testset "Terrarium closes its surface energy balance" begin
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

    # Radiation is exchanged; Terrarium's albedo and emissivity, not these, radiate.
    interfaces = (; atmosphere_land = (; radiative_properties = SurfaceRadiationProperties(0.3, 0.9)))
    model = EarthSystemModel((; atmosphere, land); interfaces)

    # At a coupling point the atmosphere receives the fluxes of the land's last step.
    time_step!(model, 60.0)

    state  = land.model.state
    fluxes = model.interfaces.atmosphere_land.state
    ρʷ     = land.model.model.constants.material.density_water
    σ      = model.exchanger.values.atmosphere.stefan_boltzmann_constant

    @test all(interior(state.surface_shortwave_down) .≈ 400)
    @test all(interior(state.surface_longwave_down) .≈ 320)

    @test interior(fluxes.sensible_heat) ≈ interior(state.sensible_heat_flux)
    @test interior(fluxes.latent_heat) ≈ interior(state.latent_heat_flux)
    @test interior(fluxes.water_vapor) ≈ ρʷ .* (interior(state.evaporation_ground) .+ interior(state.sublimation))

    Tₛ = interior(state.skin_temperature) .+ 273.15
    @test interior(fluxes.reflected_shortwave) ≈ interior(state.albedo) .* 400
    @test interior(fluxes.upwelling_longwave) ≈ σ .* interior(state.emissivity) .* Tₛ .^ 4

    @test interior(state.drag_coefficient) .* interior(state.windspeed) ≈
          interior(fluxes.friction_velocity) .* interior(fluxes.temperature_transfer_coefficient)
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
