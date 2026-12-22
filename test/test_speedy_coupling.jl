include("runtests_setup.jl")

using ConservativeRegridding
using SpeedyWeather

NumericalEarthSpeedyWeatherExt = Base.get_extension(NumericalEarth, :NumericalEarthSpeedyWeatherExt)
@test !isnothing(NumericalEarthSpeedyWeatherExt)

spectral_grid = SpeedyWeather.SpectralGrid(truncation=52, nlayers=3)
oceananigans_grid = LatitudeLongitudeGrid(Oceananigans.CPU(); size=(200, 100, 1), latitude=(-90, 90), longitude=(0, 360), z = (0, 1))

ocean = NumericalEarth.Oceans.ocean_simulation(oceananigans_grid; momentum_advection=nothing, tracer_advection=nothing, closure=nothing)
Oceananigans.set!(ocean.model, T=Metadatum(:temperature; dataset=SyntheticOcean()), S=Metadatum(:salinity; dataset=SyntheticOcean()))

atmos = NumericalEarth.atmosphere_simulation(spectral_grid)
earth_model = EarthSystemModel((; atmosphere = atmos, ocean))

Qca = atmos.variables.prognostic.ocean.sensible_heat_flux.data
Mva = atmos.variables.prognostic.ocean.surface_humidity_flux.data

@test all(isfinite, Qca)
@test !(all(Qca .== 0.0))
@test !(all(Mva .== 0.0))

@testset "SpeedyWeather mixes with the friction velocity of the coupler's stress" begin
    Oceananigans.TimeSteppers.time_step!(atmos, atmos.model.time_stepping.Δt)
    parameterizations = atmos.variables.parameterizations
    τ  = hypot.(atmos.variables.prognostic.ocean.x_momentum_flux.data, atmos.variables.prognostic.ocean.y_momentum_flux.data)
    u★ = sqrt.(parameterizations.boundary_layer_drag_momentum.data) .* parameterizations.surface_wind_speed.data
    @test u★ ≈ sqrt.(τ ./ parameterizations.surface_air_density.data)
end

@testset "SpeedyWeather feels the sea ice" begin
    grid = LatitudeLongitudeGrid(Oceananigans.CPU(); size=(40, 20, 1), latitude=(-90, 90), longitude=(0, 360), z=(-10, 0))
    ocean = NumericalEarth.Oceans.ocean_simulation(grid; momentum_advection=nothing, tracer_advection=nothing, closure=nothing)
    Oceananigans.set!(ocean.model, T=20, S=35)

    sea_ice = NumericalEarth.SeaIces.sea_ice_simulation(grid, ocean; dynamics=nothing, advection=nothing)
    Oceananigans.set!(sea_ice.model, h=1, ℵ=1)

    atmos = NumericalEarth.atmosphere_simulation(spectral_grid)
    EarthSystemModel((; atmosphere = atmos, sea_ice, ocean))

    # Speedy radiates what the ice sends up (its emission at most at the melting point, and the longwave it reflects),
    # not the 20 ᵒC ocean under it
    @test maximum(atmos.variables.prognostic.ocean.sea_surface_temperature.data) < 273.15 + 20
end

# A coupled model restored from the checkpoint of another continues exactly as the other.
@testset "SpeedyWeather checkpoint round trip" begin
    m1, m2 = ntuple(2) do _
        grid = LatitudeLongitudeGrid(Oceananigans.CPU(); size=(40, 20, 1), latitude=(-90, 90), longitude=(0, 360), z=(-10, 0))
        # With the pressure forcing a restart differs at roundoff: the first stage of a step uses momentum tendencies
        # computed before the coupler writes that forcing, which a restored ocean computes after it.
        ocean = NumericalEarth.Oceans.ocean_simulation(grid; momentum_advection=nothing, tracer_advection=nothing, closure=nothing,
                                                       atmospheric_pressure=false)
        Oceananigans.set!(ocean.model, T=20, S=35)
        atmosphere = NumericalEarth.atmosphere_simulation(SpeedyWeather.SpectralGrid(truncation=21, nlayers=3))
        EarthSystemModel((; atmosphere, ocean))
    end

    Δt = Float64(m1.components.atmosphere.model.time_stepping.Δt)
    foreach(_ -> time_step!(m1, Δt), 1:3)
    Oceananigans.restore_prognostic_state!(m2, deepcopy(Oceananigans.prognostic_state(m1)))
    foreach(_ -> (time_step!(m1, Δt); time_step!(m2, Δt)), 1:3)

    atmosphere1, atmosphere2 = m1.components.atmosphere.variables, m2.components.atmosphere.variables
    @test atmosphere2.prognostic.temperature == atmosphere1.prognostic.temperature
    @test atmosphere2.prognostic.humidity == atmosphere1.prognostic.humidity
    @test Array(interior(m2.components.ocean.model.tracers.T)) == Array(interior(m1.components.ocean.model.tracers.T))
end
