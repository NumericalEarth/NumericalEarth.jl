include("runtests_setup.jl")

using Breeze
using CloudMicrophysics
using ConservativeRegridding
using NCDatasets
using RRTMGP
using SpeedyWeather
using Oceananigans.TimeSteppers: time_step!

NumericalEarthBreezeRingGridsExt = Base.get_extension(NumericalEarth, :NumericalEarthBreezeRingGridsExt)
@test !isnothing(NumericalEarthBreezeRingGridsExt)

σ_faces = [1, 0.97, 0.9, 0.75, 0.55, 0.35, 0.15, 0]

function spectral_atmosphere(grid)
    constants     = ThermodynamicConstants()
    cloud_physics = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
    microphysics  = cloud_physics.OneMomentCloudMicrophysics(Float64;
        cloud_formation = SaturationAdjustment(Float64; equilibrium = Breeze.Microphysics.MixedPhaseEquilibrium(Float64)))
    radiation = RadiativeTransferModel(grid, AllSkyOptics(), constants;
                                       surface_temperature = 288, surface_emissivity = 0.98, surface_albedo = 0.1,
                                       solar_constant = 1361, solar_position = ApparentSolarPosition(epoch = DateTime(1980, 1, 1)),
                                       liquid_effective_radius = ConstantRadiusParticles(10e-6),
                                       ice_effective_radius = ConstantRadiusParticles(30e-6))
    atmosphere = atmosphere_model(grid; microphysics, radiation, thermodynamic_constants = constants)

    set!(atmosphere; pˢ = 1e5, θ = 300)
    p = Array(interior(atmosphere.dynamics.pressure))
    Π = Array(interior(atmosphere.dynamics.exner_function))
    T = max.(300 .* (p ./ 1e5) .^ 0.19, 200)
    set!(atmosphere; u = 5, θ = T ./ Π, qᵗ = 0.01 .* (p ./ 1e5) .^ 3)

    return atmosphere
end

@testset "Breeze spectral atmosphere over an ocean" begin
    grid       = Breeze.HydrostaticEquations.spectral_column_grid(Oceananigans.CPU(), Float64; truncation = 21, σ_faces)
    atmosphere = spectral_atmosphere(grid)
    ocean_grid = LatitudeLongitudeGrid(Oceananigans.CPU(); size = (36, 18, 1), latitude = (-90, 90), longitude = (0, 360), z = (0, 1))
    ocean      = ocean_simulation(ocean_grid; momentum_advection = nothing, tracer_advection = nothing, closure = nothing)
    set!(ocean.model, T = 20, S = 35)

    earth_model = EarthSystemModel((; atmosphere, ocean))
    time_step!(earth_model, 600)

    fluxes   = atmosphere.closure_fields.surface_fluxes
    boundary = earth_model.exchanger.boundaries.atmosphere.atmosphere_ocean
    for name in propertynames(fluxes)
        @test all(isfinite, interior(getproperty(fluxes, name)))
    end
    @test vec(interior(fluxes.sensible_heat_flux)) == boundary.sensible_heat.data
    @test vec(interior(fluxes.vapor_flux))         == boundary.water_vapor.data
    @test vec(interior(fluxes.x_stress))           == boundary.x_wind_stress.data
    @test vec(interior(fluxes.y_stress))           == boundary.y_wind_stress.data

    # An eastward wind over an ocean at rest that is colder than the air and below its saturation humidity
    @test all(interior(fluxes.x_stress) .< 0)
    @test all(interior(fluxes.sensible_heat_flux) .< 0)
    @test all(interior(fluxes.vapor_flux) .> 0)

    # The radiation sees the ocean: its interface temperature, its emissivity and, where the sun is up, its albedo
    surface   = atmosphere.radiation.surface_radiation
    interface = earth_model.interfaces.atmosphere_ocean
    regridder = earth_model.exchanger.regridders.atmosphere
    interface_temperature = zeros(size(regridder, 1))
    ConservativeRegridding.regrid!(interface_temperature, regridder, vec(interior(interface.state.interface_temperature)))
    # the radiating temperature is the fourth-power mean of a ring cell's interface temperatures
    @test vec(interior(fluxes.surface_temperature)) ≈ interface_temperature rtol = 1e-9
    @test all(interior(surface.surface_emissivity) .≈ NumericalEarth.Radiations.default_water_emissivity)
    sunlit = interior(atmosphere.radiation.downwelling_shortwave_flux, :, :, 1) .< 0
    @test any(sunlit)
    @test all(interior(surface.direct_surface_albedo)[sunlit] .≈ 0.05)

    # The atmosphere takes, over the globe, the fluxes computed on the exchange grid
    ring_area = earth_model.exchanger.regridders.atmosphere.dst_areas
    for name in (:sensible_heat, :water_vapor, :x_wind_stress)
        on_rings         = sum(getproperty(boundary, name).data .* ring_area)
        on_exchange_grid = sum(vec(interior(getproperty(interface.state, name))) .* interface.grid.Az)
        @test on_rings ≈ on_exchange_grid rtol = 1e-12
    end

    precipitation = Breeze.HydrostaticEquations.surface_precipitation_flux(atmosphere.dynamics)
    interior(precipitation.total)  .= 2e-5
    interior(precipitation.frozen) .= 1e-5
    checkpoint = deepcopy(Oceananigans.prognostic_state(atmosphere))
    interior(precipitation.total)  .= -1
    interior(precipitation.frozen) .= -1
    Oceananigans.restore_prognostic_state!(atmosphere, checkpoint)
    @test all(interior(precipitation.total)  .== 2e-5)
    @test all(interior(precipitation.frozen) .== 1e-5)
end
