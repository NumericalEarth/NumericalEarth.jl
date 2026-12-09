include("runtests_setup.jl")

using NumericalEarth.Radiations: PrescribedRadiation,
                                 SurfaceRadiationProperties

@testset "PrescribedRadiation construction" begin
    for arch in test_architectures
        A = typeof(arch)

        # Form B: grid-only constructor (zero downwelling, surface properties only)
        @info "Testing PrescribedRadiation(grid) on $A..."
        grid = RectilinearGrid(arch, size = 10, z = (-100, 0), topology = (Flat, Flat, Bounded))
        rad = PrescribedRadiation(grid)
        @test rad.surface_properties isa NamedTuple
        @test haskey(rad.surface_properties, :ocean)
        @test haskey(rad.surface_properties, :sea_ice)
        @test rad.surface_properties.ocean isa SurfaceRadiationProperties
        @test rad.surface_properties.ocean.albedo == 0.05
        @test rad.surface_properties.ocean.emissivity == 0.97
        @test rad.surface_properties.sea_ice.albedo == 0.7
        @test rad.surface_properties.sea_ice.emissivity == 1.0
        @test rad.stefan_boltzmann_constant ≈ 5.67e-8 atol=1e-10

        # Surfaces can be omitted
        @info "Testing PrescribedRadiation(grid; sea_ice_surface=nothing) on $A..."
        rad_ocean_only = PrescribedRadiation(grid; sea_ice_surface = nothing)
        @test haskey(rad_ocean_only.surface_properties, :ocean)
        @test isnothing(rad_ocean_only.surface_properties.sea_ice)

        # Custom surface properties
        custom_ocean = SurfaceRadiationProperties(0.1, 0.95)
        rad_custom = PrescribedRadiation(grid; ocean_surface = custom_ocean)
        @test rad_custom.surface_properties.ocean.albedo == 0.1
        @test rad_custom.surface_properties.ocean.emissivity == 0.95

        # time_step! works
        @info "Testing time_step!(::PrescribedRadiation) on $A..."
        rad2 = PrescribedRadiation(grid)
        time_step!(rad2, 60.0)
        @test rad2.clock.time == 60.0
    end
end

@testset "PrescribedRadiation set!" begin
    for arch in test_architectures
        grid = RectilinearGrid(arch, size = 1, z = (-1, 0), topology = (Flat, Flat, Bounded))
        rad = PrescribedRadiation(grid)

        set!(rad; downwelling_shortwave = 250, downwelling_longwave = 350)
        @test only(Array(interior(rad.downwelling_shortwave[1]))) == 250
        @test only(Array(interior(rad.downwelling_longwave[1])))  == 350

        # An omitted keyword leaves that field untouched.
        set!(rad; downwelling_shortwave = 100)
        @test only(Array(interior(rad.downwelling_shortwave[1]))) == 100
        @test only(Array(interior(rad.downwelling_longwave[1])))  == 350
    end
end

@testset "Radiation surface property providers" begin
    for arch in test_architectures
        grid = RectilinearGrid(arch, size = 10, z = (-100, 0), topology = (Flat, Flat, Bounded))

        albedo = 0.15
        emissivity = 0.93
        land_surface = SurfaceRadiationProperties(; albedo, emissivity)

        rad = PrescribedRadiation(grid; ocean_surface = nothing,
                                        sea_ice_surface = nothing,
                                        land_surface)

        @test rad.surface_properties.land.albedo isa Number
        @test rad.surface_properties.land.emissivity isa Number
        @test NumericalEarth.DataWrangling.stateindex(rad.surface_properties.land.albedo, 1, 1, 1, grid, 0, nothing) == 0.15
        @test NumericalEarth.DataWrangling.stateindex(rad.surface_properties.land.emissivity, 1, 1, 1, grid, 0, nothing) == 0.93
    end
end

@testset "PrescribedRadiation paired with model" begin
    for arch in test_architectures
        A = typeof(arch)

        @info "Testing an ocean with PrescribedRadiation on $A..."

        grid = RectilinearGrid(arch, size = 10, z = (-100, 0), topology = (Flat, Flat, Bounded))
        ocean = ocean_simulation(grid)
        radiation = PrescribedRadiation(grid)
        atmosphere = PrescribedAtmosphere(grid; surface_layer_height = 10, boundary_layer_height = 512)
        fill!(parent(atmosphere.temperature), 290)
        fill!(parent(atmosphere.pressure), 101325)
        fill!(parent(atmosphere.specific_humidity), 0.005)
        fill!(parent(atmosphere.velocities.u), 5)

        set!(radiation; downwelling_shortwave = 250, downwelling_longwave = 350)
        set!(ocean.model, T = 20, S = 35)
        model = EarthSystemModel((; atmosphere, radiation, ocean))
        time_step!(model, 60)

        # The ocean absorbs the downwelling radiation by its albedo and emissivity, positive upward.
        outputs = model.exchange.fluxes.atmosphere_ocean
        @test only(Array(interior(outputs.transmitted_shortwave))) ≈ -(1 - 0.05) * 250
        @test only(Array(interior(outputs.absorbed_longwave))) ≈ -0.97 * 350
        @test iteration(model) == 1
    end
end

@testset "Dataset-backed PrescribedRadiation" begin
    for arch in test_architectures
        A = typeof(arch)
        @info "Testing dataset-backed PrescribedRadiation on $A..."

        radiation = synthetic_prescribed_radiation(arch)

        @test radiation isa PrescribedRadiation
        @test radiation.downwelling_shortwave isa FieldTimeSeries
        @test radiation.downwelling_longwave isa FieldTimeSeries
        @test radiation.surface_properties.ocean isa SurfaceRadiationProperties
    end
end
