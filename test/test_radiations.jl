include("runtests_setup.jl")

using NumericalEarth.Radiations: SurfaceRadiationProperties, default_stefan_boltzmann_constant
using NumericalEarth.EarthSystemModels: surface_radiative_properties, surface_state
using NumericalEarth.EarthSystemModels.InterfaceComputations: WaterSurface, IceSurface, LandSurface

function radiating_atmosphere(grid)
    downwelling_shortwave = FieldTimeSeries{Center, Center, Nothing}(grid, [0.0])
    downwelling_longwave  = FieldTimeSeries{Center, Center, Nothing}(grid, [0.0])
    return PrescribedAtmosphere(grid; surface_layer_height = 10, boundary_layer_height = 512,
                                downwelling_shortwave, downwelling_longwave)
end

@testset "The surface optics a prescribed atmosphere gives" begin
    for arch in test_architectures
        grid = RectilinearGrid(arch, size = 10, z = (-100, 0), topology = (Flat, Flat, Bounded))

        atmosphere = radiating_atmosphere(grid)
        water = surface_radiative_properties(atmosphere, WaterSurface())
        ice   = surface_radiative_properties(atmosphere, IceSurface())
        @test water.albedo == 0.05
        @test water.emissivity == 0.97
        @test ice.albedo == 0.7
        @test ice.emissivity == 1.0
        @test isnothing(surface_radiative_properties(atmosphere, LandSurface()))
        @test surface_state(atmosphere).stefan_boltzmann_constant == default_stefan_boltzmann_constant

        # Without radiation no surface radiates.
        dark_atmosphere = PrescribedAtmosphere(grid)
        @test isnothing(surface_radiative_properties(dark_atmosphere, WaterSurface()))
        @test isnothing(surface_radiative_properties(dark_atmosphere, IceSurface()))

        other_grid = RectilinearGrid(arch, size = 5, z = (-100, 0), topology = (Flat, Flat, Bounded))
        downwelling_shortwave = FieldTimeSeries{Center, Center, Nothing}(other_grid, [0.0])
        @test_throws ArgumentError PrescribedAtmosphere(grid; downwelling_shortwave)
    end
end

@testset "Setting a prescribed atmosphere's downwelling radiation" begin
    for arch in test_architectures
        grid = RectilinearGrid(arch, size = 1, z = (-1, 0), topology = (Flat, Flat, Bounded))
        atmosphere = radiating_atmosphere(grid)

        set!(atmosphere; ℐꜜˢʷ = 250, ℐꜜˡʷ = 350)
        @test only(Array(interior(atmosphere.downwelling_shortwave[1]))) == 250
        @test only(Array(interior(atmosphere.downwelling_longwave[1])))  == 350

        # An omitted keyword leaves that field untouched.
        set!(atmosphere; ℐꜜˢʷ = 100)
        @test only(Array(interior(atmosphere.downwelling_shortwave[1]))) == 100
        @test only(Array(interior(atmosphere.downwelling_longwave[1])))  == 350
    end
end

@testset "An ocean under a radiating prescribed atmosphere" begin
    for arch in test_architectures
        A = typeof(arch)
        @info "Testing an ocean under a radiating prescribed atmosphere on $A..."

        grid = RectilinearGrid(arch, size = 10, z = (-100, 0), topology = (Flat, Flat, Bounded))
        ocean = ocean_simulation(grid)
        atmosphere = radiating_atmosphere(grid)
        fill!(parent(atmosphere.temperature), 290)
        fill!(parent(atmosphere.pressure), 101325)
        fill!(parent(atmosphere.specific_humidity), 0.005)
        fill!(parent(atmosphere.velocities.u), 5)

        set!(atmosphere; ℐꜜˢʷ = 250, ℐꜜˡʷ = 350)
        set!(ocean.model, T = 20, S = 35)
        model = OceanOnlyModel(ocean; atmosphere)
        time_step!(model, 60)

        state = model.interfaces.exchanger.atmosphere.state
        @test only(Array(interior(state.ℐꜜˢʷ))) ≈ -250
        @test only(Array(interior(state.ℐꜜˡʷ))) ≈ -350

        # The ocean absorbs the downwelling radiation by its albedo and emissivity, positive upward.
        fluxes = model.interfaces.atmosphere_ocean_interface.fluxes
        Tⁱⁿ = only(Array(interior(model.interfaces.atmosphere_ocean_interface.state.temperature))) + 273.15
        @test only(Array(interior(fluxes.transmitted_shortwave))) ≈ -(1 - 0.05) * 250
        @test only(Array(interior(fluxes.reflected_shortwave))) ≈ 0.05 * 250
        @test only(Array(interior(fluxes.absorbed_longwave))) ≈ -0.97 * 350
        @test only(Array(interior(fluxes.upwelling_longwave))) ≈ 0.97 * default_stefan_boltzmann_constant * Tⁱⁿ^4
        @test iteration(model) == 1
    end
end

@testset "An ocean emits without downwelling radiation" begin
    for arch in test_architectures
        grid = RectilinearGrid(arch, size = 10, z = (-100, 0), topology = (Flat, Flat, Bounded))
        ocean = ocean_simulation(grid)
        set!(ocean.model, T = 20, S = 35)
        atmosphere = PrescribedAtmosphere(grid)
        atmosphere_ocean_radiative_properties = SurfaceRadiationProperties(0.05, 0.97)
        model = OceanOnlyModel(ocean; atmosphere, atmosphere_ocean_radiative_properties)

        fluxes = model.interfaces.atmosphere_ocean_interface.fluxes
        Tⁱⁿ = only(Array(interior(model.interfaces.atmosphere_ocean_interface.state.temperature))) + 273.15
        @test only(Array(interior(fluxes.upwelling_longwave))) ≈ 0.97 * default_stefan_boltzmann_constant * Tⁱⁿ^4
        @test only(Array(interior(fluxes.absorbed_longwave))) == 0
    end
end

@testset "Dataset-backed downwelling radiation" begin
    for arch in test_architectures
        atmosphere = synthetic_prescribed_atmosphere(arch; radiation = true)
        @test atmosphere.downwelling_shortwave isa FieldTimeSeries
        @test atmosphere.downwelling_longwave isa FieldTimeSeries
        @test surface_radiative_properties(atmosphere, WaterSurface()) isa SurfaceRadiationProperties
    end
end
