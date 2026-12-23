include("runtests_setup.jl")

using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Fields: parent
using Oceananigans.Grids: halo_size
using NumericalEarth: vector_component_boundary_conditions

function assert_tripolar_velocity_zipper(field, grid)
    set!(field, 1)
    fill_halo_regions!(field)

    Hx, Hy, Hz = halo_size(grid)
    data = parent(field)

    i = Hx + 1:size(data, 1) - Hx
    j_interior = Hy + size(grid, 2)
    j_halo = j_interior + 1
    k = 1

    north_halo = Array(@view data[i, j_halo, k])
    @test all(north_halo .== -1)
end

@testset "PrescribedAtmosphere tripolar velocity zipper sign" begin
    grid = TripolarGrid(CPU(); size = (32, 16, 1), z = (-1, 0), halo = (3, 3, 3))
    atmosphere = PrescribedAtmosphere(grid, [0.0])

    for field in (atmosphere.velocities.u[1], atmosphere.velocities.v[1])
        assert_tripolar_velocity_zipper(field, grid)
    end
end

@testset "PrescribedAtmosphere set!" begin
    for arch in test_architectures
        grid = RectilinearGrid(arch, size = 1, z = (-1, 0), topology = (Flat, Flat, Bounded))
        atmosphere = PrescribedAtmosphere(grid, [0.0])

        set!(atmosphere; u = 3, T = 305, q = 0.004, p = 101_325)
        @test only(Array(interior(atmosphere.velocities.u[1])))   == 3
        @test only(Array(interior(atmosphere.temperature[1])))    == 305
        @test only(Array(interior(atmosphere.specific_humidity[1]))) == 0.004
        @test only(Array(interior(atmosphere.pressure[1])))       == 101_325

        # An omitted keyword leaves that field untouched.
        set!(atmosphere; T = 300)
        @test only(Array(interior(atmosphere.temperature[1])))    == 300
        @test only(Array(interior(atmosphere.velocities.u[1])))   == 3
    end
end

@testset "Regridded prescribed atmosphere tripolar velocity zipper sign" begin
    # A uniform eastward wind moved onto a tripolar exchange grid has, in the grid's directions, the halos across the fold
    # that the halo filling of a vector component gives its interior.
    atmosphere_grid = LatitudeLongitudeGrid(CPU(); size = (36, 18, 1),
                                            longitude = (0, 360), latitude = (-90, 90),
                                            z = (-1, 0), halo = (3, 3, 3))
    atmosphere = PrescribedAtmosphere(atmosphere_grid, [0.0])
    set!(atmosphere; u = 1, v = 0)

    exchange_grid = TripolarGrid(CPU(); size = (32, 16, 1), z = (-1, 0), halo = (7, 7, 3))
    ocean = ocean_simulation(exchange_grid; momentum_advection = nothing, tracer_advection = nothing, closure = nothing)
    model = EarthSystemModel((; atmosphere, ocean))
    wind  = model.exchanger.values.atmosphere

    Nx, Ny = size(exchange_grid, 1), size(exchange_grid, 2)
    location = (Center(), Center(), nothing)
    for value in (wind.x_velocity, wind.y_velocity)
        filled = Field(location, exchange_grid; boundary_conditions = vector_component_boundary_conditions(exchange_grid, location))
        interior(filled) .= [value[i, j, 1] for i in 1:Nx, j in 1:Ny, k in 1:1]
        fill_halo_regions!(filled)
        @test [value[i, Ny + 1, 1] for i in 1:Nx] ≈ [filled[i, Ny + 1, 1] for i in 1:Nx]
    end
end

@testset "Prescribed atmosphere tracers at any horizontal location" begin
    for arch in test_architectures
        atmosphere_grid = LatitudeLongitudeGrid(arch; size = (8, 8, 1), longitude = (0, 90), latitude = (-40, 40), z = (0, 1))
        grid = LatitudeLongitudeGrid(arch; size = (10, 12, 1), longitude = (10, 80), latitude = (-30, 30), z = (-100, 0), halo = (6, 6, 4))

        # Tracers have their own time axis, twice as long as the atmosphere's; uniform, they move exactly.
        function uniform_tracer(LX, LY, value)
            c = FieldTimeSeries{LX, LY, Nothing}(atmosphere_grid, [0, 7200.0])
            for n in 1:2
                set!(c[n], n * value)
            end
            return c
        end

        uniform = (cᶠᶜ = 1, cᶠᶠ = 2, cˣ = 3, cʸ = 4, cʸᶠ = 5)
        tracers = (cᶠᶜ = uniform_tracer(Face, Center, uniform.cᶠᶜ),
                   cᶠᶠ = uniform_tracer(Face, Face, uniform.cᶠᶠ),
                   cˣ  = uniform_tracer(Face, Nothing, uniform.cˣ),
                   cʸ  = uniform_tracer(Nothing, Center, uniform.cʸ),
                   cʸᶠ = uniform_tracer(Nothing, Face, uniform.cʸᶠ))

        atmosphere = PrescribedAtmosphere(atmosphere_grid, [0, 3600.0]; tracers)
        ocean = ocean_simulation(grid, closure = nothing)
        model = EarthSystemModel((; atmosphere, ocean))
        time_step!(model, 60)

        state  = model.exchanger.values.atmosphere
        factor = 1 + 60 / 7200
        for name in keys(uniform)
            @test all(Array(interior(Field(state[name])))[:, :, 1] .≈ factor * uniform[name])
        end
    end
end

@testset "Prescribed atmosphere fields on their own time axes" begin
    for arch in test_architectures
        grid = LatitudeLongitudeGrid(arch; size = (10, 10, 1), longitude = (10, 20), latitude = (30, 40), z = (-100, 0), halo = (6, 6, 4))

        # Rain is sampled half an interval before the other fields, as ERA5 accumulations are
        rain_times = [-1800, 1800.0]
        rain = FieldTimeSeries{Center, Center, Nothing}(grid, rain_times)
        for n in 1:2
            set!(rain[n], 1e-9 * rain_times[n])
        end

        precipitation_flux = NumericalEarth.Atmospheres.PrescribedPrecipitationFlux(; rain)
        atmosphere = PrescribedAtmosphere(grid, [0, 3600.0]; precipitation_flux)
        ocean = ocean_simulation(grid, closure = nothing)
        model = EarthSystemModel((; atmosphere, ocean))
        time_step!(model, 60)

        Jʳ = Array(interior(compute!(Field(model.exchanger.values.atmosphere.rainfall))))
        @test all(Jʳ .≈ 1e-9 * 60)
    end
end
