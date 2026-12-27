include("runtests_setup.jl")

using Oceananigans.Operators: Azᶜᶜᶜ
using Oceananigans.TimeSteppers: time_step!
using NumericalEarth.Atmospheres: PrescribedAtmosphere
using NumericalEarth.Lands: runoff

# Drainage directions in the PCRaster convention on 1° cells: the two western columns are ocean, and every land cell
# drains west to the coast but the two north-eastern ones, which end in an inland pit.
function synthetic_drainage_direction(arch)
    grid = LatitudeLongitudeGrid(arch; size = (8, 4), longitude = (0, 8), latitude = (0, 4), topology = (Bounded, Bounded, Flat))
    directions = fill(4.0, 8, 4)
    directions[1:2, :] .= NaN
    directions[7, 4] = 6
    directions[8, 4] = 5
    drainage_direction = Field{Center, Center, Nothing}(grid)
    set!(drainage_direction, directions)
    return drainage_direction
end

function half_ocean_grid(arch)
    underlying = LatitudeLongitudeGrid(arch; size = (8, 4, 2), longitude = (0, 8), latitude = (0, 4), z = (-100, 0))
    return ImmersedBoundaryGrid(underlying, GridFittedBottom((λ, φ) -> λ < 2 ? -100 : 1))
end

total_water(flux, grid, k) = sum(Array(interior(flux))[:, :, 1] .* [Azᶜᶜᶜ(i, j, k, on_architecture(CPU(), grid)) for i in 1:size(grid, 1), j in 1:size(grid, 2)])

@testset "A river network follows each cell to its mouth [$arch]" for arch in test_architectures
    network = RiverNetwork(synthetic_drainage_direction(arch); resolution = 2)

    @test sort(collect(zip(network.mouths.λ, network.mouths.φ))) == [(2.5, 0.5), (2.5, 1.5), (2.5, 2.5), (2.5, 3.5), (7.5, 3.5)]

    # The western cells of the network are ocean; the whole area of the others drains
    @test vec(sum(network.fraction; dims = 2)) ≈ [0, 1, 1, 1, 0, 1, 1, 1]
end

@testset "Routed rivers carry the water the land sheds to the ocean [$arch]" for arch in test_architectures
    network    = RiverNetwork(synthetic_drainage_direction(arch); resolution = 2)
    ocean_grid = half_ocean_grid(arch)
    ocean      = ocean_simulation(ocean_grid; momentum_advection = nothing, tracer_advection = nothing,
                                  closure = nothing, coriolis = nothing, warn = false)

    # The land's cells lie across the network's and the ocean's: the first under the ocean, the second across the coast
    land_grid = LatitudeLongitudeGrid(arch; size = (5, 3), longitude = (0, 8), latitude = (0, 4), topology = (Bounded, Bounded, Flat))
    land_fraction = Field{Center, Center, Nothing}(land_grid)
    set!(land_fraction, (λ, φ) -> λ < 2 ? 0.2 : 1)
    land = SlabLand(land_grid; area_fraction = land_fraction)
    set!(runoff(land), (λ, φ) -> 1e-5 * (1 + λ + φ))

    rivers = RoutedRivers(land, ocean; network)
    compute!(rivers.runoff)

    # The land area the coupler gives the land: none of the first column, three quarters of the second, all of the rest
    covered = Field{Center, Center, Nothing}(land_grid)
    set!(covered, (λ, φ) -> λ < 1.6 ? 0 : λ < 3.2 ? 0.75 : 1)
    shed = total_water(Field(runoff(land) * covered), land_grid, 1)

    @test total_water(rivers.runoff, ocean_grid, 2) ≈ shed rtol = 1e-4
    @test all(iszero, Array(interior(rivers.runoff))[3:end, :, 1])
end

@testset "An ocean receives the runoff of a slab land through routed rivers [$arch]" for arch in test_architectures
    ocean_grid = half_ocean_grid(arch)
    ocean = ocean_simulation(ocean_grid; momentum_advection = nothing, tracer_advection = nothing,
                             closure = nothing, coriolis = nothing, warn = false)
    set!(ocean.model; T = 15, S = 35)

    surface_grid  = LatitudeLongitudeGrid(arch; size = (8, 4), longitude = (0, 8), latitude = (0, 4), topology = (Bounded, Bounded, Flat))
    land_fraction = Field{Center, Center, Nothing}(surface_grid)
    set!(land_fraction, (λ, φ) -> λ < 2 ? 0 : 1)
    land = SlabLand(surface_grid; area_fraction = land_fraction)
    set!(land; T = 290, M = 150)

    atmosphere = PrescribedAtmosphere(surface_grid; surface_layer_height = 10, boundary_layer_height = 512)
    fill!(parent(atmosphere.temperature), 285.0)
    fill!(parent(atmosphere.specific_humidity), 0.005)
    fill!(parent(atmosphere.velocities.u), 8.0)
    fill!(parent(atmosphere.pressure), 101325.0)
    fill!(parent(atmosphere.precipitation_flux.rain), 1e-3)

    rivers = RoutedRivers(land, ocean; network = RiverNetwork(synthetic_drainage_direction(arch); resolution = 2))
    model  = EarthSystemModel((; atmosphere, land, rivers, ocean))
    time_step!(model, 60)

    # The bucket is full, so the rain runs off, and the ocean receives it at its next step
    received = model.exchanger.boundaries.ocean.rivers.runoff
    shed     = total_water(Field(runoff(land) * land_fraction), surface_grid, 1)
    @test received === rivers.runoff
    @test shed > 0
    @test total_water(received, ocean_grid, 2) ≈ shed rtol = 1e-4
end
