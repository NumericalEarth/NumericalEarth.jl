include("runtests_setup.jl")

using ConservativeRegridding
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Operators: extrinsic_vector, intrinsic_vector
using Oceananigans.OrthogonalSphericalShellGrids: TripolarGrid
using NumericalEarth: UnstructuredSurfaceGrid
using NumericalEarth.EarthSystemModels: exchange_grid, turned, onto_exchange_grid, interpolate_values!

surface_grid(arch, FT = Float64; size = (12, 8), longitude = (0, 360), latitude = (-60, 60)) =
    LatitudeLongitudeGrid(arch, FT; size, longitude, latitude, topology = (Periodic, Bounded, Flat))

surface_field(grid, f) = (field = Field{Center, Center, Nothing}(grid); set!(field, f); fill_halo_regions!(field); field)

@testset "Coupler infrastructure" begin
    @testset "One grid is its own exchange grid" begin
        grid = surface_grid(CPU())
        exchange, regridders = exchange_grid((grid, grid))
        @test exchange === grid
        @test regridders == (nothing, nothing)
    end

    @testset "Onto an exchange grid of two grids and back" begin
        grids = (surface_grid(CPU(); size = (12, 8), latitude = (-80, 80)),
                 surface_grid(CPU(); size = (7, 5), longitude = (10, 370), latitude = (-80, 80)))
        exchange, regridders = exchange_grid(grids)
        @test exchange isa UnstructuredSurfaceGrid

        for (grid, regridder) in zip(grids, regridders)
            F       = surface_field(grid, (λ, φ) -> 2 + cosd(λ) * cosd(φ))
            on_grid = onto_exchange_grid((; F), grid, exchange, regridder.interpolation_indices)
            interpolate_values!(on_grid, exchange)
            regridded = Field{Center, Center, Nothing}(grid)
            ConservativeRegridding.regrid!(regridded, regridder.to_grid, on_grid.F)

            # The halos the regridding writes are those the halo filling writes.
            filled = Field{Center, Center, Nothing}(grid)
            interior(filled) .= interior(regridded)
            fill_halo_regions!(filled)
            @test interior(regridded) ≈ interior(F)
            @test parent(regridded) ≈ parent(filled)
        end
    end

    @testset "Vectors turned to a tripolar grid's directions and back" begin
        grid = TripolarGrid(size = (40, 40, 1), z = (-1, 0))
        u    = surface_field(grid, (λ, φ) -> cosd(φ))
        v    = surface_field(grid, (λ, φ) -> sind(λ) / 2)
        x, y = turned(grid, intrinsic_vector, u, v)
        U, V = turned(grid, extrinsic_vector, Field(x), Field(y))
        @test interior(Field(U)) ≈ interior(u)
        @test interior(Field(V)) ≈ interior(v)
    end
end
