include("runtests_setup.jl")

using ConservativeRegridding
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Grids: halo_size
using NumericalEarth: UnstructuredGrid
using NumericalEarth.EarthSystemModels: exchange_grid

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

    latitude_longitude_grids = (surface_grid(CPU(); size = (12, 8), latitude = (-80, 80)),
                                surface_grid(CPU(); size = (7, 5), longitude = (10, 370), latitude = (-80, 80)))
    tripolar_and_latitude_longitude_grids = (TripolarGrid(size = (40, 40, 1), z = (-1, 0)), surface_grid(CPU(); latitude = (-80, 80)))
    pole_to_pole_grids = (surface_grid(CPU(); size = (12, 8), latitude = (-90, 90)),
                          surface_grid(CPU(); size = (7, 5), longitude = (10, 370), latitude = (-90, 90)))

    @testset "An exchange grid of two grids: a field regridded from it" for grids in (latitude_longitude_grids,
                                                                                       tripolar_and_latitude_longitude_grids,
                                                                                       pole_to_pole_grids)
        exchange, regridders = exchange_grid(grids)
        @test exchange isa UnstructuredGrid

        for (grid, regridder) in zip(grids, regridders)
            F           = surface_field(grid, (λ, φ) -> 2 + cosd(λ) * cosd(φ))
            on_exchange = Field{Center, Center, Nothing}(exchange)
            for (n, (i, j)) in enumerate(regridder.interpolation_indices)
                if i > 0 # A piece outside the grid keeps zero
                    on_exchange[n, 1, 1] = F[i, j, 1]
                end
            end
            regridded = Field{Center, Center, Nothing}(grid)
            ConservativeRegridding.regrid!(regridded, regridder.to_grid, on_exchange)

            filled = Field{Center, Center, Nothing}(grid)
            interior(filled) .= interior(regridded)
            fill_halo_regions!(filled)
            @test interior(regridded) ≈ interior(F)

            Ny, Hy = size(grid, 2), halo_size(grid)[2]
            if grids === pole_to_pole_grids
                # Beyond a pole the filling computes the halos, and the regridding leaves them at zero
                @test parent(regridded)[:, Hy+1:Ny+Hy, 1] ≈ parent(filled)[:, Hy+1:Ny+Hy, 1]
                @test all(iszero, parent(regridded)[:, [1:Hy; Ny+Hy+1:Ny+2Hy], 1])
            else
                # The halos the regridding writes are those the halo filling writes
                @test parent(regridded) ≈ parent(filled)
            end
        end
    end
end
