include("runtests_setup.jl")

using ConservativeRegridding
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Grids: halo_size
using Oceananigans.Operators: extrinsic_vector
using Oceananigans.OrthogonalSphericalShellGrids: TripolarGrid
using NumericalEarth: UnstructuredSurfaceGrid
using NumericalEarth.EarthSystemModels: exchange_grid, component_values, interpolate_values!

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

    @testset "An exchange grid of two grids: values interpolated to it, a field regridded from it" begin
        for latitude in ((-80, 80), (-90, 90))
            grids = (surface_grid(CPU(); size = (12, 8), latitude),
                     surface_grid(CPU(); size = (7, 5), longitude = (10, 370), latitude))
            exchange, regridders = exchange_grid(grids)
            @test exchange isa UnstructuredSurfaceGrid

            for (grid, regridder) in zip(grids, regridders)
                F       = surface_field(grid, (λ, φ) -> 2 + cosd(λ) * cosd(φ))
                on_grid = component_values((; F), grid, exchange, regridder.interpolation_indices)
                interpolate_values!(on_grid)
                regridded = Field{Center, Center, Nothing}(grid)
                ConservativeRegridding.regrid!(regridded, regridder.to_grid, on_grid.F)

                filled = Field{Center, Center, Nothing}(grid)
                interior(filled) .= interior(regridded)
                fill_halo_regions!(filled)
                @test interior(regridded) ≈ interior(F)

                Ny, Hy = size(grid, 2), halo_size(grid)[2]
                if latitude == (-80, 80)
                    # The halos the regridding writes are those the halo filling writes
                    @test parent(regridded) ≈ parent(filled)
                else
                    # Beyond a pole the filling computes the halos, and the regridding leaves them at zero
                    @test parent(regridded)[:, Hy+1:Ny+Hy, 1] ≈ parent(filled)[:, Hy+1:Ny+Hy, 1]
                    @test all(iszero, parent(regridded)[:, [1:Hy; Ny+Hy+1:Ny+2Hy], 1])
                end
            end
        end
    end

    @testset "A tripolar grid's vector reaches the exchange grid in geographic directions" begin
        tripolar             = TripolarGrid(size = (40, 40, 1), z = (-1, 0))
        exchange, regridders = exchange_grid((tripolar, surface_grid(CPU(); latitude = (-90, 90))))
        indices              = first(regridders).interpolation_indices

        u = surface_field(tripolar, (λ, φ) -> cosd(φ))
        v = surface_field(tripolar, (λ, φ) -> sind(λ) / 2)
        on_exchange = component_values((; x_velocity = u, y_velocity = v), tripolar, exchange, indices)
        interpolate_values!(on_exchange)

        east  = zeros(size(exchange, 1))
        north = zeros(size(exchange, 1))
        for n in 1:size(exchange, 1)
            i, j = indices[n]
            if i > 0 # A piece outside the tripolar grid receives zero
                east[n], north[n] = extrinsic_vector(i, j, 1, tripolar, u, v)
            end
        end
        @test vec(interior(on_exchange.x_velocity)) ≈ east
        @test vec(interior(on_exchange.y_velocity)) ≈ north
    end
end
