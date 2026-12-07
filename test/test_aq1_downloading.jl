include("runtests_setup.jl")

using NumericalEarth.DataWrangling: native_grid

# Network-gated; downloads the 4 MB Aq1 file once.
@testset "Aq1 Antarctica download" begin
    dataset = Aq1Antarctica()
    # Thwaites Glacier catchment
    region = ProjectedBoundingBox(x = (-1.6e6, -1.2e6), y = (-6e5, -2e5))

    heat_flux, error = [Array(interior(Field(Metadatum(name; dataset, region)), :, :, 1))
                        for name in (:geothermal_heat_flux, :geothermal_heat_flux_error)]
    grid = native_grid(Metadatum(:geothermal_heat_flux; dataset, region))

    @test size(heat_flux) == (size(grid, 1), size(grid, 2))
    land = isfinite.(heat_flux)
    @test count(land) > length(land) / 2
    @test all(0.03 .< heat_flux[land] .< 0.25)
    @test all(0 .< error[land] .< 0.1)
    @show extrema(heat_flux[land])
end
