include("runtests_setup.jl")

using CDSAPI  # activates NumericalEarthCDSAPIExt (the EWDS request path)

using NumericalEarth.DataWrangling: BoundingBox
using NumericalEarth.DataWrangling.GloFAS: GloFASStaticMaps
using Oceananigans.Units: kilometers

# The lower Amazon, as in the ERA5/GloFAS example: the Amazon is the only river above 10⁵ m³ s⁻¹.
@testset "GloFASPrescribedRivers routes the Amazon [$arch]" for arch in test_architectures
    region = BoundingBox(longitude = (-53, -45), latitude = (-2, 5))
    ocean_grid = LatitudeLongitudeGrid(arch; size = (16, 14, 1), longitude = region.longitude,
                                       latitude = region.latitude, z = (-100, 0))
    date = DateTime(2004, 12, 27)

    # Discharge at each river mouth of a GloFASPrescribedRivers
    function mouth_discharge(; kw...)
        rivers = GloFASPrescribedRivers(ocean_grid; start_date = date, end_date = date + Day(1), region, kw...)
        routing = rivers.river_routing.rivers
        discharge = Array(interior(rivers.freshwater_flux.rivers[1], :, :, 1))
        mouths = unique(zip(Array(routing.contribution_outlet_i), Array(routing.contribution_outlet_j)))
        return [discharge[i, j] for (i, j) in mouths]
    end

    near = mouth_discharge(maximum_coastal_distance = 6kilometers)   # about one 0.05° cell
    far = mouth_discharge()                                          # the default, 100 km

    @test maximum(far) > 1e5
    @test length(far) > length(near)
    @test sum(far) > sum(near)
end

# The river network of GloFAS's drainage directions sends four great rivers to their mouths.
@testset "GloFAS's river network follows great rivers to their mouths" begin
    network = RiverNetwork(Field(Metadatum(:drainage_direction; dataset = GloFASStaticMaps())))
    grid    = network.grid
    Nx      = size(grid, 1)
    λ₁, λ₂  = Oceananigans.Grids.x_domain(grid)
    φ₁, φ₂  = Oceananigans.Grids.y_domain(grid)

    # A point inside each basin, and its mouth
    rivers = (Amazon  = ((-60.0, -3.1), (-50.7, -0.4)),
              Congo   = ((25.2, 0.5),   (12.5, -6.1)),
              Ob      = ((82.9, 55.0),  (69.8, 66.5)),
              Yenisei = ((92.9, 56.0),  (83.3, 71.0)))

    for (name, ((λ, φ), (mouth_λ, mouth_φ))) in pairs(rivers)
        i = floor(Int, (λ - λ₁) / (λ₂ - λ₁) * Nx) + 1
        j = floor(Int, (φ - φ₁) / (φ₂ - φ₁) * size(grid, 2)) + 1
        m = argmax(network.fraction[i + (j - 1) * Nx, :])
        @test isapprox(network.mouths.λ[m], mouth_λ; atol = 0.5)
        @test isapprox(network.mouths.φ[m], mouth_φ; atol = 0.5)
    end
end
