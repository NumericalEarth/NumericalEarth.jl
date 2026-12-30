include("runtests_setup.jl")

using NumericalEarth.Radiations: SeaIceAlbedo
using NumericalEarth.EarthSystemModels.InterfaceComputations: surface_albedo

# The albedo of ice of thickness `hi` under snow of thickness `hs` at surface temperature `Ts` (°C)
function sea_ice_albedo(α, hi, hs, Ts)
    point  = (λ = 0.0, φ = 80.0, t = 0.0)
    inputs = (; lower = (ice_thickness = hi, snow_thickness = hs))
    return surface_albedo(α, point, Ts + 273.15, inputs)
end

@testset "SeaIceAlbedo" begin
    @testset "Constructor" begin
        α = SeaIceAlbedo()
        @test α isa SeaIceAlbedo{Float64}
        @test α.ice_albedo == 0.54
        @test α.snow_albedo == 0.83
        @test α.ocean_albedo == 0.06
        @test SeaIceAlbedo(Float32) isa SeaIceAlbedo{Float32}
    end

    α = SeaIceAlbedo()

    # Thick ice well below melting: the cold bare-ice albedo
    @test sea_ice_albedo(α, 2.0, 0.0, -20.0) ≈ 0.54

    # Snow deeper than `minimum_snow_depth`: the snow albedo
    @test sea_ice_albedo(α, 2.0, 0.1, -20.0) ≈ 0.83

    # Melting bare ice: reduced by `ice_melt_reduction`
    @test sea_ice_albedo(α, 2.0, 0.0, 0.0) ≈ 0.54 - 0.075

    # No ice: the ocean albedo
    @test sea_ice_albedo(α, 0.0, 0.0, -10.0) ≈ 0.06

    # Snow of half `minimum_snow_depth` covers half the ice
    @test sea_ice_albedo(α, 2.0, 0.01, -20.0) ≈ 0.5 * 0.83 + 0.5 * 0.54
end
