include("runtests_setup.jl")

using NumericalEarth.Radiations: SeaIceAlbedo
using NumericalEarth.EarthSystemModels.InterfaceComputations: surface_albedo

# The albedo of ice `hi` meters thick under `hs` meters of snow at a surface temperature of `Ts` °C, as a coupling evaluates
# it from the ice's inputs and its surface temperature in kelvin.
albedo(α, hi, hs, Ts) = surface_albedo(α, nothing, Ts + 273.15, (; lower = (ice_thickness = hi, snow_thickness = hs)))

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

    # Ts = -20: fT = clamp((-20 - 0 + 1) / 1, 0, 1) = 0, so αi = 0.54; no thin-ice effect (fh = 1) and no snow (fs = 0)
    @test albedo(α, 2.0, 0.0, -20.0) ≈ 0.54

    # fs = clamp(0.1 / 0.02, 0, 1) = 1: the full snow albedo
    @test albedo(α, 2.0, 0.1, -20.0) ≈ 0.83

    # At the melting point fT = 1, so αi = 0.54 - 0.075
    @test albedo(α, 2.0, 0.0, 0.0) ≈ 0.54 - 0.075

    # Without ice, fh = 0: the ocean albedo
    @test albedo(α, 0.0, 0.0, -10.0) ≈ 0.06

    # Half the minimum snow depth: fs = 0.5
    @test albedo(α, 2.0, 0.01, -20.0) ≈ 0.5 * 0.83 + 0.5 * 0.54
end
