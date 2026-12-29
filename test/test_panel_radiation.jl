using JLD2, Statistics, Test

# Between radiation solves, changing skin temperature adds a multiple of Δ(T⁴)
# to each longwave flux. With a stale atmosphere, outgoing longwave radiation
# is therefore affine in surface emission, even when both vary substantially.
function atmospheric_longwave_signal(surface, outgoing)
    x = surface .- mean(surface; dims=1)
    y = outgoing .- mean(outgoing; dims=1)
    variance = sum(abs2, x; dims=1)
    slope = sum(x .* y; dims=1) ./ max.(variance, eps(Float64))
    residual = y .- slope .* x
    return median(sqrt.(mean(abs2, residual; dims=1)))
end

@testset "Distinguish atmospheric radiation from changing surface emission" begin
    # Two columns with different transmission. The first has a constant surface.
    surface = [300.0 310; 300 320; 300 330; 300 340]
    outgoing = 180 .+ surface .* [0.1 0.2]
    @test atmospheric_longwave_signal(surface, outgoing) ≈ 0 atol=1e-12
    outgoing .+= [1, -1, -1, 1]
    @test atmospheric_longwave_signal(surface, outgoing) ≈ 1
end

# For a time-evolving coupled weather run with subhourly radiation solves:
# NUMERICALEARTH_VERIFY_DIR=... julia --project=test test/test_panel_radiation.jl
if haskey(ENV, "NUMERICALEARTH_VERIFY_DIR")
    @testset "First six hours of coupled radiation" begin
        dir = ENV["NUMERICALEARTH_VERIFY_DIR"]
        frames = map(0:6) do h
            path = joinpath(dir, "atm2d_h$(lpad(h, 4, '0')).jld2")
            jldopen(path) do f
                @test f["lead_seconds"] == 3600h
                (; surface=f["lw_up_sfc_acc"], outgoing=f["lw_up_toa_acc"],
                   incoming=f["lw_dn_sfc_acc"], skin=f["T_skin"])
            end
        end

        @test size(first(frames).skin, 3) == 6
        @testset "Panel $r" for r in 1:6
            series(key) = stack(frame -> vec(getproperty(frame, key)[:, :, r]), frames; dims=1)
            flux(key) = diff(Float64.(series(key)); dims=1) ./ 3600
            # 0.01 W/m² clears the rounding noise in differenced Float32 accumulations.
            @test atmospheric_longwave_signal(flux(:surface), flux(:outgoing)) > 0.01
            @test median(std(flux(:incoming); dims=1)) > 0.01
            @test median(std(series(:skin); dims=1)) > 0.01 # K
        end
    end
end
