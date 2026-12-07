# Conservative regridding between the columns of a Gaussian grid and the 360 × 180 exchange grid:
# global integrals, constants and bounds are kept, both ways, and vectors come back.
#
#   julia --project=<env with Breeze, SpeedyWeather, NumericalEarth> test_ring_column_regridder.jl [GPU]

using Oceananigans, Breeze, NumericalEarth, Test
using SpeedyWeather: SpeedyWeather
using Oceananigans.Operators: Azᶜᶜᶜ
using Breeze.HydrostaticEquations: spectral_column_grid

const Adapter = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
isdefined(Adapter, :RingColumnRegridder) ||
    Base.include(Adapter, joinpath(pkgdir(NumericalEarth), "ext", "NumericalEarthBreezeExt", "ring_column_regridder.jl"))

host(field) = Float64.(Array(interior(field))[:, :, 1])

function test_regridder(arch, FT, truncation, ring_grid)
    radius = 6.371229e6
    columns = spectral_column_grid(arch, FT; truncation, σ_faces = [1, 0.5, 0], ring_grid, radius)
    exchange = LatitudeLongitudeGrid(arch, FT; size = (360, 180), halo = (5, 5), longitude = (0, 360), latitude = (-90, 90),
                                     radius, topology = (Periodic, Bounded, Flat))
    regridder = Adapter.RingColumnRegridder(columns, exchange)
    ϵ = 20 * eps(FT)

    N = size(columns, 1)
    column_area = Float64.(Array(parent(columns.Azᶜᶜᵃ)))[:, 1]
    exchange_area = host(Field(KernelFunctionOperation{Center, Center, Nothing}(Azᶜᶜᶜ, exchange)))
    λ = Float64.(Array(parent(columns.λᶜᶜᵃ)))[:, 1]
    φ = Float64.(Array(parent(columns.φᶜᶜᵃ)))[:, 1]
    function on_columns(values)
        field = Field{Center, Center, Nothing}(columns)
        interior(field) .= Oceananigans.on_architecture(arch, reshape(FT.(values), N, 1, 1))
        return field
    end
    column_integral(f) = sum(host(f)[:, 1] .* column_area)
    exchange_integral(f) = sum(host(f) .* exchange_area)

    # The cells of the columns tile the sphere
    @test sum(column_area) ≈ 4π * radius^2 rtol = ϵ
    @test sum(exchange_area) ≈ 4π * radius^2 rtol = ϵ

    f(λ, φ) = 2 + cosd(φ)^2 * sind(3λ) + sind(φ)
    c = on_columns(f.(λ, φ))
    e = Field{Center, Center, Nothing}(exchange)

    # Columns to exchange grid: integral and bounds
    Adapter.regrid_to_exchange!(e, regridder, c)
    @test exchange_integral(e) ≈ column_integral(c) rtol = ϵ
    @test minimum(host(e)) ≥ minimum(host(c)) - ϵ
    @test maximum(host(e)) ≤ maximum(host(c)) + ϵ

    # Exchange grid to columns: integral, bounds, and a smooth field comes back
    set!(e, f)
    c′ = Field{Center, Center, Nothing}(columns)
    Adapter.regrid_to_columns!(c′, regridder, e)
    @test column_integral(c′) ≈ exchange_integral(e) rtol = ϵ
    @test minimum(host(c′)) ≥ minimum(host(e)) - ϵ
    @test maximum(host(c′)) ≤ maximum(host(e)) + ϵ
    @test maximum(abs, host(c′)[:, 1] .- f.(λ, φ)) < (truncation ≥ 63 ? 0.02 : 0.15)

    # A sign-changing flux with zero mean keeps its (small) integral
    set!(e, (λ, φ) -> sind(λ) * cosd(φ) + 1e-3)
    Adapter.regrid_to_columns!(c′, regridder, e)
    @test column_integral(c′) ≈ exchange_integral(e) atol = ϵ * 4π * radius^2

    # Constants
    fill!(c, 3)
    Adapter.regrid_to_exchange!(e, regridder, c)
    @test all(x -> isapprox(x, 3; rtol = ϵ), host(e))
    fill!(e, 3)
    Adapter.regrid_to_columns!(c′, regridder, e)
    @test all(x -> isapprox(x, 3; rtol = ϵ), host(c′))

    # A solid-body rotation about a tilted axis, as eastward and northward components
    u(λ, φ) = 10 * (cosd(φ) * cosd(40) + sind(φ) * cosd(λ) * sind(40))
    v(λ, φ) = -10 * sind(λ) * sind(40)
    uᶜ, vᶜ = on_columns(u.(λ, φ)), on_columns(v.(λ, φ))
    uᵉ, vᵉ = Field{Center, Center, Nothing}(exchange), Field{Center, Center, Nothing}(exchange)
    Adapter.regrid_to_exchange!((uᵉ, vᵉ), regridder, (uᶜ, vᶜ))
    λᵉ = Array(λnodes(exchange, Center(), Center(), Center()))
    φᵉ = Array(φnodes(exchange, Center(), Center(), Center()))
    tolerance = truncation ≥ 63 ? 0.4 : 1.2   # of 10 m s⁻¹: the wind is constant in each column
    @test maximum(abs, host(uᵉ) .- [u(λ, φ) for λ in λᵉ, φ in φᵉ]) < tolerance
    @test maximum(abs, host(vᵉ) .- [v(λ, φ) for λ in λᵉ, φ in φᵉ]) < tolerance

    set!(uᵉ, u)
    set!(vᵉ, v)
    Adapter.regrid_to_columns!((uᶜ, vᶜ), regridder, (uᵉ, vᵉ))
    @test maximum(abs, host(uᶜ)[:, 1] .- u.(λ, φ)) < 0.05
    @test maximum(abs, host(vᶜ)[:, 1] .- v.(λ, φ)) < 0.05

    return nothing
end

architectures = "GPU" in ARGS ? ((CPU(), Float64), (GPU(), Float32)) : ((CPU(), Float64),)

@testset "RingColumnRegridder [$(nameof(typeof(arch))), $FT, T$truncation, $ring_grid]" for (arch, FT) in architectures,
        truncation in (21, 63), ring_grid in (:octahedral, :full)
    test_regridder(arch, FT, truncation, ring_grid)
end
