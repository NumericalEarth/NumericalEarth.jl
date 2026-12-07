# Coupled smoke of the spectral-column adapter: a moist HydrostaticSpectralDynamics atmosphere (mixed-phase 1M, TKE,
# gray radiation) over the PCMDI ocean and sea ice and a slab land, a few coupling steps. Checks that
# the state stays finite, that the water of the atmosphere closes against the ledger of the exchange, and that
# the fluxes and the precipitation keep their global integrals between the grids.
#
#   julia --project=<env> test_coupled_smoke.jl [arch=CPU|GPU] [FT=Float64|Float32] [truncation=21] [levels=<file>|10]
#                                               [steps=12] [dt=1200] [mixing=true|false] [radiation=gray|none]

include(joinpath(@__DIR__, "coupled_setup.jl"))
using Test

options = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
option(name, default) = get(options, name, default)
arch = option("arch", "CPU") == "GPU" ? (@eval using CUDA; GPU()) : CPU()
FT = option("FT", "Float64") == "Float32" ? Float32 : Float64
truncation = parse(Int, option("truncation", "21"))
levels = option("levels", "10")
z = isfile(levels) ? levels_from_file(levels) : smoke_levels(parse(Int, levels))
steps = parse(Int, option("steps", "12"))
Δt = parse(Float64, option("dt", "1200"))
mixing = option("mixing", "true") == "true"
radiation = Symbol(option("radiation", "gray"))
label = "$(nameof(typeof(arch))) $FT T$truncation L$(length(z.pressure_coefficient) - 1) mixing=$mixing radiation=$radiation"

build_seconds = @elapsed run = build_coupled(; arch, FT, truncation, z, mixing, radiation)
(; coupled, model, exchange, exchange_grid, land_setup) = run
println("SMOKE ", label, " built in ", round(build_seconds, digits = 1), " s: ", summary(exchange),
        " | ", summary(coupled.interfaces.exchanger.atmosphere.regridder.regridder))

area = exchange_area(exchange_grid)
column_area = reshape(Float64.(Array(parent(model.grid.Azᶜᶜᵃ))), :)
column_integral(field) = sum(Float64.(Array(interior(field))[:, 1, 1]) .* column_area)
land_fraction = 1 .- Float64.(Array(interior(land_setup.ocean_fraction))[:, :, 1])
land_water() = sum(Float64.(Array(interior(land_setup.land.water_storage))[:, :, 1]) .* area .* land_fraction)
net = Adapter.surface_fluxes(exchange)
exchanger = coupled.interfaces.exchanger.atmosphere
assembled = exchanger.regridder.latitude_longitude

budget₀ = Adapter.global_water_budget(model)
residual(b) = (b.water - budget₀.water) - (b.evaporation - budget₀.evaporation) + (b.precipitation - budget₀.precipitation)
closure_tolerance = FT == Float64 ? 1e-11 : 2e-6
transfer_tolerance = FT == Float64 ? 1e-12 : 1e-5
worst = Ref(0.0)

@testset "Coupled smoke [$label]" begin
    for step in 1:steps
        seconds = @elapsed coupled_step!(run, Δt)
        b = Adapter.global_water_budget(model)

        # The fluxes on the columns are those assembled on the exchange grid, and the land's rain is the columns'
        vapor_columns, vapor_exchange = column_integral(net.vapor_flux), exchange_integral(assembled.water_vapor, area)
        heat_columns, heat_exchange = column_integral(net.sensible_heat_flux), exchange_integral(assembled.sensible_heat, area)
        rain_columns, rain_exchange = column_integral(exchange.precipitation.total), exchange_integral(exchanger.state.Jʳⁿ, area)
        scale(f) = sum(abs, Float64.(Array(interior(f))[:, :, 1]) .* area)
        worst[] = max(worst[], abs(residual(b)) / budget₀.water)

        @printf("SMOKE_STEP %3d %.2f s | W %.9e kg  E %.5e  P %.5e  residual/W %.2e | vapor flux columns/exchange - 1 %.1e  heat %.1e  rain %.1e | T₁ %.1f..%.1f K  pˢ %.0f..%.0f Pa  max|u| %.1f | land water %.9e\n",
                step, seconds, b.water, b.evaporation, b.precipitation, residual(b) / budget₀.water,
                (vapor_columns - vapor_exchange) / scale(assembled.water_vapor), (heat_columns - heat_exchange) / scale(assembled.sensible_heat),
                rain_exchange == 0 ? 0.0 : rain_columns / rain_exchange - 1,
                extrema(Array(interior(model.temperature, :, :, 1)))..., extrema(Array(interior(model.dynamics.surface_pressure)))...,
                maximum(abs, Array(interior(model.velocities.u))), land_water())

        @test all(isfinite, Array(interior(model.temperature)))
        @test abs(residual(b)) / budget₀.water < closure_tolerance
        @test abs(vapor_columns - vapor_exchange) ≤ transfer_tolerance * scale(assembled.water_vapor)
        @test abs(heat_columns - heat_exchange) ≤ transfer_tolerance * scale(assembled.sensible_heat)
        @test abs(rain_columns - rain_exchange) ≤ transfer_tolerance * abs(rain_columns)
    end

    final = Adapter.global_water_budget(model)
    @test final.evaporation != budget₀.evaporation   # the surfaces exchanged water with the air
    @test final.precipitation > 0                     # and it rained
    println("SMOKE_RESULT ", label, " steps=", steps, " worst |residual|/W = ", worst[], " (tolerance ", closure_tolerance, ")",
            " evaporation_kg=", final.evaporation, " precipitation_kg=", final.precipitation, " frozen_kg=", final.frozen_precipitation)

    # The ledger survives a restart
    state = deepcopy(Oceananigans.prognostic_state(exchange))   # on the CPU the saved data is the data of the field
    saved = Array(interior(exchange.ledger.evaporation))
    fill!(exchange.ledger.evaporation, 0)
    Oceananigans.restore_prognostic_state!(exchange, state)
    @test Array(interior(exchange.ledger.evaporation)) == saved
end
