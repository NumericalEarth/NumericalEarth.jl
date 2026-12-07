# A small AMIP-like coupled model with Breeze's moist HydrostaticSpectralDynamics, for the tests of the
# spectral-column adapter: mixed-phase one-moment microphysics, TKE mixing, radiation on the columns, and on a
# 360 × 180 exchange grid the PCMDI sea surface temperature and sea ice and a slab land with a bucket, built as
# the Yin-Yang AMIP driver builds them (amip_common_perf4_land2.jl: couple_to_prescribed_surfaces, slab_land_setup).

using Oceananigans, Breeze, NumericalEarth, CloudMicrophysics, Dates, Printf, Statistics
using SpeedyWeather: SpeedyWeather   # provides the spectral transforms of HydrostaticSpectralDynamics
using RRTMGP, ClimaComms   # Breeze's gray radiation
using Oceananigans.Units: Time
using Oceananigans.OutputReaders: Clamp
using Oceananigans.TimeSteppers: time_step!, update_state!, Clock
using Breeze.HydrostaticEquations: spectral_column_grid
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization
using NumericalEarth.Radiations: SurfaceRadiationProperties

const Adapter = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
if !isdefined(Adapter, :SpectralColumnExchange)
    for file in ("breeze_yin_yang_moist_hydrostatic_atmosphere.jl", "breeze_yin_yang_compressible_atmosphere.jl",
                 "ring_column_regridder.jl", "breeze_spectral_column_atmosphere.jl")
        Base.include(Adapter, joinpath(pkgdir(NumericalEarth), "ext", "NumericalEarthBreezeExt", file))
    end
end

# SHIM (decision D4 of the hsdamip session; remove when Breeze holds hsd's 10f235db): the stage sedimentation of the
# mixed-phase scheme needs the stage weights of the exponential stepper, which this Breeze tree does not define.
const SpectralExtension = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
if !hasmethod(Breeze.HydrostaticEquations.stage_tendency_weights, Tuple{SpectralExtension.ExponentialMultirateInfinitesimalStep})
    @eval SpectralExtension function HydrostaticEquations.stage_tendency_weights(ts::ExponentialMultirateInfinitesimalStep)
        (; α, β, γ) = ts.tableau
        b = zeros(eltype(β), 3, 3)
        for i in 1:3, j in 1:i
            b[i, j] = β[i, j]
            for l in j:i-1
                b[i, j] += (α[i, l] + γ[i, l]) * b[l, j]
            end
        end
        return (b[3, 1], b[3, 2], b[3, 3])
    end
    println("SHIM stage_tendency_weights for the exponential stepper")
end

const earth = (g = 9.80616, Rᵈ = 287.0, a = 6.371229e6, p₀ = 1e5, cᵖ = 1004.5)
const surface_optics = (ocean_albedo = 0.05, ocean_emissivity = 0.97, sea_ice_albedo = 0.7, sea_ice_emissivity = 1.0)
const land_parameters = (dry_heat_capacity = 1480 * 1500 * 0.5, maximum_water_storage = 150.0, critical_saturation = 0.75,
                         initial_water_storage = 75.0, emissivity = 0.97)

time_origin(start_date) = Dates.firstdayofmonth(start_date) - Dates.Month(1)
seconds_since(origin, date) = Dates.value(date - origin) / 1000

function pcmdi_series(name, exchange_grid, origin, end_date)
    dates = origin : Dates.Month(1) : (Dates.firstdayofmonth(end_date) + Dates.Month(1))
    metadata = Metadata(name; dataset = PCMDIAMIPBoundaryConditions(), dates = (first(dates), last(dates)))
    return FieldTimeSeries(metadata, exchange_grid; time_indexing = Clamp())
end

# Hybrid faces from the ground up: σ below, pressure above, top at `top_pressure`
function smoke_levels(Nz; top_pressure = 200.0)
    σ = [(1 - k / Nz)^1.5 for k in 0:Nz]
    return PressureLevelVerticalDiscretization(top_pressure .* (1 .- σ), σ)
end

function levels_from_file(file)
    rows = [split(line) for line in readlines(file)[2:end] if !isempty(strip(line))]
    A = [parse(Float64, row[3]) for row in rows]
    B = [parse(Float64, row[4]) for row in rows]
    return PressureLevelVerticalDiscretization(A, B; gravitational_acceleration = earth.g)
end

# A resting atmosphere, moist and near saturation at low levels in the tropics, so that it rains within a few steps
function set_smoke_state!(model)
    dynamics = model.dynamics
    set!(model; pˢ = earth.p₀, θ = 300)
    grid = model.grid
    arch = Oceananigans.Architectures.architecture(grid)
    p = Array(interior(dynamics.pressure))
    Π = Array(interior(dynamics.exner_function))
    φ = reshape(Array(parent(grid.φᶜᶜᵃ)), :, 1, 1)
    T = max.((270 .+ 30 .* cosd.(φ) .^ 2) .* (p ./ earth.p₀) .^ 0.19, 205)
    q = (4e-3 .+ 16e-3 .* cosd.(φ) .^ 4) .* (p ./ earth.p₀) .^ 3
    FT = eltype(grid)
    set!(model; θ = Oceananigans.Architectures.on_architecture(arch, FT.(T ./ Π)), qᵗ = Oceananigans.Architectures.on_architecture(arch, FT.(q)))
    return nothing
end

function build_coupled(; arch = CPU(), FT = Float64, truncation = 21, z = smoke_levels(10), mixing = true,
                         radiation = :gray, radiation_interval = 2, land = true, sea_ice = true,
                         start_date = DateTime(1979, 1, 1), days = 5, radiation_kw = (;), set_state! = set_smoke_state!)
    grid = spectral_column_grid(arch, FT; truncation, z, radius = earth.a)
    constants = Breeze.ThermodynamicConstants(FT; gravitational_acceleration = earth.g, dry_air_molar_mass = 8.314462618 / earth.Rᵈ,
                                              dry_air_heat_capacity = earth.cᵖ)
    solver = FT == Float64 ? SecantSolver(FT; abstol = 1e-11, maxiter = 50) : SecantSolver(FT; abstol = 1e-4, maxiter = 20)
    microphysics_extension = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
    microphysics = microphysics_extension.OneMomentCloudMicrophysics(FT;
        cloud_formation = SaturationAdjustment(FT; equilibrium = MixedPhaseEquilibrium(FT), solver))

    atmosphere = atmosphere_simulation(grid; dynamics = HydrostaticSpectralDynamics(FT; surface_pressure = earth.p₀, standard_pressure = earth.p₀),
                                       microphysics, thermodynamic_constants = constants, coriolis = nothing,
                                       tracers = mixing ? (:ρe,) : (),
                                       formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()),
                                       timestepper = :ExponentialMultirateInfinitesimalStep, initialize = false)
    model = atmosphere.model
    set_state!(model)

    origin = time_origin(start_date)
    t₀ = seconds_since(origin, start_date)
    end_date = start_date + Dates.Day(days + 45)
    model.clock.time = t₀
    TT = typeof(model.clock.time)

    mixing && Adapter.spectral_column_turbulent_mixing!(atmosphere)
    column_radiation = radiation === :none ? nothing :
        Adapter.spectral_column_radiation!(atmosphere, radiation === :gray ? Breeze.GrayOptics() : radiation;
                                           surface_optics, interval = radiation_interval,
                                           solar_position = ApparentSolarPosition(; epoch = origin), radiation_kw...)

    exchange_grid = LatitudeLongitudeGrid(arch, FT; size = (360, 180), halo = (5, 5), longitude = (0, 360),
                                          latitude = (-90, 90), radius = earth.a, topology = (Periodic, Bounded, Flat))

    sst = pcmdi_series(:sea_surface_temperature, exchange_grid, origin, end_date)
    ocean = PrescribedOcean(exchange_grid, sst.times; sea_surface_temperature = sst, clock = Clock{TT}(time = t₀))

    sea_ice_component = nothing
    if sea_ice
        ice = pcmdi_series(:sea_ice_concentration, exchange_grid, origin, end_date)
        sea_ice_component = PrescribedSeaIce(exchange_grid, ice.times; concentration = ice, clock = Clock{TT}(time = t₀))
    end

    land_keywords = (;)
    land_surface = nothing
    land_setup = nothing
    if land
        p = land_parameters
        ocean_fraction = Field{Center, Center, Nothing}(exchange_grid)
        set!(ocean_fraction, Metadatum(:sea_area_fraction; dataset = PCMDIAMIPBoundaryConditions()))
        ℵ = interior(ocean_fraction)
        ℵ .= ifelse.(isfinite.(ℵ), clamp.(ℵ, zero(FT), one(FT)), one(FT))   # a cell without a value is sea
        slab = SlabLand(exchange_grid; energy = SlabEnergy(FT; dry_heat_capacity = p.dry_heat_capacity),
                        hydrology = BucketHydrology(FT; maximum_water_storage = p.maximum_water_storage), clock = Clock{TT}(time = t₀))
        set!(slab; T = sst[Time(t₀)], M = p.initial_water_storage)
        albedo = Field{Center, Center, Nothing}(exchange_grid)
        Adapter.snow_proxy_land_albedo!(albedo, slab.temperature)
        land_surface = SurfaceRadiationProperties(albedo, FT(p.emissivity))
        interface_state = (temperature = BulkTemperature(),
                           specific_humidity = FractionalHumidity(efficiency = CriticalSaturation(FT(p.critical_saturation))))
        land_keywords = (land = slab, ocean_fraction, atmosphere_land_interface_state = interface_state)
        land_setup = (; land = slab, ocean_fraction, albedo)
    end

    prescribed_radiation = PrescribedRadiation(exchange_grid;
                                               ocean_surface = SurfaceRadiationProperties(surface_optics.ocean_albedo, surface_optics.ocean_emissivity),
                                               sea_ice_surface = SurfaceRadiationProperties(surface_optics.sea_ice_albedo, surface_optics.sea_ice_emissivity),
                                               land_surface, clock = Clock{TT}(time = t₀))

    coupled = EarthSystemModel(; radiation = prescribed_radiation, atmosphere, sea_ice = sea_ice_component, ocean,
                                 clock = Clock{TT}(time = t₀), land_keywords...)

    # The surfaces start from the radiation of the initial state
    if !isnothing(column_radiation)
        for pass in 1:2
            Adapter.solve_radiation!(column_radiation, coupled.atmosphere.model)
            update_state!(coupled)
        end
    end

    return (; coupled, model = coupled.atmosphere.model, exchange = Adapter.exchange_of(coupled.atmosphere.model),
              exchange_grid, land_setup, origin)
end

# Between coupling steps, as the driver does: the land albedo follows the slab temperature
function coupled_step!(run, Δt)
    time_step!(run.coupled, Δt)
    isnothing(run.land_setup) || Adapter.snow_proxy_land_albedo!(run.land_setup.albedo, run.land_setup.land.temperature)
    return nothing
end

exchange_area(grid) = Array(interior(Field(KernelFunctionOperation{Center, Center, Nothing}(Oceananigans.Operators.Azᶜᶜᶜ, grid))))[:, :, 1]
exchange_integral(field, area) = sum(Float64.(Array(interior(field))[:, :, 1]) .* area)
