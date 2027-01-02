include("runtests_setup.jl")

using NumericalEarth.DataWrangling: native_times
using Oceananigans.OutputReaders: Cyclical
using Oceananigans.Units: Time
using Dates: DateTime, Hour, Millisecond

# A synthetic monthly series whose n-th sample holds the value n everywhere, so that a reading
# between samples is its interpolation weight.
function ramp_metadata(name = :temperature)
    metadata = Metadata(name; dataset = SyntheticAtmosphere(), dir = mktempdir())
    Downloads.download(metadata)
    for (n, metadatum) in enumerate(metadata)
        NCDataset(metadata_path(metadatum), "a") do ds
            ds[string(name)][:, :] .= n
        end
    end
    return metadata
end

seconds_since(date, start) = Dates.value(date - start) / 1000

@testset "A DateTime axis reads the instants the seconds axis does [$arch]" for arch in test_architectures
    metadata = ramp_metadata()
    seconds = FieldTimeSeries(metadata, arch; inpainting = nothing)
    calendar = FieldTimeSeries(metadata, arch; inpainting = nothing, time_type = DateTime)

    @test Array(calendar.times) == native_times(metadata, DateTime)
    @test first(native_times(metadata, DateTime)) == DateTime(2000, 1, 1)
    @test calendar.time_indexing isa Cyclical{Millisecond}

    # Halfway through a leap February, then a year on, where the series wraps around
    for date in (DateTime(2000, 2, 15, 12), DateTime(2001, 1, 1))
        from_calendar = Array(interior(calendar[Time(date)]))
        from_seconds = Array(interior(seconds[Time(seconds_since(date, DateTime(2000, 1, 1)))]))
        @test from_calendar == from_seconds
    end

    @test all(Array(interior(calendar[Time(DateTime(2000, 2, 15, 12))])) .== 2.5)
end

@testset "A calendar prescribed atmosphere drives a calendar coupled model [$arch]" for arch in test_architectures
    t₀ = DateTime(2000, 1, 1)
    atmosphere = synthetic_prescribed_atmosphere(arch; time_type = DateTime)
    @test atmosphere.clock.time == t₀

    grid = LatitudeLongitudeGrid(arch; size = (8, 8, 1), z = (-100, 0), latitude = (-80, 80),
                                 longitude = (0, 360), halo = (6, 6, 4))
    ocean = ocean_simulation(grid; closure = nothing, clock = Clock(time = t₀))
    set!(ocean.model, T = 20, S = 35)
    model = OceanOnlyModel(ocean; atmosphere)
    @test model.clock.time == t₀

    simulation = Simulation(model; Δt = 3600, stop_time = t₀ + Hour(2))
    run!(simulation)

    @test model.clock.iteration == 2
    @test model.clock.time == t₀ + Hour(2)
    @test model.atmosphere.clock.time == t₀ + Hour(2)
    @test model.ocean.model.clock.time == t₀ + Hour(2)
end
