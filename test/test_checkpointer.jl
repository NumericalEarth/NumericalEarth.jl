include("runtests_setup.jl")

using Glob
using Oceananigans.OutputWriters: Checkpointer
using Oceananigans.TimeSteppers: reset!
using NumericalEarth.EarthSystemModels: components, AbstractPrescribedComponent

# An iteration-driven run on a calendar clock declares a date it will never reach.
const coupled_stop_time = DateTime(9999, 12, 31)

function make_coupled_model(grid)
    @inline hi(λ, φ) = φ > 70 || φ < -70

    ocean = ocean_simulation(grid; start_date=synthetic_start_date, closure=nothing)
    set!(ocean.model, T=20, S=35, u=0.01, v=-0.005)

    sea_ice = sea_ice_simulation(grid, ocean; start_date=synthetic_start_date)
    set!(sea_ice.model, h=hi, ℵ=hi)

    arch = architecture(grid)
    atmosphere = synthetic_prescribed_atmosphere(arch)
    land = synthetic_prescribed_land(arch)
    radiation = synthetic_prescribed_radiation(arch)

    return OceanSeaIceModel(ocean, sea_ice; atmosphere, land, radiation)
end

function test_clock_time_and_iteration(simulation, expected_iteration)
    Δt = simulation.Δt
    expected_time = synthetic_start_date + Second(expected_iteration * Δt)

    @test simulation.model.clock.iteration == expected_iteration
    @test simulation.model.clock.time == expected_time
    for component in components(simulation.model)
        clock = component isa AbstractPrescribedComponent ? component.clock : component.model.clock
        @test clock.iteration == expected_iteration
        @test clock.time == expected_time
    end
end

@testset "EarthSystemModel checkpointing" begin
    for arch in test_architectures
        A = typeof(arch)
        @info "Testing EarthSystemModel checkpointing on $A"

        # Create a minimal grid
        grid = LatitudeLongitudeGrid(arch;
                                     size = (20, 20, 4),
                                     z = (-100, 0),
                                     latitude = (-80, 80),
                                     longitude = (0, 360),
                                     halo = (6, 6, 6))

        # Reference run: 3 iterations, then continue to 6
        # (This matches the checkpointed workflow where we create a new Simulation
        # after iteration 3, which is what happens during checkpoint restore)
        model = make_coupled_model(grid)
        simulation = Simulation(model; Δt=60, stop_iteration=3, stop_time=coupled_stop_time, verbose=false)
        run!(simulation)

        # Continue on the same model (simulates what happens after checkpoint restore)
        simulation = Simulation(model; Δt=60, stop_iteration=6, stop_time=coupled_stop_time, verbose=false)
        run!(simulation)

        # Store reference states at iteration 6
        ref_T  = Array(interior(model.ocean.model.tracers.T))
        ref_S  = Array(interior(model.ocean.model.tracers.S))
        ref_u  = Array(interior(model.ocean.model.velocities.u))
        ref_v  = Array(interior(model.ocean.model.velocities.v))
        ref_h  = Array(interior(model.sea_ice.model.ice_thickness))
        ref_ui = Array(interior(model.sea_ice.model.velocities.u))
        ref_vi = Array(interior(model.sea_ice.model.velocities.v))
        ref_time = model.clock.time
        ref_iteration = model.clock.iteration

        # Checkpointed run: 3 iterations, then checkpoint
        model = make_coupled_model(grid)
        simulation = Simulation(model; Δt=60, stop_iteration=3, stop_time=coupled_stop_time, verbose=false)

        prefix = "osm_checkpointer_test_$(typeof(arch))"
        simulation.output_writers[:checkpointer] = Checkpointer(simulation.model;
                                                                schedule = IterationInterval(3),
                                                                prefix = prefix)

        run!(simulation)

        @test isfile("$(prefix)_iteration3.jld2")

        # Create new model and restore from checkpoint
        model = make_coupled_model(grid)
        simulation = Simulation(model; Δt=60, stop_iteration=6, stop_time=coupled_stop_time, verbose=false)

        simulation.output_writers[:checkpointer] = Checkpointer(model;
                                                                schedule = IterationInterval(3),
                                                                prefix = prefix)

        set!(simulation; checkpoint=:latest)

        test_clock_time_and_iteration(simulation, 3)

        set!(simulation; iteration=3)

        test_clock_time_and_iteration(simulation, 3)

        run!(simulation)

        # Compare final states
        T  = Array(interior(model.ocean.model.tracers.T))
        S  = Array(interior(model.ocean.model.tracers.S))
        u  = Array(interior(model.ocean.model.velocities.u))
        v  = Array(interior(model.ocean.model.velocities.v))
        h  = Array(interior(model.sea_ice.model.ice_thickness))
        ui = Array(interior(model.sea_ice.model.velocities.u))
        vi = Array(interior(model.sea_ice.model.velocities.v))

        # Checkpoint restore produces results within numerical precision of the iterative solvers.
        # The split-explicit (ocean) and EVP (sea ice) solvers accumulate floating point
        # differences during substepping, even with identical initial conditions.
        @test T ≈ ref_T rtol=1e-13
        @test S ≈ ref_S rtol=1e-13
        @test h ≈ ref_h rtol=1e-13
        @test u ≈ ref_u rtol=1e-10  # split-explicit solver precision
        @test v ≈ ref_v rtol=1e-10  # split-explicit solver precision
        @test ui ≈ ref_ui rtol=1e-10  # EVP solver precision
        @test vi ≈ ref_vi rtol=1e-10  # EVP solver precision
        @test model.clock.time == ref_time
        @test model.clock.iteration == ref_iteration

        # Cleanup
        rm.(glob("$(prefix)_iteration*.jld2"), force=true)
    end
end

@testset "EarthSystemModel reset! and re-run!" begin
    for arch in test_architectures
        A = typeof(arch)
        @info "Testing EarthSystemModel reset! and re-run! on $A"

        grid = LatitudeLongitudeGrid(arch;
                                     size = (20, 20, 4),
                                     z = (-100, 0),
                                     latitude = (-80, 80),
                                     longitude = (0, 360),
                                     halo = (6, 6, 6))

        model = make_coupled_model(grid)
        simulation = Simulation(model; Δt=60, stop_iteration=3, stop_time=coupled_stop_time, verbose=false)

        # check that clock stops when intended
        @test model.atmosphere isa AbstractPrescribedComponent
        @test model.land isa AbstractPrescribedComponent
        @test model.radiation isa AbstractPrescribedComponent

        # check that clock stops when intended
        run!(simulation)

        test_clock_time_and_iteration(simulation, 3)

        # check that reset!(simulation) rewinds model clock and its components
        reset!(simulation)

        test_clock_time_and_iteration(simulation, 0)

        # check we can restart the simulation
        simulation.stop_iteration = 2
        run!(simulation)

        test_clock_time_and_iteration(simulation, 2)
    end
end
