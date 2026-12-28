using Test
using Reactant
using Oceananigans: Oceananigans, UpwindBiased, interior, set!
using Oceananigans.Architectures: ReactantState
using Oceananigans.Grids: Bounded, LatitudeLongitudeGrid
using Oceananigans.TimeSteppers: time_step!
using NumericalEarth
using Breeze

include("setup.jl")
include("patches.jl")

# On `ReactantState` construction fills the exchanger's window and initializes the child, each as one `@jit` program.
@testset "Nested atmosphere: jitted initialization and compiled time_step!" begin
    arch  = ReactantState()
    times = [0.0, 4.0, 8.0]

    parent_grid = LatitudeLongitudeGrid(arch; size = (12, 12, 8),
                                        longitude = (-2, 2), latitude = (34.6, 38.6),
                                        z = (0, 16000), halo = (5, 5, 5),
                                        topology = (Bounded, Bounded, Bounded))
    parent = PrescribedAtmosphere(parent_grid, times)
    set!(parent.temperature,       (λ, φ, z, t) -> 288 - 6.5e-3 * z + 1e-3 * t)
    set!(parent.specific_humidity, (λ, φ, z, t) -> 0.006)
    set!(parent.velocities.u,      (λ, φ, z, t) -> 8)
    set!(parent.velocities.v,      (λ, φ, z, t) -> 0)
    set!(parent.pressure,          (λ, φ, z, t) -> 1e5 * exp(-z / 8000))

    child_grid = LatitudeLongitudeGrid(arch; size = (8, 8, 8),
                                       longitude = (-1, 1), latitude = (35.6, 37.6),
                                       z = (0, 16000), halo = (5, 5, 5),
                                       topology = (Bounded, Bounded, Bounded))

    @info "Constructing and initializing the nested atmosphere model..."
    # A fixed number of acoustic substeps: the adaptive count does not trace.
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(substeps = 3); base_pressure = 1e5)
    # Upwind-biased advection, as in the gradient test
    construction_time = @elapsed model = @with_stack_size nested_atmosphere_model(parent, child_grid; dynamics,
                relaxation_rate = 1/300, relaxation_width = 3,
                momentum_advection = UpwindBiased(order = 9), scalar_advection = UpwindBiased(order = 5),
                coriolis = nothing, terrain = nothing, parent_condensates = nothing)

    @info "Constructed in $(round(construction_time, digits=1)) s (peak memory $(peak_memory()))"
    @test all(>(0), Array(interior(model.exchanger.prognostic.ρᵈ[1])))
    @test all(>(0), Array(interior(model.child.model.dynamics.reference_state.pressure)))
    @test all(isfinite, Array(interior(model.child.model.momentum.ρu)))
    @test all(>(0), Array(interior(model.child.model.dynamics.dry_density)))

    Δt = 0.5
    @info "Compiling (raised) time_step!..."
    compile_time = @elapsed compiled_step! = with_profile("nested") do
        @with_stack_size Reactant.@compile compile_options = compile_options time_step!(model, Δt)
    end
    @info "Compiled time_step! in $(round(compile_time, digits=1)) s (peak memory $(peak_memory())); running one step..."
    with_profile("nested") do
        @with_stack_size compiled_step!(model, Δt)
    end
    @info "Ran one step (peak memory $(peak_memory()))"
    @test Reactant.to_number(model.clock.time) ≈ Δt
    @test all(isfinite, Array(interior(model.child.model.momentum.ρu)))
    @info "Nested atmosphere Reactant test done"
end
