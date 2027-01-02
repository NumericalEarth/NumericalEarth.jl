include("runtests_setup.jl")

using NumericalEarth
using NumericalEarth.NestedModels: NestedModel, ParentSnapshots, exchange_state!, parent_boundary_conditions, nested_atmosphere_model,
                                   interpolate_from_parent!, interpolation_node, step_until!, Interpolated, blend_parent_terrain!
using NumericalEarth.EarthSystemModels: component_model
using NumericalEarth.DataWrangling: BoundingBox
using Oceananigans
using Oceananigans: prognostic_fields, instantiated_location
using Oceananigans.OutputReaders: interpolating_time_indices, memory_index, OnDisk, InMemory, Cyclical
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.Units: Time
using Oceananigans.Fields: location, interpolate
using Oceananigans.Grids: node, rnode, znode, λnode, Sides, Connected, Closed
using Oceananigans.Architectures: on_architecture
using Oceananigans.BoundaryConditions: ValueBoundaryCondition, FieldBoundaryConditions, fill_halo_regions!,
                                       regularize_boundary_condition, LeftBoundary, RightBoundary, getbc
using Oceananigans.Operators: intrinsic_vector, rotation_angle
using Oceananigans.OrthogonalSphericalShellGrids: ConformalConicGrid
using Oceananigans.Forcings: MultipleForcings, evaluate_target
using Breeze
using Breeze: ThermodynamicConstants, dry_air_gas_constant, vapor_gas_constant, CompressibleDynamics,
              SpecificForcing, SaturationAdjustment, WarmPhaseEquilibrium, moisture_prognostic_name,
              adjustment_saturation_specific_humidity
using Breeze.Thermodynamics: MoistureMassFractions, LiquidIcePotentialTemperatureState, temperature,
                             with_temperature
using Breeze.Microphysics: compute_temperature
using Breeze.AtmosphereModels: prognostic_field_names, radiation_cache_is_valid
using RRTMGP # activates Breeze's `RadiativeTransferModel`
using Dates: DateTime
using Test

@testset "PrescribedAtmosphere: grid vertical topology selects surface vs volumetric fields" begin
    # A `Flat` vertical gives a surface atmosphere: u, v and 2D temperature, specific humidity
    # and pressure, with no gas or microphysical species.
    gs = RectilinearGrid(size = (8, 8), x = (-1, 1), y = (-1, 1), topology = (Bounded, Bounded, Flat))
    pas = PrescribedAtmosphere(gs, [0.0, 1.0])
    @test keys(pas.velocities) == (:u, :v)
    @test location(pas.temperature) == (Center, Center, Nothing)
    @test location(pas.specific_humidity) == (Center, Center, Nothing)
    @test pas.microphysical_variables == NamedTuple()
    @test pas.tracers == NamedTuple()
    @test pas.precipitation_flux isa NumericalEarth.Atmospheres.PrescribedPrecipitationFlux

    # A resolved vertical builds a 3D atmosphere (adds w) — e.g. a `NestedSimulation` parent.
    gv = RectilinearGrid(size = (8, 8, 4), x = (-1, 1), y = (-1, 1), z = (0, 1),
                         topology = (Bounded, Bounded, Bounded))
    pav = PrescribedAtmosphere(gv, [0.0, 1.0])
    @test keys(pav.velocities) == (:u, :v, :w)
    @test location(pav.temperature) == (Center, Center, Center)
    @test size(pav.velocities.u) == (8, 8, 4, 2)
    @test size(pav.pressure)     == (8, 8, 4, 2)
    @test isnothing(pav.precipitation_flux)   # a 3D atmosphere carries precip in microphysical_variables

    # A surface atmosphere defaults to a precipitation flux; opt out via the keyword.
    pa0 = PrescribedAtmosphere(gs, [0.0, 1.0]; precipitation_flux = nothing)
    @test pa0.precipitation_flux === nothing

    # Cloud / precip species ride through `microphysical_variables`.
    qcl = FieldTimeSeries{Center, Center, Center}(gv, [0.0, 1.0])
    pam = PrescribedAtmosphere(gv, [0.0, 1.0]; microphysical_variables = (; qᶜˡ = qcl))
    @test keys(pam.microphysical_variables) == (:qᶜˡ,)
end

# A translating Lamb-Oseen vortex: a 2D vortex with closed-form velocity
# `u_θ(r) = Γ/(2πr) (1 - exp(-r²/a²))`, advected by a uniform background U in x.
const Γ_LO  = 1.0
const a_LO  = 0.1
const U_LO  = 0.5
const x₀_LO = -0.5
const y₀_LO = 0.0

@inline function lamb_oseen_uv(x, y, t)
    dx = x - x₀_LO - U_LO * t
    dy = y - y₀_LO
    r² = dx*dx + dy*dy
    uθ_over_r = r² < eps() ? zero(r²) : (Γ_LO / (2π * r²)) * (1 - exp(-r² / a_LO^2))
    return (U_LO - uθ_over_r * dy, uθ_over_r * dx)
end

@testset "NestedSimulation: Lamb-Oseen vortex through a child NonhydrostaticModel" begin
    # The parent holds the analytic Lamb-Oseen state at a few coarse time snapshots on a 3D grid,
    # and extends strictly beyond the child so it brackets every child boundary node.
    parent_grid = RectilinearGrid(size     = (16, 16, 4),
                                  x        = (-1.5, 1.5),
                                  y        = (-1.5, 1.5),
                                  z        = (-0.2, 1.2),
                                  topology = (Bounded, Bounded, Bounded))

    times  = collect(0.0:0.1:1.0)
    parent = PrescribedAtmosphere(parent_grid, times)

    set!(parent.velocities.u, (x, y, z, t) -> lamb_oseen_uv(x, y, t)[1])
    set!(parent.velocities.v, (x, y, z, t) -> lamb_oseen_uv(x, y, t)[2])
    set!(parent.temperature,       (x, y, z, t) -> 288.15)   # isothermal
    set!(parent.specific_humidity, (x, y, z, t) -> 0.0)      # dry

    # Child runs Oceananigans NonhydrostaticModel on a same-resolution grid.
    # A finer child would exercise spatial-interpolation in the BCs more, but
    # adds runtime; bumping resolution is a follow-up.
    child_grid = RectilinearGrid(size     = (32, 32, 2),
                                 x        = (-1, 1),
                                 y        = (-1, 1),
                                 z        = (0, 1),
                                 topology = (Bounded, Bounded, Bounded))

    bcs = parent_boundary_conditions(child_grid;
                                     variables = (u = parent.velocities.u,
                                                  v = parent.velocities.v),
                                     sides     = (:west, :east, :south, :north))

    model = NonhydrostaticModel(child_grid; boundary_conditions = bcs)

    # Initial condition from the parent at t=0.
    set!(model, u = (x, y, z) -> lamb_oseen_uv(x, y, 0.0)[1],
                v = (x, y, z) -> lamb_oseen_uv(x, y, 0.0)[2])

    nested = NestedSimulation(parent, model; Δt = 0.001, stop_iteration = 5, verbose = false)

    run!(nested)

    @test model.clock.iteration == 5
    @test parent.clock.time ≈ model.clock.time
    @test all(isfinite, interior(model.velocities.u))
    @test all(isfinite, interior(model.velocities.v))

    # The vortex center at t=0 sits at (x₀_LO, y₀_LO) = (-0.5, 0). The interior
    # near the center should retain a recognizable vortex signature after a
    # few short timesteps — i.e. max |u| stays well above the background U.
    u_interior = Array(interior(model.velocities.u))
    @test maximum(abs, u_interior) > 1.5 * U_LO
end

# A curvilinear child has no separable horizontal axes, so the source-bracket check cannot read its
# extent one axis at a time.
@testset "Interpolated source brackets a curvilinear child on $(arch)" for arch in test_architectures
    NM = NumericalEarth.NestedModels

    parent_grid = LatitudeLongitudeGrid(arch; size = (32, 32, 4), longitude = (-130, -65),
                                        latitude = (20, 55), z = (0, 1),
                                        topology = (Bounded, Bounded, Bounded))
    parent = PrescribedAtmosphere(parent_grid, [0.0, 1.0, 2.0])
    set!(parent.temperature, (λ, φ, z, t) -> 290)

    child_grid = ConformalConicGrid(arch; size = (20, 20, 4), x = (200e3, 600e3), y = (-200e3, 200e3),
                                    standard_parallels = (33, 45), central_longitude = -100,
                                    latitude_of_origin = 39, z = (0, 1))
    loc = (Center(), Center(), Center())
    bc = NM.Interpolated(parent.temperature)

    for (dim, side) in ((1, LeftBoundary), (1, RightBoundary), (2, LeftBoundary), (2, RightBoundary))
        @test regularize_boundary_condition(bc, child_grid, loc, dim, side) isa NM.Interpolated
    end

    # A parent that covers only part of the child is still rejected.
    narrow_grid = LatitudeLongitudeGrid(arch; size = (8, 8, 4), longitude = (-105, -100),
                                        latitude = (36, 40), z = (0, 1),
                                        topology = (Bounded, Bounded, Bounded))
    narrow = PrescribedAtmosphere(narrow_grid, [0.0, 1.0, 2.0])
    set!(narrow.temperature, (λ, φ, z, t) -> 290)
    @test_throws ArgumentError regularize_boundary_condition(NM.Interpolated(narrow.temperature),
                                                             child_grid, loc, 1, LeftBoundary)
end

@testset "VectorComponent rotates a geographic parent pair into the child's frame" begin
    # `getbc` here is evaluated on the host, so this is a CPU test: `on_architecture` does not move a
    # boundary condition's source, and a host-side query of device-resident sources scalar-indexes.
    # The device path is covered by the stepping testsets below.
    NM = NumericalEarth.NestedModels

    parent_grid = LatitudeLongitudeGrid(CPU(); size = (32, 32, 4), longitude = (-130, -65),
                                        latitude = (20, 55), z = (0, 1),
                                        topology = (Bounded, Bounded, Bounded))
    parent = PrescribedAtmosphere(parent_grid, [0.0, 1.0, 2.0])
    uᵉ, vᵉ = parent.velocities.u, parent.velocities.v
    set!(uᵉ, (λ, φ, z, t) -> 10)
    set!(vᵉ, (λ, φ, z, t) -> 0)

    @test_throws ArgumentError NM.VectorComponent{:w}(uᵉ, vᵉ)

    loc = (Center(), Center(), Center())
    j, k = 10, 2

    # A conformal-conic child east of its central meridian: grid-x is not east, so a purely eastward
    # parent must acquire a grid-y component.
    ccg = ConformalConicGrid(CPU(); size = (20, 20, 4), x = (200e3, 600e3), y = (-200e3, 200e3),
                             standard_parallels = (33, 45), central_longitude = -100,
                             latitude_of_origin = 39, z = (0, 1))
    regularized(C, grid) = regularize_boundary_condition(NM.Interpolated(NM.VectorComponent{C}(uᵉ, vᵉ)),
                                                         grid, loc, 1, LeftBoundary)
    uᵢ = getbc(regularized(:u, ccg), j, k, ccg, nothing)
    vᵢ = getbc(regularized(:v, ccg), j, k, ccg, nothing)

    θ = rotation_angle(1, j, ccg)
    @test abs(θ) > 1e-3                      # the test is vacuous on a grid that needs no rotation
    @test abs(vᵢ) > 0.1                      # a grid-aligned pair would leave this zero
    @test hypot(uᵢ, vᵢ) ≈ 10 rtol = 1e-4     # a rotation preserves the magnitude
    @test abs(atan(vᵢ, uᵢ)) ≈ abs(θ) rtol = 1e-3

    # The pair is the child grid's own intrinsic vector, and each component selects its own slot.
    uᵒ, vᵒ = intrinsic_vector(1, j, k, ccg, 10, 0)
    @test uᵢ ≈ uᵒ rtol = 1e-5
    @test vᵢ ≈ vᵒ rtol = 1e-5

    # A `Relaxation` target reaches the rotation through `evaluate_target` rather than `getbc`.
    @test evaluate_target(1, j, k, ccg, NM.VectorComponent{:u}(uᵉ, vᵉ), loc, 0.0) ≈ uᵒ rtol = 1e-5
    @test evaluate_target(1, j, k, ccg, NM.VectorComponent{:v}(uᵉ, vᵉ), loc, 0.0) ≈ vᵒ rtol = 1e-5

    # On a child whose axes are already geographic the rotation is the identity.
    llg = LatitudeLongitudeGrid(CPU(); size = (10, 10, 4), longitude = (-105, -95), latitude = (35, 43),
                                z = (0, 1), topology = (Bounded, Bounded, Bounded))
    @test getbc(regularized(:u, llg), j, k, llg, nothing) ≈ 10 rtol = 1e-4
    @test abs(getbc(regularized(:v, llg), j, k, llg, nothing)) < 1e-5
    @test evaluate_target(1, j, k, llg, NM.VectorComponent{:u}(uᵉ, vᵉ), loc, 0.0) ≈ 10 rtol = 1e-4
    @test abs(evaluate_target(1, j, k, llg, NM.VectorComponent{:v}(uᵉ, vᵉ), loc, 0.0)) < 1e-5

    # A C-grid parent's components sit at two different locations, and each is read at its own.
    staggered = LatitudeLongitudeGrid(CPU(); size = (40, 32, 4), longitude = (-110, -90),
                                      latitude = (30, 46), z = (0, 1),
                                      topology = (Bounded, Bounded, Bounded))
    uˢ = XFaceField(staggered)
    vˢ = YFaceField(staggered)
    set!(uˢ, (λ, φ, z) -> 10 + (λ + 100))   # 1 m/s per degree, so half a 0.5° cell is 0.25 m/s
    set!(vˢ, (λ, φ, z) -> φ - 38)

    vc = NM.VectorComponent{:u}(uˢ, vˢ)
    @test vc.eastward_loc  === instantiated_location(uˢ)
    @test vc.northward_loc === instantiated_location(vˢ)

    ℓu = (Face(), Center(), Center())
    X  = node(1, j, k, ccg, ℓu...)
    uₒ = interpolate(X, uˢ, instantiated_location(uˢ), staggered)
    vₒ = interpolate(X, vˢ, instantiated_location(vˢ), staggered)
    θᶠ = conformal_conic_rotation_angle(ccg.conformal_mapping, λnode(1, j, 1, ccg, ℓu...))
    @test evaluate_target(1, j, k, ccg, vc, ℓu, 0.0) ≈ uₒ * cos(θᶠ) - vₒ * sin(θᶠ) rtol = 1e-12

    # Reading the northward component at the consumer's location instead moves the result.
    vₓ = interpolate(X, vˢ, ℓu, staggered)
    @test !isapprox(intrinsic_vector(1, j, k, ccg, uₒ, vₓ)[1],
                    intrinsic_vector(1, j, k, ccg, uₒ, vₒ)[1]; rtol = 1e-6)
end

@testset "parent_boundary_conditions: bc_types selects BC kind per field" begin
    parent_grid = RectilinearGrid(size     = (8, 8, 4),
                                  x        = (0, 100), y = (0, 100), z = (0, 100),
                                  topology = (Bounded, Bounded, Bounded))

    times = collect(0.0:50.0:200.0)
    u_fts = FieldTimeSeries{Face,   Center, Center}(parent_grid, times)
    T_fts = FieldTimeSeries{Center, Center, Center}(parent_grid, times)
    fill!(parent(u_fts.data), 1.0)
    fill!(parent(T_fts.data), 42.0)

    child_grid = RectilinearGrid(size     = (4, 4, 4),
                                 x        = (20, 80), y = (20, 80), z = (10, 90),
                                 topology = (Bounded, Bounded, Bounded))

    bcs = parent_boundary_conditions(child_grid;
                                     variables = (u = u_fts, T = T_fts),
                                     sides     = (:west, :east, :south, :north),
                                     bc_types  = (T = ValueBoundaryCondition,))

    # u falls through to the NormalFlowBoundaryCondition default.
    for side in (:west, :east, :south, :north)
        @test getproperty(bcs.u, side).classification isa Oceananigans.BoundaryConditions.NormalFlow
        @test getproperty(bcs.T, side).classification isa Oceananigans.BoundaryConditions.Value
    end

    # Passing `schemes` for a non-NormalFlowBC field must error.
    @test_throws ArgumentError parent_boundary_conditions(
        child_grid;
        variables = (T = T_fts,),
        sides     = (:west, :east),
        schemes   = (T = nothing,),
        bc_types  = (T = ValueBoundaryCondition,))
end

# A live parent drives the child through `ParentSnapshots`, including a Center `ValueBoundaryCondition`.
@testset "NestedSimulation: live parent through ParentSnapshots on $(arch)" for arch in test_architectures
    parent_grid = RectilinearGrid(arch; size = (16, 16, 4),
                                  x = (-1.5, 1.5), y = (-1.5, 1.5), z = (-0.2, 1.2),
                                  topology = (Bounded, Bounded, Bounded))
    parent = NonhydrostaticModel(parent_grid; tracers = :c)
    set!(parent, u = (x, y, z) -> 0.1, v = (x, y, z) -> 0.05, c = (x, y, z) -> x + y)
    snapshots = ParentSnapshots((u = parent.velocities.u, v = parent.velocities.v, c = parent.tracers.c), 0)

    child_grid = RectilinearGrid(arch; size = (8, 8, 4),
                                 x = (-1, 1), y = (-1, 1), z = (0, 1),
                                 topology = (Bounded, Bounded, Bounded))
    bcs = parent_boundary_conditions(child_grid;
                                     variables = snapshots.windows,
                                     sides     = (:west, :east, :south, :north),
                                     bc_types  = (c = ValueBoundaryCondition,))
    child = NonhydrostaticModel(child_grid; tracers = :c, boundary_conditions = bcs)
    set!(child, u = (x, y, z) -> 0.1, v = (x, y, z) -> 0.05, c = (x, y, z) -> x + y)

    nest = NestedModel(Simulation(parent; Δt = 0.001, verbose = false), child, snapshots)
    nested = Simulation(nest; Δt = 0.002, stop_iteration = 3, verbose = false)
    run!(nested)

    @test parent.clock.time ≈ child.clock.time ≈ 0.006
    @test snapshots.windows.c.times ≈ range(0.004, 0.006; length = 2)
    @test all(isfinite, Array(interior(child.velocities.u)))
    @test all(isfinite, Array(interior(child.tracers.c)))
end

@testset "ParentSnapshots interpolate between exchange times" begin
    grid = RectilinearGrid(size = (2, 2, 2), extent = (1, 1, 1))
    c = CenterField(grid)
    set!(c, 1)
    snapshots = ParentSnapshots((; c), 0)
    @test interior(snapshots.windows.c[Time(0.5)]) == interior(c)

    set!(c, 3)
    exchange_state!(snapshots, 2)
    @test all(interior(snapshots.windows.c[Time(1)]) .≈ 2)

    exchange_state!(snapshots, 2)    # the same time refreshes without shifting
    @test all(interior(snapshots.windows.c[1]) .≈ 1)
end

@testset "step_until! lands a Float32 clock on a Float64 time that rounds down" begin
    grid = RectilinearGrid(Float32; size = (2, 2, 2), extent = (1, 1, 1))
    simulation = Simulation(NonhydrostaticModel(grid); Δt = Inf, verbose = false)
    step_until!(simulation, 0.7)
    @test simulation.model.clock.time == Float32(0.7)
end

# A "rolling FieldTimeSeries" drives a child from a live parent field: a 2-slot FTS whose slots
# are both overwritten from the field every step, with a time bracket wide enough that
# interpolation returns the refreshed state at any clock time.
@testset "Rolling FieldTimeSeries tracks a live parent field" begin
    grid = RectilinearGrid(size = (4, 4, 4), x = (0, 1), y = (0, 1), z = (0, 1),
                           topology = (Bounded, Bounded, Bounded))
    src  = CenterField(grid)
    set!(src, (x, y, z) -> x + 2y + 3z)

    times = [0.0, 1.0e9]                         # wide bracket ⇒ interpolation returns the slot value
    fts = FieldTimeSeries{Center, Center, Center}(grid, times)
    for n in 1:2
        interior(fts[n]) .= interior(src)
    end
    @test interior(fts[1]) == interior(src)
    @test interior(fts[2]) == interior(src)

    # Mutate the live field and "roll" the FTS forward; both slots follow.
    set!(src, (x, y, z) -> 10 + x)
    for n in 1:2
        interior(fts[n]) .= interior(src)
    end
    @test interior(fts[1]) == interior(src)

    # Time-interpolating anywhere inside the bracket returns the refreshed state.
    @test interior(fts[Time(123.4)]) ≈ interior(src)
end

# An `Interpolated` Value BC samples the source at the boundary face, not at the child field's
# center node. With a source exactly linear in the boundary-normal coordinate, the reconstructed
# face value ½(halo + first interior) equals the source at the face. Covers both normal directions.
@testset "Interpolated Value BC samples at the boundary face on $(arch)" for arch in test_architectures
    src_grid = RectilinearGrid(arch; size = (16, 16, 4), x = (-1, 3), y = (-1, 3), z = (0, 1),
                               topology = (Bounded, Bounded, Bounded))
    cg = RectilinearGrid(arch; size = (8, 8, 4), x = (0, 2), y = (0, 2), z = (0, 1),
                         topology = (Bounded, Bounded, Bounded))

    # child tracer c driven by a Value BC from a source equal to `f`, with c's IC = f too.
    function reconstructed_c(f, sides)
        src = CenterField(src_grid); set!(src, f)
        bcs = parent_boundary_conditions(cg; variables = (c = src,),
                                         sides = sides, bc_types = (c = ValueBoundaryCondition,))
        model = NonhydrostaticModel(cg; tracers = :c, boundary_conditions = bcs)
        set!(model, c = f)
        fill_halo_regions!(model.tracers.c)
        return model.tracers.c
    end

    # x-normal: source linear in x ⇒ west face at x=0, east face at x=2.
    cx = reconstructed_c((x, y, z) -> x, (:west, :east))
    @test isapprox(CUDA.@allowscalar((cx[0, 4, 2] + cx[1, 4, 2]) / 2), 0.0; atol = 1e-4)
    @test isapprox(CUDA.@allowscalar((cx[8, 4, 2] + cx[9, 4, 2]) / 2), 2.0; atol = 1e-4)

    # y-normal: source linear in y ⇒ south face at y=0, north face at y=2 (Dim-2 edit).
    cy = reconstructed_c((x, y, z) -> y, (:south, :north))
    @test isapprox(CUDA.@allowscalar((cy[4, 0, 2] + cy[4, 1, 2]) / 2), 0.0; atol = 1e-4)
    @test isapprox(CUDA.@allowscalar((cy[4, 8, 2] + cy[4, 9, 2]) / 2), 2.0; atol = 1e-4)
end

# A halo fill without a clock reads the first snapshot in memory, wherever reading snapshots left the window.
@testset "Interpolated Value BC filled without a clock reads a snapshot in memory on $(arch)" for arch in test_architectures
    src_grid = RectilinearGrid(arch; size = (6, 6, 2), x = (-1, 5), y = (-1, 5), z = (-2, 0),
                               topology = (Bounded, Bounded, Bounded))
    grid = RectilinearGrid(arch; size = (4, 4, 2), x = (0, 4), y = (0, 4), z = (-2, 0),
                           topology = (Bounded, Bounded, Bounded))

    # Snapshots at noon of 4 days, cyclical: before the first noon the series wraps to the last day
    times = (12:24:84) .* 3600
    path = joinpath(mktempdir(), "c.jld2")
    on_disk = FieldTimeSeries{Center, Center, Center}(src_grid, times; backend = OnDisk(), path, name = "c")
    snapshot = CenterField(src_grid)
    for n in eachindex(times)
        set!(snapshot, n)
        set!(on_disk, snapshot, n)
    end
    fts = FieldTimeSeries(path, "c"; grid = src_grid, backend = InMemory(2), time_indexing = Cyclical())

    bcs = FieldBoundaryConditions(west = ValueBoundaryCondition(Interpolated(fts)))
    model = HydrostaticFreeSurfaceModel(grid; tracers = :c, buoyancy = nothing, boundary_conditions = (; c = bcs))

    # The window holds snapshots 2 and 3, while t = 0 lies between snapshots 4 and 1
    fts[2]
    c = model.tracers.c
    fill_halo_regions!(c)
    @test CUDA.@allowscalar c[0, 1, 1] == 4 # snapshot 2 on the west face, zero inside
end

@testset "breeze_prognostic_state derives (ρ, θˡⁱ, qᵗ)" begin
    constants = ThermodynamicConstants()
    Rᵈ   = dry_air_gas_constant(constants)
    Rᵛ   = vapor_gas_constant(constants)
    cₚᵈ  = constants.dry_air.heat_capacity
    Lᵥ   = constants.liquid.reference_latent_heat
    Lₛ   = constants.ice.reference_latent_heat
    pˢᵗ  = 1e5

    grid = RectilinearGrid(size = (2, 2, 2), x = (0, 1), y = (0, 1), z = (0, 1),
                           topology = (Periodic, Periodic, Bounded))
    T  = CenterField(grid); qᵛ = CenterField(grid); qᶜ = CenterField(grid)
    qⁱ = CenterField(grid); p  = CenterField(grid)

    # Dry, p = pˢᵗ ⇒ θ = T, no latent correction ⇒ θˡⁱ = T; ρ = p/(Rᵈ T); qᵗ = 0.
    set!(T, 300.0); set!(qᵛ, 0); set!(qᶜ, 0); set!(qⁱ, 0); set!(p, pˢᵗ)
    s = breeze_prognostic_state(constants, pˢᵗ, T, qᵛ, qᶜ, qⁱ, p)
    @test all(interior(s.qᵗ) .== 0)
    @test all(isapprox.(interior(s.θˡⁱ), 300.0; rtol = 1e-12))
    @test all(isapprox.(interior(s.ρ), pˢᵗ / (Rᵈ * 300.0); rtol = 1e-12))

    # Moist + condensate, p ≠ pˢᵗ: `temperature` must return T exactly.
    set!(T, 290.0); set!(qᵛ, 0.01); set!(qᶜ, 1e-3); set!(qⁱ, 5e-4); set!(p, 9e4)
    s2 = breeze_prognostic_state(constants, pˢᵗ, T, qᵛ, qᶜ, qⁱ, p)
    Rᵐ = (1 - 0.01 - 1e-3 - 5e-4) * Rᵈ + 0.01 * Rᵛ   # mixture gas constant: condensate loads the mixture
    @test all(isapprox.(interior(s2.qᵗ), 0.01 + 1e-3 + 5e-4; rtol = 1e-12))
    @test all(isapprox.(interior(s2.ρ), 9e4 / (Rᵐ * 290.0); rtol = 1e-10))

    q  = MoistureMassFractions(0.01, 1e-3, 5e-4)
    θˡⁱ = Array(interior(s2.θˡⁱ))[1, 1, 1]
    @test temperature(LiquidIcePotentialTemperatureState(θˡⁱ, q, pˢᵗ, 9e4), constants) ≈ 290.0 rtol = 1e-12
    @test all(interior(s2.θˡⁱ) .< 290.0 * (pˢᵗ / 9e4)^(Rᵈ / cₚᵈ))   # condensate lowers θˡⁱ below the dry θ

    # A dry-κ formula does not invert here; guards against a revert to a hand-rolled definition.
    θdry = 290.0 * (pˢᵗ / 9e4)^(Rᵈ / cₚᵈ) * (1 - (Lᵥ * 1e-3 + Lₛ * 5e-4) / (cₚᵈ * 290.0))
    @test !isapprox(temperature(LiquidIcePotentialTemperatureState(θdry, q, pˢᵗ, 9e4), constants), 290.0;
                    atol = 1e-3)
end

# The specific members (`θ`, `u`, `v`) are the intensive partners of the density-weighted ones.
@testset "state exchanger: specific θ/u/v are the intensive partners of ρθ/ρu/ρv" begin
    ext = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
    grid = RectilinearGrid(size = (8, 8, 4), x = (-1, 1), y = (-1, 1), z = (0, 1),
                           topology = (Bounded, Bounded, Bounded))
    parent = PrescribedAtmosphere(grid, [0.0, 1.0, 2.0])   # ≥3 times for the exchanger's moving window
    set!(parent.temperature,       (x, y, z, t) -> 290 + 5z)
    set!(parent.specific_humidity, (x, y, z, t) -> 0.005)
    set!(parent.pressure,          (x, y, z, t) -> 9e4)
    set!(parent.velocities.u,      (x, y, z, t) -> 10x)
    set!(parent.velocities.v,      (x, y, z, t) -> -5y)

    ex = ext.state_exchanger(parent, 1e5, ThermodynamicConstants();
                             condensates = (qᶜˡ = nothing, qʳ = nothing, qᶜⁱ = nothing, qˢ = nothing))
    es = ex.prognostic
    @test es.ρθ[1] ≈ es.ρᵈ[1] .* es.θ[1]   # ρθ = ρᵈ·θ
    @test es.ρu[1] ≈ es.ρᵈ[1] .* es.u[1]   # ρu = ρᵈ·u
    @test es.ρv[1] ≈ es.ρᵈ[1] .* es.v[1]
    @test es.u[1]  ≈ parent.velocities.u[1]          # u/v are verbatim parent copies
    @test es.v[1]  ≈ parent.velocities.v[1]
end

@testset "state exchanger: the moisture slot matches the child's moisture_prognostic_name" begin
    ext = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
    constants = ThermodynamicConstants()
    pˢᵗ, T₀, p₀ = 1e5, 283.15, 9e4
    qᵛ₀, qᶜˡ₀, qᶜⁱ₀, qʳ₀, qˢ₀ = 8.0e-3, 5.0e-4, 1.0e-4, 2.0e-4, 5.0e-5

    grid = RectilinearGrid(size = (4, 4, 4), x = (-1, 1), y = (-1, 1), z = (0, 1),
                           topology = (Bounded, Bounded, Bounded))
    parent = PrescribedAtmosphere(grid, [0.0, 1.0, 2.0])
    set!(parent.temperature,       (x, y, z, t) -> T₀)
    set!(parent.specific_humidity, (x, y, z, t) -> qᵛ₀)
    set!(parent.pressure,          (x, y, z, t) -> p₀)
    set!(parent.velocities.u,      (x, y, z, t) -> 1.0)
    set!(parent.velocities.v,      (x, y, z, t) -> 0.0)
    uniform(v) = (f = CenterField(grid); set!(f, (x, y, z) -> v); f)
    condensates = (qᶜˡ = uniform(qᶜˡ₀), qʳ = uniform(qʳ₀), qᶜⁱ = uniform(qᶜⁱ₀), qˢ = uniform(qˢ₀))

    # Every hydrometeor loads the mixture.
    Rᵈ, Rᵛ = dry_air_gas_constant(constants), vapor_gas_constant(constants)
    qᵗ = qᵛ₀ + qᶜˡ₀ + qʳ₀ + qᶜⁱ₀ + qˢ₀
    ρ  = p₀ / (((1 - qᵗ) * Rᵈ + qᵛ₀ * Rᵛ) * T₀)

    exᵛ = ext.state_exchanger(parent, pˢᵗ, constants; condensates, moisture_name = :ρqᵛ)
    @test all(isapprox.(interior(exᵛ.prognostic.ρqᵛᵉ[1]), ρ * qᵛ₀; rtol = 1e-12))

    # qᵉ = qᵗ − qʳ − qˢ.
    exᵉ = ext.state_exchanger(parent, pˢᵗ, constants; condensates, moisture_name = :ρqᵉ)
    @test all(isapprox.(interior(exᵉ.prognostic.ρqᵛᵉ[1]), ρ * (qᵛ₀ + qᶜˡ₀ + qᶜⁱ₀); rtol = 1e-12))

    @test all(isapprox.(interior(exᵉ.prognostic.ρqᵛᵉ[1]) .- interior(exᵛ.prognostic.ρqᵛᵉ[1]),
                        ρ * (qᶜˡ₀ + qᶜⁱ₀); rtol = 1e-12))

    # Saturation adjustment is the default nesting path, so it must land on `:ρqᵉ`.
    @test moisture_prognostic_name(SaturationAdjustment(equilibrium = WarmPhaseEquilibrium())) == :ρqᵉ
end

@testset "state exchanger: the child recovers the parent temperature it was sent" begin
    ext = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
    constants = ThermodynamicConstants()
    microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium())
    pˢᵗ, T₀, p₀, qᶜˡ₀ = 1e5, 283.15, 9e4, 5.0e-4

    # Saturate with the adjustment's own qsat, so the state is one it leaves alone.
    qᵛ₀ = 8.0e-3
    for _ in 1:80
        qᵛ₀ = adjustment_saturation_specific_humidity(T₀, p₀, qᵛ₀ + qᶜˡ₀, constants, WarmPhaseEquilibrium())
    end

    grid = RectilinearGrid(size = (4, 4, 4), x = (-1, 1), y = (-1, 1), z = (0, 1),
                           topology = (Bounded, Bounded, Bounded))
    parent = PrescribedAtmosphere(grid, [0.0, 1.0, 2.0])
    set!(parent.temperature,       (x, y, z, t) -> T₀)
    set!(parent.specific_humidity, (x, y, z, t) -> qᵛ₀)
    set!(parent.pressure,          (x, y, z, t) -> p₀)
    set!(parent.velocities.u,      (x, y, z, t) -> 1.0)
    set!(parent.velocities.v,      (x, y, z, t) -> 0.0)
    uniform(v) = (f = CenterField(grid); set!(f, (x, y, z) -> v); f)

    # `qʳ` is deliberately varied: θˡⁱ must not remove latent heat for precipitation, which `qᵉ`
    # excludes and the child has no prognostic to hold, so the round trip must be insensitive to it.
    emitted(name; qʳ₀ = 0.0) = begin
        condensates = (qᶜˡ = uniform(qᶜˡ₀), qʳ = uniform(qʳ₀), qᶜⁱ = nothing, qˢ = nothing)
        ex = ext.state_exchanger(parent, pˢᵗ, constants; condensates, moisture_name = name)
        Rᵈ, Rᵛ = dry_air_gas_constant(constants), vapor_gas_constant(constants)
        ρ = p₀ / (((1 - qᵛ₀ - qᶜˡ₀ - qʳ₀) * Rᵈ + qᵛ₀ * Rᵛ) * T₀)
        at(f) = Array(interior(f))[1, 1, 1]
        (θˡⁱ = at(ex.prognostic.ρθ[1]) / at(ex.prognostic.ρᵈ[1]),
         qᵛᵉ = at(ex.prognostic.ρqᵛᵉ[1]) / ρ)
    end

    invert(θˡⁱ, q) = compute_temperature(
        LiquidIcePotentialTemperatureState(θˡⁱ, MoistureMassFractions(q), pˢᵗ, p₀), microphysics, constants)

    for name in (:ρqᵉ, :ρqᵛ), qʳ₀ in (0.0, 2.0e-4, 1.0e-3)
        e = emitted(name; qʳ₀)
        @test invert(e.θˡⁱ, e.qᵛᵉ) ≈ T₀ atol = 1e-3
    end

    # Regression on the moisture write: pairing that same θˡⁱ with vapor alone loses a damped ℒqᶜˡ/cᵖ,
    # ≈ 0.5 K here, and worsens as the air cools.
    let e = emitted(:ρqᵉ)
        @test T₀ - invert(e.θˡⁱ, qᵛ₀) > 0.4
        @test T₀ - invert(e.θˡⁱ, qᵛ₀) < 0.7
    end
end

# The child makes its own precipitation, at its own resolution and dynamics, so the parent's `qʳ`/`qˢ`
# cross neither channel: not the moisture slot, and not θˡⁱ. A parent that rains hands over the same
# state as one that does not, so the child recovers the parent's temperature from the pair it was given.
@testset "state exchanger: the parent's precipitation crosses neither channel" begin
    ext = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
    constants = ThermodynamicConstants()
    pˢᵗ, T₀, p₀ = 1e5, 283.15, 9e4
    qᵛ₀, qᶜˡ₀, qᶜⁱ₀ = 8.0e-3, 5.0e-4, 1.0e-4

    grid = RectilinearGrid(size = (4, 4, 4), x = (-1, 1), y = (-1, 1), z = (0, 1),
                           topology = (Bounded, Bounded, Bounded))
    parent = PrescribedAtmosphere(grid, [0.0, 1.0, 2.0])
    set!(parent.temperature,       (x, y, z, t) -> T₀)
    set!(parent.specific_humidity, (x, y, z, t) -> qᵛ₀)
    set!(parent.pressure,          (x, y, z, t) -> p₀)
    set!(parent.velocities.u,      (x, y, z, t) -> 1.0)
    set!(parent.velocities.v,      (x, y, z, t) -> 0.0)
    uniform(v) = (f = CenterField(grid); set!(f, (x, y, z) -> v); f)

    emitted(moisture_name, qʳ₀, qˢ₀) = begin
        condensates = (qᶜˡ = uniform(qᶜˡ₀), qʳ = uniform(qʳ₀), qᶜⁱ = uniform(qᶜⁱ₀), qˢ = uniform(qˢ₀))
        ex = ext.state_exchanger(parent, pˢᵗ, constants; condensates, moisture_name)
        at(f) = Array(interior(f))[1, 1, 1]
        (θˡⁱ = at(ex.prognostic.ρθ[1]) / at(ex.prognostic.ρᵈ[1]), ρqᵛᵉ = at(ex.prognostic.ρqᵛᵉ[1]))
    end

    # θˡⁱ is `with_temperature` on the condensate the moisture slot carries, and on nothing else.
    expected(qˡ, qⁱ) = ext.liquid_ice_potential_temperature(T₀, qᵛ₀, qˡ, qⁱ, p₀, pˢᵗ, constants)

    dry, wet = emitted(:ρqᵉ, 0.0, 0.0), emitted(:ρqᵉ, 2.0e-4, 5.0e-5)
    @test dry.θˡⁱ ≈ expected(qᶜˡ₀, qᶜⁱ₀) rtol = 1e-12
    @test wet.θˡⁱ ≈ expected(qᶜˡ₀, qᶜⁱ₀) rtol = 1e-12   # the parent's rain changes nothing

    # ρᵈ does carry every species, so the two parents differ there — θˡⁱ's invariance is not an artifact
    # of the rain being ignored everywhere.
    @test wet.ρqᵛᵉ != dry.ρqᵛᵉ

    dryᵛ, wetᵛ = emitted(:ρqᵛ, 0.0, 0.0), emitted(:ρqᵛ, 2.0e-4, 5.0e-5)
    @test dryᵛ.θˡⁱ ≈ expected(0.0, 0.0) rtol = 1e-12
    @test wetᵛ.θˡⁱ ≈ expected(0.0, 0.0) rtol = 1e-12

    # The default nested child carries `ρqʳ`/`ρqˢ` when CloudMicrophysics is loaded; it still receives
    # precipitation-free air and spins its own precipitation up.
    μ = ext.default_nested_microphysics()
    @test moisture_prognostic_name(μ) == :ρqᵉ
end

@testset "nested child microphysics follows a Float32 child grid" begin
    parent_grid = RectilinearGrid(size = (4, 4, 4), x = (-1, 1), y = (-1, 1), z = (0, 1),
                                  topology = (Bounded, Bounded, Bounded))
    parent = PrescribedAtmosphere(parent_grid, [0.0, 1.0, 2.0])

    child_grid = RectilinearGrid(Float32; size = (8, 8, 8), x = (-0.5, 0.5), y = (-0.5, 0.5), z = (0, 1),
                                 halo = (5, 5, 5), topology = (Bounded, Bounded, Bounded))

    model = nested_atmosphere_model(parent, child_grid; parent_condensates = nothing, coriolis = nothing)
    @test model.child.model.microphysics.solver.abstol isa Float32
end

@testset "state exchanger: Float32 parent, Float64 constants" begin
    ext = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
    constants = ThermodynamicConstants(Float64)
    pˢᵗ, T₀, p₀, qᵛ₀ = 1e5, 283.15, 9e4, 8.0e-3

    grid = RectilinearGrid(Float32; size = (4, 4, 4), x = (-1, 1), y = (-1, 1), z = (0, 1),
                           topology = (Bounded, Bounded, Bounded))
    parent = PrescribedAtmosphere(grid, [0.0, 1.0, 2.0])
    set!(parent.temperature,       (x, y, z, t) -> T₀)
    set!(parent.specific_humidity, (x, y, z, t) -> qᵛ₀)
    set!(parent.pressure,          (x, y, z, t) -> p₀)

    condensates = (qᶜˡ = CenterField(grid), qʳ = CenterField(grid), qᶜⁱ = CenterField(grid), qˢ = CenterField(grid))
    ex = ext.state_exchanger(parent, pˢᵗ, constants; condensates)
    at(f) = Array(interior(f))[1, 1, 1]
    θˡⁱ = at(ex.prognostic.ρθ[1]) / at(ex.prognostic.ρᵈ[1])
    @test θˡⁱ ≈ ext.liquid_ice_potential_temperature(T₀, qᵛ₀, 0.0, 0.0, p₀, pˢᵗ, constants) rtol = 1e-6
end

@testset "Breeze AtmosphereModel as a NestedSimulation child on $(arch)" for arch in test_architectures
    # Parent: a 3D PrescribedAtmosphere strictly bracketing the child,
    # holding a uniform state. Velocity slots carry momentum (ρu, ρv) per the
    # Breeze nesting convention; density-weighted scalar FTSs drive the rest.
    parent_grid = RectilinearGrid(arch; size = (12, 12, 8),
                                  x = (-3000, 3000), y = (-3000, 3000), z = (-200, 2200),
                                  topology = (Bounded, Bounded, Bounded))
    times  = [0.0, 100.0]
    parent = PrescribedAtmosphere(parent_grid, times)
    set!(parent.velocities.u, (x, y, z, t) -> 1.0)
    set!(parent.velocities.v, (x, y, z, t) -> 0.0)

    ρ̄, θ̄ = 1.0, 288.0
    ρ_fts   = FieldTimeSeries{Center, Center, Center}(parent_grid, times); fill!(ρ_fts.data,   ρ̄)
    ρθ_fts  = FieldTimeSeries{Center, Center, Center}(parent_grid, times); fill!(ρθ_fts.data,  ρ̄ * θ̄)
    ρqᵉ_fts = FieldTimeSeries{Center, Center, Center}(parent_grid, times); fill!(ρqᵉ_fts.data, 0.0)

    child_grid = RectilinearGrid(arch; size = (8, 8, 8),
                                 x = (-2000, 2000), y = (-2000, 2000), z = (0, 2000),
                                 halo = (5, 5, 5), topology = (Bounded, Bounded, Bounded))

    bcs = parent_boundary_conditions(child_grid;
              variables = (ρu = parent.velocities.u, ρv = parent.velocities.v,
                           ρᵈ = ρ_fts, ρE = ρθ_fts, ρqᵉ = ρqᵉ_fts),
              sides     = (:west, :east, :south, :north),
              bc_types  = (ρᵈ = ValueBoundaryCondition, ρE = ValueBoundaryCondition, ρqᵉ = ValueBoundaryCondition))

    # No ESM coupling here, so override the coupling bottom-flux BCs with Dirichlet placeholders.
    bcs = merge(bcs, (; ρE  = FieldBoundaryConditions(west = bcs.ρE.west,  east = bcs.ρE.east,
                                                      south = bcs.ρE.south, north = bcs.ρE.north,
                                                      bottom = ValueBoundaryCondition(ρ̄ * θ̄)),
                        ρqᵉ = FieldBoundaryConditions(west = bcs.ρqᵉ.west,  east = bcs.ρqᵉ.east,
                                                      south = bcs.ρqᵉ.south, north = bcs.ρqᵉ.north,
                                                      bottom = ValueBoundaryCondition(0.0))))

    # #220: `atmosphere_simulation` returns a `Simulation`; its `.model` is the child model.
    child_sim = atmosphere_simulation(child_grid; boundary_conditions = bcs,
                                      dynamics = CompressibleDynamics(base_pressure = 1e5))
    @test child_sim isa Simulation
    child = child_sim.model
    @test child isa Breeze.AtmosphereModel

    set!(child; ρ = ρ̄, u = 1.0, v = 0.0, qᵗ = 0.0, θˡⁱ = θ̄)

    nested = NestedSimulation(parent, child; Δt = 0.1, stop_iteration = 2, verbose = false)
    run!(nested)

    @test child.clock.iteration == 2
    @test parent.clock.time ≈ child.clock.time
    @test all(isfinite, Array(interior(child.velocities.u)))
    @test all(isfinite, Array(interior(child.dynamics.total_density)))
end

# Construction only: stepping the coupled child awaits a Breeze energy-flux/qᵛ fix for the
# compressible path.
@testset "AtmosphereLandModel (compressible Breeze) as a NestedSimulation child on $(arch)" for arch in test_architectures
    atmos_grid = RectilinearGrid(arch; size = (8, 8, 16),
                                 x = (0, 8000), y = (0, 8000), z = (0, 8000),
                                 halo = (5, 5, 5), topology = (Periodic, Periodic, Bounded))
    land_grid = RectilinearGrid(arch; size = (8, 8), x = (0, 8000), y = (0, 8000),
                                halo = (atmos_grid.Hx, atmos_grid.Hy), topology = (Periodic, Periodic, Flat))

    atmos = atmosphere_simulation(atmos_grid; dynamics = CompressibleDynamics(base_pressure = 1e5))
    set!(atmos.model; ρ = 1.2, θˡⁱ = 288.0, qᵗ = 0.0)

    land = SlabLand(land_grid)
    set!(land.temperature, 288.0)
    set!(land.water_storage, 50.0)
    Oceananigans.TimeSteppers.update_state!(land)

    alm = AtmosphereLandModel(atmos, land)            # radiation = nothing (radiatively decoupled)

    parent = PrescribedAtmosphere(atmos_grid, [0.0, 100.0];
                                  thermodynamics_parameters = nothing)
    nested = NestedSimulation(parent, alm; Δt = 0.05, stop_iteration = 2)
    @test nested isa Simulation                       # NestedModel accepted the coupled child
    @test all(isfinite, Array(interior(atmos.model.dynamics.total_density)))
end

@testset "Advective timescale with a bare NestedModel atmosphere on $(arch)" for arch in test_architectures
    grid = RectilinearGrid(arch; size = (8, 8, 8), halo = (5, 5, 5),
                           x = (0, 8000), y = (0, 8000), z = (0, 8000), topology = (Periodic, Periodic, Bounded))
    ocean_grid = RectilinearGrid(arch; size = (8, 8), halo = (5, 5),
                                 x = (0, 8000), y = (0, 8000), topology = (Periodic, Periodic, Flat))

    atmosphere = atmosphere_simulation(grid; dynamics = CompressibleDynamics(base_pressure = 1e5)).model
    set!(atmosphere; ρ = 1.2, θˡⁱ = 288.0, u = 5.0)
    parent = PrescribedAtmosphere(grid, [0.0, 100.0]; thermodynamics_parameters = nothing)
    model = AtmosphereOceanModel(NestedModel(parent, atmosphere), SlabOcean(ocean_grid))

    @test Oceananigans.Advection.cell_advection_timescale(model) ==
          Oceananigans.Advection.cell_advection_timescale(atmosphere)
end

@testset "Breeze nested_atmosphere_model holds as many derived levels as the parent on $(arch)" for arch in test_architectures
    parent_grid = LatitudeLongitudeGrid(arch; size = (8, 8, 4),
                                         longitude = (-1.5, 1.5), latitude = (-1.5, 1.5),
                                         z = (0, 1), topology = (Bounded, Bounded, Bounded))
    times = collect(0.0:1.0:4.0)
    parent = PrescribedAtmosphere(parent_grid, times)
    set!(parent.temperature,       (x, y, z, t) -> 280 + t)
    set!(parent.specific_humidity, (x, y, z, t) -> 0.005)
    set!(parent.velocities.u,      (x, y, z, t) -> 1.0)
    set!(parent.velocities.v,      (x, y, z, t) -> 0.0)
    set!(parent.pressure,          (x, y, z, t) -> 9.0e4)

    child_grid = LatitudeLongitudeGrid(arch; size = (8, 8, 8),
                                        longitude = (-1, 1), latitude = (-1, 1), z = (0, 1000),
                                        halo = (5, 5, 5), topology = (Bounded, Bounded, Bounded))

    condensates = (qᶜˡ = nothing, qᶜⁱ = nothing)
    resident = nested_atmosphere_model(parent, child_grid; initialize = false, parent_condensates = condensates)
    moving = nested_atmosphere_model(parent, child_grid; initialize = false, parent_condensates = condensates, time_indices_in_memory = 3)
    @test length(times) > 3
    @test length(resident.exchanger.prognostic.ρᵈ.backend) == length(times)
    @test length(moving.exchanger.prognostic.ρᵈ.backend) == 3
end

# A closure's own tracers (TKE `ρe`) get the child's bounds-preserving WENO by default. A NamedTuple
# `scalar_advection` that omits them would leave them on the model default, unbounded `Centered(order=2)`.
@testset "Breeze nested_atmosphere_model: closure tracers get bounded WENO advection" begin
    parent_grid = LatitudeLongitudeGrid(CPU(); size = (8, 8, 4),
                                        longitude = (-1.5, 1.5), latitude = (-1.5, 1.5),
                                        z = (0, 1), topology = (Bounded, Bounded, Bounded))
    parent = PrescribedAtmosphere(parent_grid, collect(0.0:1.0:2.0))
    set!(parent.temperature,       (x, y, z, t) -> 280.0)
    set!(parent.specific_humidity, (x, y, z, t) -> 0.005)
    set!(parent.velocities.u,      (x, y, z, t) -> 1.0)
    set!(parent.velocities.v,      (x, y, z, t) -> 0.0)
    set!(parent.pressure,          (x, y, z, t) -> 9.0e4)

    child_grid = LatitudeLongitudeGrid(CPU(); size = (8, 8, 8),
                                       longitude = (-1, 1), latitude = (-1, 1), z = (0, 1000),
                                       halo = (5, 5, 5), topology = (Bounded, Bounded, Bounded))

    closure = TKEBasedTurbulenceClosure()
    tke_name = only(Oceananigans.TurbulenceClosures.closure_required_tracers(closure))

    ext = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
    microphysics = ext.default_nested_microphysics()
    default = ext.default_nested_scalar_advection(microphysics, closure)
    @test haskey(default, tke_name)
    @test default[tke_name] isa WENO
    @test default[tke_name].bounds.minimum_value == 0
    @test default[tke_name].bounds.maximum_value == Inf
    @test !haskey(ext.default_nested_scalar_advection(microphysics), tke_name)   # no closure, no TKE entry

    nested = nested_atmosphere_model(parent, child_grid; initialize = false, closure,
                                     parent_condensates = (qᶜˡ = nothing, qᶜⁱ = nothing))
    child_tke_advection = nested.child.model.advection[tke_name]
    @test child_tke_advection isa WENO
    @test !(child_tke_advection isa Centered)
    @test !isnothing(child_tke_advection.bounds)
    @test child_tke_advection.bounds.minimum_value == 0
end

@testset "Breeze nested_atmosphere_model: time_discretization_kwargs override the acoustic defaults" begin
    parent_grid = LatitudeLongitudeGrid(CPU(); size = (8, 8, 4),
                                        longitude = (-1.5, 1.5), latitude = (-1.5, 1.5),
                                        z = (0, 1), topology = (Bounded, Bounded, Bounded))
    parent = PrescribedAtmosphere(parent_grid, collect(0.0:1.0:2.0))
    set!(parent.temperature,       (x, y, z, t) -> 280.0)
    set!(parent.specific_humidity, (x, y, z, t) -> 0.005)
    set!(parent.velocities.u,      (x, y, z, t) -> 1.0)
    set!(parent.velocities.v,      (x, y, z, t) -> 0.0)
    set!(parent.pressure,          (x, y, z, t) -> 9.0e4)

    child_grid = LatitudeLongitudeGrid(CPU(); size = (8, 8, 8),
                                       longitude = (-1, 1), latitude = (-1, 1), z = (0, 1000),
                                       halo = (5, 5, 5), topology = (Bounded, Bounded, Bounded))

    default = nested_atmosphere_model(parent, child_grid; initialize = false, parent_condensates = (qᶜˡ = nothing, qᶜⁱ = nothing))
    breeze_damping = Breeze.SplitExplicitTimeDiscretization().damping
    @test typeof(default.child.model.dynamics.time_discretization.damping) == typeof(breeze_damping)

    nested = nested_atmosphere_model(parent, child_grid; initialize = false,
                                     time_discretization_kwargs = (; damping = Breeze.NoDivergenceDamping()),
                                     parent_condensates = (qᶜˡ = nothing, qᶜⁱ = nothing))

    time_discretization = nested.child.model.dynamics.time_discretization
    @test time_discretization.damping isa Breeze.NoDivergenceDamping
    @test time_discretization.sponge isa UpperSponge
end

# ρw is damped implicitly in the acoustic solve (lid layer + lateral relaxation zone) rather than by an
# explicit `Relaxation`, which would cap Δt at ≈2.5 / damping_rate (12.5 s at the default 1/5 s⁻¹).
@testset "Breeze nested_atmosphere_model damps ρw implicitly over the lid and the lateral zone" begin
    parent_grid = LatitudeLongitudeGrid(CPU(); size = (8, 8, 4),
                                        longitude = (-1.5, 1.5), latitude = (-1.5, 1.5),
                                        z = (0, 1), topology = (Bounded, Bounded, Bounded))
    parent = PrescribedAtmosphere(parent_grid, collect(0.0:1.0:2.0))
    set!(parent.temperature,       (x, y, z, t) -> 280.0)
    set!(parent.specific_humidity, (x, y, z, t) -> 0.005)
    set!(parent.velocities.u,      (x, y, z, t) -> 1.0)
    set!(parent.velocities.v,      (x, y, z, t) -> 0.0)
    set!(parent.pressure,          (x, y, z, t) -> 9.0e4)

    child_grid = LatitudeLongitudeGrid(CPU(); size = (16, 16, 8),
                                       longitude = (-1, 1), latitude = (-1, 1), z = (0, 8000),
                                       halo = (5, 5, 5), topology = (Bounded, Bounded, Bounded))

    nested = nested_atmosphere_model(parent, child_grid; initialize = false, relaxation_rate = 1/300, relaxation_width = 3,
                                     parent_condensates = (qᶜˡ = nothing, qᶜⁱ = nothing))
    child = nested.child.model
    @test !(child.forcing.ρw isa Oceananigans.Forcings.Relaxation)

    γ = Array(interior(child.timestepper.substepper.sponge.damping_profile))
    @test maximum(γ) ≈ 1/5
    @test γ[1, 8, 1] > 0.1 * 1/5 # the wall column is damped all the way down
    @test γ[8, 8, 1] == 0      # the interior is undamped below the lid layer
    @test γ[8, 8, end] ≈ 1/5   # and fully damped at the lid
end

# The lateral boundary relaxation is keyed by the density-weighted prognostic, so a caller's own specific-key
# forcing combines with it rather than replacing it.
@testset "Lateral boundary relaxation survives a caller-supplied specific forcing" begin
    parent_grid = LatitudeLongitudeGrid(CPU(); size = (8, 8, 4),
                                        longitude = (-1.5, 1.5), latitude = (-1.5, 1.5),
                                        z = (0, 1), topology = (Bounded, Bounded, Bounded))
    parent = PrescribedAtmosphere(parent_grid, collect(0.0:1.0:2.0))
    set!(parent.temperature,       (x, y, z, t) -> 280.0)
    set!(parent.specific_humidity, (x, y, z, t) -> 0.005)
    set!(parent.velocities.u,      (x, y, z, t) -> 1.0)
    set!(parent.velocities.v,      (x, y, z, t) -> 0.0)
    set!(parent.pressure,          (x, y, z, t) -> 9.0e4)

    child_grid = LatitudeLongitudeGrid(CPU(); size = (8, 8, 8),
                                       longitude = (-1, 1), latitude = (-1, 1), z = (0, 1000),
                                       halo = (5, 5, 5), topology = (Bounded, Bounded, Bounded))

    nested = nested_atmosphere_model(parent, child_grid; initialize = false,
                                     relaxation_rate = 1/300,
                                     parent_condensates = (qᶜˡ = nothing, qᶜⁱ = nothing),
                                     forcing = (θ = Relaxation(rate = 1/600, target = 300.0),))

    ρθ_forcing = nested.child.model.forcing.ρθ
    @test ρθ_forcing isa MultipleForcings
    @test length(ρθ_forcing.forcings) == 2                       # boundary relaxation + the caller's θ forcing
    @test all(f -> f isa SpecificForcing, ρθ_forcing.forcings)   # both ρᵈ-weighted at kernel time

    # The relaxation is explicit: no solver would integrate the decay of an implicit one.
    implicit = Oceananigans.TurbulenceClosures.VerticallyImplicitTimeDiscretization()
    @test_throws ArgumentError nested_atmosphere_model(parent, child_grid; initialize = false, relaxation_rate = 1/300,
                                                       parent_condensates = (qᶜˡ = nothing, qᶜⁱ = nothing),
                                                       relaxation_time_discretization = implicit)
end

# On a Lambert-conformal child the relaxation zone follows the panel's walls (constant projected x or y),
# and the parent region is the lon/lat hull of the panel's faces.
@testset "Boundary relaxation mask and parent region follow a Lambert-conformal child's walls on $(arch)" for arch in test_architectures
    ext = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
    Nx, Ny, width = 40, 30, 5
    grid = ConformalConicGrid(arch; size = (Nx, Ny, 2), center = (-97.5, 38.5), spacing = 13e3,
                              standard_parallel = 38.5, z = (0, 1))

    mask = CenterField(grid)
    set!(mask, ext.boundary_relaxation_mask(grid, width))
    m = Array(interior(mask, :, :, 1))
    half_cell = ext.SmoothStepRamp()(0.5 / width)
    @test all(isapprox(m[i, j], half_cell) for i in 1:Nx for j in (1, Ny))
    @test all(isapprox(m[i, j], half_cell) for j in 1:Ny for i in (1, Nx))
    @test m[Nx ÷ 2, Ny ÷ 2] == 0

    box = BoundingBox(grid)
    cpu_grid = on_architecture(CPU(), grid)
    faces = [node(i, j, 1, cpu_grid, Face(), Face(), Center()) for i in 1:Nx+1, j in 1:Ny+1]
    @test box.longitude == extrema(first, faces)
    @test box.latitude  == extrema(x -> x[2], faces)
end

# The exchanger's 3-level window advances as the clock crosses parent intervals and back, with
# finite and physical prognostics throughout.
@testset "StateExchanger: 3-level window cycles across parent intervals on $(arch)" for arch in test_architectures
    ext = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)

    parent_grid = RectilinearGrid(arch; size = (8, 8, 4), x = (-1.5, 1.5), y = (-1.5, 1.5),
                                  z = (0, 1), topology = (Bounded, Bounded, Bounded))
    times  = [0.0, 1.0, 2.0, 3.0, 4.0]                         # 5 levels ⇒ the 3-level window can cycle
    parent = PrescribedAtmosphere(parent_grid, times)
    set!(parent.temperature,       (x, y, z, t) -> 280 + t)    # time-varying ⇒ cycling changes values
    set!(parent.specific_humidity, (x, y, z, t) -> 0.005)
    set!(parent.velocities.u,      (x, y, z, t) -> 1.0)
    set!(parent.velocities.v,      (x, y, z, t) -> 0.0)
    set!(parent.pressure,          (x, y, z, t) -> 9.0e4)

    constants = ThermodynamicConstants()
    exchanger = ext.state_exchanger(parent, 1.0e5, constants; condensates = (qᶜˡ = nothing, qᶜⁱ = nothing))
    prog      = exchanger.prognostic
    exchange  = NumericalEarth.NestedModels.exchange_state!

    # Initial fill at t = times[1] = 0 ⇒ window start = 1 (resident levels 1, 2, 3).
    @test prog.ρᵈ.backend.start == 1
    @test all(isfinite, Array(interior(prog.ρθ[1])))

    # Cross to a later interval ⇒ the window cycles forward (start = clamp(n₁, 1, N-2)).
    exchange(exchanger, 2.5)                                    # bracket n₁ = 3 ⇒ start = 3 (levels 3, 4, 5)
    @test prog.ρᵈ.backend.start == 3
    @test all(isfinite, Array(interior(prog.ρθ[3])))
    θ = Array(interior(prog.ρθ[3])) ./ Array(interior(prog.ρᵈ[3]))
    @test all(250 .< θ .< 400)                                 # physical potential temperature

    # Cycle back toward the 1st interval.
    exchange(exchanger, 0.5)                                    # bracket n₁ = 1 ⇒ start = 1
    @test prog.ρᵈ.backend.start == 1

    # An exchange interval holds levels from the bracket of its start to the level above its end.
    exchange(exchanger, 1.5, 2.5)                               # levels 2, 3, 4
    @test prog.ρᵈ.backend.start == 2
    @test_throws ArgumentError exchange(exchanger, 0.5, 2.5)    # needs levels 1 to 4

    # reconstruct_parent_state reads the parent's FULL-memory fields, not the windowed levels: with the
    # window parked forward, a reconstruction at t = 0 still recovers the parent's t = 0 state
    # (T = 280 + t, condensate-free), proving no residency aliasing.
    #
    # Condensate-free is not dry: qᵛ = 0.005 makes Rᵐ/cᵖᵐ differ from Rᵈ/cᵖᵈ by ≈0.02 K here.
    reconstruct = NumericalEarth.NestedModels.reconstruct_parent_state
    θˡⁱ_of(T) = with_temperature(LiquidIcePotentialTemperatureState(0.0, MoistureMassFractions(0.005),
                                                                    1e5, 9.0e4), T, constants).potential_temperature
    exchange(exchanger, 2.5)                                    # park the window forward
    θ₀ = Array(interior(reconstruct(exchanger, 0.0).θˡⁱ))
    θ₃ = Array(interior(reconstruct(exchanger, 3.0).θˡⁱ))
    @test all(θ₀ .≈ θˡⁱ_of(280.0))
    @test all(θ₃ .≈ θˡⁱ_of(283.0))
end

# Every liquid and ice hydrometeor the parent carries — cloud liquid and rain, cloud ice and snow —
# is mass that is not dry gas, so it loads the density through the mixture gas constant
# (ρ = p / (Rᵐ T), Rᵐ = (1 − qᵗ) Rᵈ + qᵛ Rᵛ) and enters qᵗ.
@testset "StateExchanger: cloud + precipitation load the density on $(arch)" for arch in test_architectures
    ext = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
    reconstruct = NumericalEarth.NestedModels.reconstruct_parent_state

    parent_grid = RectilinearGrid(arch; size = (4, 4, 2), x = (-1, 1), y = (-1, 1),
                                  z = (0, 1), topology = (Bounded, Bounded, Bounded))
    times = [0.0, 1.0, 2.0]
    hydrometeor() = FieldTimeSeries{Center, Center, Center}(parent_grid, times)
    qᶜˡ, qʳ, qᶜⁱ, qˢ = hydrometeor(), hydrometeor(), hydrometeor(), hydrometeor()
    set!(qᶜˡ, (x, y, z, t) -> 1.0e-3)   # cloud liquid
    set!(qʳ,  (x, y, z, t) -> 1.5e-3)   # rain
    set!(qᶜⁱ, (x, y, z, t) -> 4.0e-4)   # cloud ice
    set!(qˢ,  (x, y, z, t) -> 2.0e-3)   # snow
    parent = PrescribedAtmosphere(parent_grid, times; microphysical_variables = (; qᶜˡ, qʳ, qᶜⁱ, qˢ))
    set!(parent.temperature,       (x, y, z, t) -> 280.0)
    set!(parent.specific_humidity, (x, y, z, t) -> 0.005)
    set!(parent.velocities.u,      (x, y, z, t) -> 1.0)
    set!(parent.velocities.v,      (x, y, z, t) -> 0.0)
    set!(parent.pressure,          (x, y, z, t) -> 9.0e4)

    constants = ThermodynamicConstants()
    exchanger = ext.state_exchanger(parent, 1.0e5, constants)   # default condensates ⇒ all four species
    state     = reconstruct(exchanger, 0.0)

    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = vapor_gas_constant(constants)
    qᵛ, T, p = 0.005, 280.0, 9.0e4
    qˡ = 1.0e-3 + 1.5e-3            # total liquid: cloud + rain
    qⁱ = 4.0e-4 + 2.0e-3            # total ice: cloud ice + snow
    Rᵐ = (1 - qᵛ - qˡ - qⁱ) * Rᵈ + qᵛ * Rᵛ
    ρ  = p / (Rᵐ * T)

    @test all(Array(interior(state.qᵗ))            .≈ qᵛ + qˡ + qⁱ)       # qᵗ counts every hydrometeor
    @test all(Array(interior(state.ρ))             .≈ ρ)                   # ρ = Breeze's mixture-gas EOS
    @test all(Array(interior(exchanger.prognostic.ρᵈ[1])) .≈ ρ * (1 - (qᵛ + qˡ + qⁱ)))  # kernel path

    # Dropping rain + snow (cloud-only) gives a measurably different, biased density.
    ρ_cloud_only = p / (((1 - qᵛ - 1.0e-3 - 4.0e-4) * Rᵈ + qᵛ * Rᵛ) * T)
    @test !isapprox(ρ, ρ_cloud_only; rtol = 1e-6)
end

@testset "StateExchanger: moving-window interpolation never aliases nonresident time slots on $(arch)" for arch in test_architectures
    ext = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)

    parent_grid = RectilinearGrid(arch; size = (8, 8, 4), x = (-1.5, 1.5), y = (-1.5, 1.5),
                                  z = (0, 1), topology = (Bounded, Bounded, Bounded))
    times  = [0.0, 1.0, 2.0, 3.0, 4.0]
    parent = PrescribedAtmosphere(parent_grid, times)
    set!(parent.temperature,       (x, y, z, t) -> 280 + 5t)
    set!(parent.specific_humidity, (x, y, z, t) -> 0.005)
    set!(parent.velocities.u,      (x, y, z, t) -> 1.0)
    set!(parent.velocities.v,      (x, y, z, t) -> 0.0)
    set!(parent.pressure,          (x, y, z, t) -> 9.0e4)

    constants = ThermodynamicConstants()
    exchanger = ext.state_exchanger(parent, 1.0e5, constants; condensates = (qᶜˡ = nothing, qᶜⁱ = nothing))
    prog      = exchanger.prognostic
    exchange  = NumericalEarth.NestedModels.exchange_state!

    exchange(exchanger, 1.1) # start = 2, resident time indices are 2, 3, 4.
    fts = prog.ρθ
    @test fts.backend.start == 2
    @test length(fts.backend) == 3

    # A runtime boundary/relaxation kernel uses elementwise interpolation, which computes memory slots
    # directly under @inbounds. A query whose time bracket touches global index 5 must not map to slot 4
    # of this 3-slot moving window; that is an out-of-bounds GPU read, unlike the full-memory path.
    _, n₁, n₂ = interpolating_time_indices(fts.time_indexing, fts.times, 3.5)
    m₁ = memory_index(fts.backend, fts.time_indexing, length(fts.times), n₁)
    m₂ = memory_index(fts.backend, fts.time_indexing, length(fts.times), n₂)
    @test 1 ≤ m₁ ≤ length(fts.backend)
    @test 1 ≤ m₂ ≤ length(fts.backend)
end

@testset "StateExchanger: a streaming parent's window stays put over the last interval" begin
    ext = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)

    parent_grid = RectilinearGrid(CPU(); size = (4, 4, 2), x = (-1.5, 1.5), y = (-1.5, 1.5),
                                  z = (0, 1), topology = (Bounded, Bounded, Bounded))
    times = 0.0:1.0:4.0
    path = joinpath(mktempdir(), "parent_temperature.jld2")
    on_disk = FieldTimeSeries{Center, Center, Center}(parent_grid, times; backend = OnDisk(), path, name = "T")
    field = CenterField(parent_grid)
    for n in eachindex(times)
        set!(field, 280 + times[n])
        set!(on_disk, field, n)
    end

    temperature = FieldTimeSeries(path, "T"; backend = InMemory(3), time_indexing = Cyclical(), architecture = CPU())
    parent = PrescribedAtmosphere(parent_grid, collect(times); temperature)
    set!(parent.specific_humidity, (x, y, z, t) -> 0.005)
    set!(parent.pressure, (x, y, z, t) -> 9.0e4)

    exchanger = ext.state_exchanger(parent, 1.0e5, ThermodynamicConstants(); condensates = (qᶜˡ = nothing, qᶜⁱ = nothing))

    # The child window is clamped at levels 3:5 and the parent, stepped to 3.5, needs levels 4 and 5.
    for _ in 1:2
        NumericalEarth.NestedModels.exchange_state!(exchanger, 3.5)
        parent.clock.time = 3.5
        update_state!(parent)
        @test temperature.backend.start == 3
    end
end

@testset "StateExchanger: moving-window runtime queries match full-memory queries on CPU()" begin
    ext = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)

    function parent_for_exchanger_equivalence()
        parent_grid = RectilinearGrid(CPU(); size = (8, 8, 4), x = (-1.5, 1.5), y = (-1.5, 1.5),
                                      z = (0, 1), topology = (Bounded, Bounded, Bounded))
        times = collect(0.0:1.0:6.0)
        parent = PrescribedAtmosphere(parent_grid, times)
        set!(parent.temperature,       (x, y, z, t) -> 280 + 5t + 3x - 2y + z)
        set!(parent.specific_humidity, (x, y, z, t) -> 0.005 + 1e-4*t + 1e-5*x)
        set!(parent.velocities.u,      (x, y, z, t) -> 1 + 0.1t + x)
        set!(parent.velocities.v,      (x, y, z, t) -> -0.2 + 0.05t + y)
        set!(parent.pressure,          (x, y, z, t) -> 9.0e4 + 10t + 100x - 50y)
        return parent
    end

    constants = ThermodynamicConstants()
    condensates = (qᶜˡ = nothing, qᶜⁱ = nothing)
    moving = ext.state_exchanger(parent_for_exchanger_equivalence(), 1.0e5, constants; condensates,
                                 time_indices_in_memory = 3)
    full = ext.state_exchanger(parent_for_exchanger_equivalence(), 1.0e5, constants; condensates,
                               time_indices_in_memory = 7)
    exchange = NumericalEarth.NestedModels.exchange_state!
    field_names = (:ρᵈ, :ρθ, :ρqᵛᵉ, :ρu, :ρv)
    indices = ((1, 1, 1), (2, 2, 2), (8, 8, 4))

    for step_end_time in (0.5, 1.1, 2.1, 3.1, 4.1, 5.1)
        step_start_time = max(0, step_end_time - 0.2)
        exchange(moving, step_start_time, step_end_time)
        exchange(full, step_start_time, step_end_time)

        for query_time in (step_start_time, step_end_time)
            for name in field_names
                moving_fts = getproperty(moving.prognostic, name)
                full_fts = getproperty(full.prognostic, name)

                for I in indices
                    moving_value = moving_fts[I..., Time(query_time)]
                    full_value = full_fts[I..., Time(query_time)]
                    @test isapprox(moving_value, full_value; rtol=1e-5, atol=1e-6)
                end
            end
        end
    end
end

# The exchanger refreshes at the end of a step, so on a step that crosses a parent node the child's
# start-of-step sub-stages query the window one interval below its resident levels. Such a query must
# return finite, physical values.
@testset "StateExchanger: windowed query across a parent node is finite + physical on $(arch)" for arch in test_architectures
    ext = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)

    parent_grid = RectilinearGrid(arch; size = (8, 8, 4), x = (-1.5, 1.5), y = (-1.5, 1.5),
                                  z = (0, 1), topology = (Bounded, Bounded, Bounded))
    times  = [0.0, 1.0, 2.0, 3.0, 4.0]                         # 5 levels ⇒ the 3-level window is a strict subset
    parent = PrescribedAtmosphere(parent_grid, times)
    set!(parent.temperature,       (x, y, z, t) -> 280 + 5t)   # linear in t ⇒ a correct interpolation is exact
    set!(parent.specific_humidity, (x, y, z, t) -> 0.005)
    set!(parent.velocities.u,      (x, y, z, t) -> 1.0)
    set!(parent.velocities.v,      (x, y, z, t) -> 0.0)
    set!(parent.pressure,          (x, y, z, t) -> 9.0e4)

    constants = ThermodynamicConstants()
    exchanger = ext.state_exchanger(parent, 1.0e5, constants; condensates = (qᶜˡ = nothing, qᶜⁱ = nothing))
    prog      = exchanger.prognostic
    exchange  = NumericalEarth.NestedModels.exchange_state!
    # Condensate-free but moist (qᵛ = 0.005): θˡⁱ carries the mixture exponent Rᵐ/cᵖᵐ.
    θtrue(t) = with_temperature(LiquidIcePotentialTemperatureState(0.0, MoistureMassFractions(0.005),
                                                                   1e5, 9.0e4),
                                280 + 5t, constants).potential_temperature

    # Baseline: an in-window query is correct.
    exchange(exchanger, 0.5)                                    # bracket n₁ = 1 ⇒ start = 1 (levels 1,2,3)
    @test prog.ρᵈ.backend.start == 1
    θin = Array(interior(prog.ρθ[Time(0.5)])) ./ Array(interior(prog.ρᵈ[Time(0.5)]))
    @test all(isapprox.(θin, θtrue(0.5); rtol = 1e-4))

    # A step from t = 1.9 to 2.1 crosses the node at t = 2: the window advances to start = 2 (times
    # [1, 2, 3]), so the child's start-of-step query at t = 1.9 still falls inside the resident levels.
    exchange(exchanger, 1.9, 2.1)
    @test prog.ρᵈ.backend.start == 2

    ρθq = Array(interior(prog.ρθ[Time(1.9)]))
    ρdq = Array(interior(prog.ρᵈ[Time(1.9)]))
    @test all(isfinite, ρθq)                    # a 2-level window would read an evicted level here
    @test all(isfinite, ρdq)
    @test all(0.05 .< ρdq .< 2.0)               # physical dry density (not a stale/aliased value)
    θq = ρθq ./ ρdq
    @test all(250 .< θq .< 400)                 # physical θ
    @test all(isapprox.(θq, θtrue(1.9); rtol = 1e-4))   # linear in t ⇒ exact
end

# The full coupled Breeze child steps across a window move and its prognostics stay finite. A uniform
# synthetic parent with 4 s node spacing reaches the move (crossing node 3 at t = 8 s) in a few
# acoustically stable steps.
@testset "Nested child survives a derived-window move (moving-window regression) on $(arch)" for arch in test_architectures
    ext   = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
    times = [0.0, 4.0, 8.0, 12.0, 16.0]        # 5 levels ⇒ the 3-level window moves when crossing node #3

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

    # Default microphysics: with CloudMicrophysics unloaded (as in the test env) this is the Breeze-native
    # `SaturationAdjustment(WarmPhaseEquilibrium())` — no extra dependency needed to exercise the seam.
    model = nested_atmosphere_model(parent, child_grid;
                relaxation_rate = 1/300, relaxation_width = 3, base_pressure = 1e5,
                coriolis = nothing, terrain = nothing, parent_condensates = nothing,
                time_indices_in_memory = 3)

    sim = Simulation(model; Δt = 0.5, stop_time = 10.0)
    conjure_time_step_wizard!(sim, IterationInterval(1); cfl = 0.3, max_Δt = 2.0)
    run!(sim)

    @test model.exchanger.prognostic.ρᵈ.backend.start > 1        # actually crossed the window move
    @test model.clock.time ≥ 10.0 - 2.0                          # reached the end (no NaN Δt stall)
    for (name, field) in pairs(prognostic_fields(model.child.model))
        @test all(isfinite, Array(interior(field)))
    end
end

# Over terrain, the child's initial u and v match a sheared parent at each face's physical height.
@testset "Nested child over terrain initializes u, v at their physical face heights on $(arch)" for arch in test_architectures
    ext = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
    parent_u(z) = 8 + 2e-3 * z
    parent_v(z) = -3 + 1e-3 * z

    parent_grid = LatitudeLongitudeGrid(arch; size = (12, 12, 32),
                                        longitude = (-2, 2), latitude = (34.6, 38.6),
                                        z = (0, 16000), halo = (5, 5, 5),
                                        topology = (Bounded, Bounded, Bounded))
    parent = PrescribedAtmosphere(parent_grid, [0.0, 4.0])
    set!(parent.temperature,       (λ, φ, z, t) -> 288 - 6.5e-3 * z)
    set!(parent.specific_humidity, (λ, φ, z, t) -> 0.006)
    set!(parent.velocities.u,      (λ, φ, z, t) -> parent_u(z))
    set!(parent.velocities.v,      (λ, φ, z, t) -> parent_v(z))
    set!(parent.pressure,          (λ, φ, z, t) -> 1e5 * exp(-z / 8000))

    z = TerrainFollowingVerticalDiscretization(collect(range(0, 16000, length = 17)))
    child_grid = LatitudeLongitudeGrid(arch; size = (8, 8, 16),
                                       longitude = (-1, 1), latitude = (35.6, 37.6), z,
                                       halo = (5, 5, 5), topology = (Bounded, Bounded, Bounded))
    terrain = Field{Center, Center, Nothing}(child_grid)
    set!(terrain, (λ, φ) -> 1000 * exp(-(λ^2 + (φ - 36.6)^2) / 0.25))

    model = nested_atmosphere_model(parent, child_grid; terrain, terrain_smoothing_passes = 0,
                                    base_pressure = 1e5, coriolis = nothing, parent_condensates = nothing)

    expected_u = XFaceField(child_grid); set!(expected_u, (λ, φ, z) -> parent_u(z))
    expected_v = YFaceField(child_grid); set!(expected_v, (λ, φ, z) -> parent_v(z))
    @test maximum(abs, Array(interior(model.child.model.velocities.u)) .- Array(interior(expected_u))) < 0.05
    @test maximum(abs, Array(interior(model.child.model.velocities.v)) .- Array(interior(expected_v))) < 0.05
end

# `terrain_blend_length` is a physical length converted to a cell count per grid, so the blend slope is
# resolution-invariant: a 4×-finer grid gets ~4× the cells.
@testset "default_terrain_blend_width: physical length gives a resolution-invariant slope" begin
    ext = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
    lon, lat = (-98.8, -96.2), (35.4, 37.8)
    coarse = LatitudeLongitudeGrid(size = (24, 22, 4); longitude = lon, latitude = lat, z = (0, 1e4),
                                   topology = (Bounded, Bounded, Bounded))
    fine   = LatitudeLongitudeGrid(size = (96, 88, 4); longitude = lon, latitude = lat, z = (0, 1e4),
                                   topology = (Bounded, Bounded, Bounded))
    wc = ext.default_terrain_blend_width(coarse, 60_000)
    wf = ext.default_terrain_blend_width(fine, 60_000)
    @test wc ≥ 1
    @test wf ≥ 3 * wc          # 4×-finer grid ⇒ ~4× cells (fixed physical width, not fixed cells)
    # physical blend width ≈ the requested length at both resolutions
    Δxc = minimum_xspacing(coarse, Center(), Center(), Center())
    Δxf = minimum_xspacing(fine,   Center(), Center(), Center())
    @test isapprox(wc * Δxc, 60_000; rtol = 0.2)
    @test isapprox(wf * Δxf, 60_000; rtol = 0.2)
end

# Strips cut from the same parent drive the child exactly as the full-domain parent does.
@testset "BoundaryPrescribedComponent strips reproduce the full-domain parent on $(arch)" for arch in test_architectures
    ext   = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
    times = [0.0, 4.0, 8.0, 12.0, 16.0]

    function parent_atmosphere(longitude, latitude, Nx, Ny, times = times)
        grid = LatitudeLongitudeGrid(arch; size = (Nx, Ny, 8), longitude, latitude, z = (0, 16000),
                                     halo = (5, 5, 5), topology = (Bounded, Bounded, Bounded))
        atmosphere = PrescribedAtmosphere(grid, times)
        set!(atmosphere.temperature,       (λ, φ, z, t) -> 288 - 6.5e-3 * z + λ + t / 4)
        set!(atmosphere.specific_humidity, (λ, φ, z, t) -> 0.006)
        set!(atmosphere.velocities.u,      (λ, φ, z, t) -> 8 + t / 10)
        set!(atmosphere.velocities.v,      (λ, φ, z, t) -> φ - 36.6)
        set!(atmosphere.pressure,          (λ, φ, z, t) -> 1e5 * exp(-z / 8000))
        return atmosphere
    end

    # Each strip is a sub-window of the full parent's 1/3° lattice.
    full = parent_atmosphere((-2, 2), (34.6, 38.6), 12, 12)
    strips = BoundaryPrescribedComponent(west  = parent_atmosphere((-2, 0), (34.6, 38.6), 6, 12),
                                         east  = parent_atmosphere((0, 2),  (34.6, 38.6), 6, 12),
                                         south = parent_atmosphere((-2, 2), (34.6, 36.6), 12, 6),
                                         north = parent_atmosphere((-2, 2), (36.6, 38.6), 12, 6))

    child_grid = LatitudeLongitudeGrid(arch; size = (8, 8, 8),
                                       longitude = (-1, 1), latitude = (35.6, 37.6),
                                       z = (0, 16000), halo = (5, 5, 5),
                                       topology = (Bounded, Bounded, Bounded))

    nest(parent, relaxation_rate) = nested_atmosphere_model(parent, child_grid; relaxation_rate, relaxation_width = 3,
                                                            base_pressure = 1e5, coriolis = nothing,
                                                            parent_condensates = nothing)
    full_model      = nest(full, 1/30)
    strip_model     = nest(strips, 1/30)
    unrelaxed_model = nest(full, nothing)

    # The strip child starts from a one-time full-domain snapshot, as the dataset-driven constructor does.
    snapshot = parent_atmosphere((-2, 2), (34.6, 38.6), 12, 12, times[1:1])
    initial_states = (full_model.exchanger.prognostic,
                      ext.child_prognostic_state(snapshot, strip_model.exchanger),
                      unrelaxed_model.exchanger.prognostic)

    for (model, prognostic) in zip((full_model, strip_model, unrelaxed_model), initial_states)
        ext.initialize_nested_child!(model; balancer = false, prognostic)
        for _ in 1:8
            time_step!(model, 0.5)
        end
    end

    for (name, full_field) in pairs(prognostic_fields(full_model.child.model))
        difference(model) = maximum(abs, Field(prognostic_fields(model.child.model)[name] - full_field))
        scale = maximum(abs, full_field)
        @test difference(strip_model) ≤ 1e-12 * scale
        name in (:ρθ, :ρu, :ρv) && @test difference(unrelaxed_model) > 1e-6 * scale
    end

    # Resume both in memory and from a checkpoint loaded into a fresh child.
    function strip_simulation(stop_iteration)
        model = nest(strips, 1/30)
        ext.initialize_nested_child!(model; balancer = false, prognostic = initial_states[2])
        return Simulation(model; Δt = 0.5, stop_iteration, verbose = false)
    end

    simulation = strip_simulation(4)
    run!(simulation)
    restarted = strip_simulation(8)
    mktempdir() do dir
        filepath = joinpath(dir, "strips.jld2")
        Oceananigans.OutputWriters.checkpoint(simulation; filepath)
        set!(restarted; checkpoint=filepath)
    end

    # The surface exchange reads these fields before the first resumed step.
    for name in (:θ, :u, :v)
        expected = fields(simulation.model)[name]
        actual = fields(restarted.model)[name]
        @test maximum(abs, Field(actual - expected)) == 0
    end
    run!(restarted)
    simulation.stop_iteration = 8
    run!(simulation)

    for resumed in (simulation, restarted)
        for (name, field) in pairs(prognostic_fields(strip_model.child.model))
            actual = prognostic_fields(resumed.model.child.model)[name]
            @test maximum(abs, Field(actual - field)) == 0
        end
    end
end

# A side that borders another rank is interior to the nested domain: its source need not bracket it,
# the terrain is not blended toward the parent there, and the boundary relaxation leaves it alone.
@testset "A rank seam is interior to the nested domain on $(arch)" for arch in test_architectures
    ext = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
    times = [0.0, 4.0]

    function parent_atmosphere(longitude, latitude, times = times)
        grid = LatitudeLongitudeGrid(arch; size = (6, 6, 8), longitude, latitude, z = (0, 16000),
                                     halo = (5, 5, 5), topology = (Bounded, Bounded, Bounded))
        atmosphere = PrescribedAtmosphere(grid, times)
        set!(atmosphere.temperature,       (λ, φ, z, t) -> 288 - 6.5e-3 * z)
        set!(atmosphere.specific_humidity, (λ, φ, z, t) -> 0.006)
        set!(atmosphere.velocities.u,      (λ, φ, z, t) -> 8)
        set!(atmosphere.velocities.v,      (λ, φ, z, t) -> 1)
        set!(atmosphere.pressure,          (λ, φ, z, t) -> 1e5 * exp(-z / 8000))
        return atmosphere
    end

    strips = BoundaryPrescribedComponent(west  = parent_atmosphere((-2, 0), (34.6, 38.6)),
                                         east  = parent_atmosphere((0, 2),  (34.6, 38.6)),
                                         south = parent_atmosphere((-2, 2), (34.6, 36.6)),
                                         north = parent_atmosphere((-2, 2), (36.6, 38.6)))

    child_grid = LatitudeLongitudeGrid(arch; size = (8, 8, 8),
                                       longitude = (-1, 1), latitude = (35.6, 37.6),
                                       z = (0, 16000), halo = (5, 5, 5),
                                       topology = (Sides{Connected, Closed}, Bounded, Bounded))
    Nx, Ny, _ = size(child_grid)
    width = 3

    nested = nested_atmosphere_model(strips, child_grid; relaxation_rate = 1/30, relaxation_width = width,
                                     base_pressure = 1e5, coriolis = nothing, parent_condensates = nothing)

    # A source wholly east of the west seam, which a domain boundary would reject.
    east_of_seam = parent_atmosphere((-0.5, 0), (34.6, 38.6))
    @test regularize_boundary_condition(Interpolated(east_of_seam.temperature), child_grid,
                                        (Center(), Center(), Center()), 1, LeftBoundary) isa Interpolated

    # The terrain blends toward the parent at the east wall but not at the west seam.
    elevation        = Field{Center, Center, Nothing}(child_grid)
    parent_elevation = Field{Center, Center, Nothing}(child_grid)
    set!(elevation, 1)
    blend_parent_terrain!(elevation, parent_elevation; width)
    blended = Array(interior(elevation, :, Ny ÷ 2, 1))
    @test blended[1] == 1
    @test blended[Nx] == 0

    # The relaxation adds no tendency in the west strip, while the south strip reaches the seam corner.
    snapshot = parent_atmosphere((-2, 2), (34.6, 38.6), times[1:1])
    prognostic = ext.child_prognostic_state(snapshot, nested.exchanger)
    ext.initialize_nested_child!(nested; balancer = false, prognostic)
    set!(nested.child.model, θ = 300)

    Gρθ = nested.child.model.timestepper.Gⁿ.ρθ
    fill!(Gρθ, 0)
    nested.child.callbacks[:boundary_relaxation](nested.child.model)
    G = Array(interior(Gρθ, :, :, 1))
    @test all(iszero, G[1:width, width+1:Ny-width])
    @test all(!iszero, G[Nx-width+1:Nx, :])
    @test all(!iszero, G[1:width, 1:width])
end

@testset "StateExchanger: a single-time parent fills its derived state on $(arch)" for arch in test_architectures
    ext = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
    grid = LatitudeLongitudeGrid(arch; size = (6, 6, 4), longitude = (-2, 2), latitude = (34, 38), z = (0, 16000),
                                 halo = (5, 5, 5), topology = (Bounded, Bounded, Bounded))
    parent = PrescribedAtmosphere(grid, [0.0])
    set!(parent.temperature,       (λ, φ, z, t) -> 288 - 6.5e-3 * z)
    set!(parent.specific_humidity, (λ, φ, z, t) -> 0.006)
    set!(parent.velocities.u,      (λ, φ, z, t) -> 8)
    set!(parent.velocities.v,      (λ, φ, z, t) -> 1)
    set!(parent.pressure,          (λ, φ, z, t) -> 1e5 * exp(-z / 8000))

    exchanger = ext.state_exchanger(parent, 1e5, ThermodynamicConstants(); condensates = nothing)
    ρᵈ = Array(interior(exchanger.prognostic.ρᵈ[1]))
    @test all(isfinite, ρᵈ) && all(>(0), ρᵈ)
end

# A prescribed parent takes the child's clock after every step, with no branch on the gap between
# the clocks (issue #816), and follows it back when it starts ahead.
@testset "NestedModel: a prescribed parent follows the child's clock" begin
    grid = RectilinearGrid(size = (4, 4, 4), extent = (1, 1, 1), topology = (Periodic, Periodic, Bounded))
    parent = PrescribedAtmosphere(grid, [0.0, 10.0])
    nested = NumericalEarth.NestedModels.NestedModel(parent, HydrostaticFreeSurfaceModel(grid))

    for _ in 1:3
        time_step!(nested, 1.0)
    end
    @test parent.clock.time == nested.child.model.clock.time == 3
    @test parent.clock.iteration == nested.child.model.clock.iteration == 3

    parent.clock.time = 7
    time_step!(nested, 1.0)
    @test parent.clock.time == nested.child.model.clock.time == 4
end

# A live parent and its child each step with their own Δt and meet at every exchange time.
function exchange_test_nest(; parent_Δt, child_Δt)
    grid = RectilinearGrid(size = (4, 4, 4), extent = (1, 1, 1), topology = (Periodic, Periodic, Bounded))
    parent = Simulation(NonhydrostaticModel(grid); Δt = parent_Δt, verbose = false)
    child = Simulation(NonhydrostaticModel(grid); Δt = child_Δt, verbose = false)
    return NestedModel(parent, child)
end

@testset "NestedModel: parent and child subcycle to each exchange time" begin
    nested = exchange_test_nest(parent_Δt = 0.5, child_Δt = 0.25)
    parent_clock = nested.parent.model.clock
    child_clock = nested.child.model.clock

    for n in 1:3
        time_step!(nested, 1.0)
        @test parent_clock.time == child_clock.time == nested.clock.time == n
    end
    @test parent_clock.iteration == 6
    @test child_clock.iteration == 12
    @test nested.clock.iteration == 3
end

@testset "NestedSimulation advances two models without explicit simulations" begin
    grid = RectilinearGrid(size = (2, 2, 2), extent = (1, 1, 1))
    parent = NonhydrostaticModel(grid)
    child = NonhydrostaticModel(grid)
    simulation = NestedSimulation(parent, child; Δt = 0.1, stop_iteration = 2, verbose = false)
    run!(simulation)
    @test parent.clock.time == child.clock.time == time(simulation) == 0.2
    @test parent.clock.iteration == child.clock.iteration == 2
end

@testset "NestedModel lands on exchanges with schedule alignment disabled" begin
    nested = exchange_test_nest(parent_Δt = 0.4, child_Δt = 0.3)
    nested.parent.align_time_step = nested.child.align_time_step = false
    for n in 1:2
        time_step!(nested, 1.0)
        @test time(nested.parent) == time(nested.child) == nested.clock.time == n
    end
    @test nested.parent.Δt == 0.4
    @test nested.child.Δt == 0.3
end

@testset "NestedModel: rounding Float32 exchange times does not add child steps" begin
    grid = RectilinearGrid(Float32; size = (2, 2, 2), extent = (1, 1, 1))
    parent = Simulation(NonhydrostaticModel(grid); Δt = Inf, verbose = false)
    child = Simulation(NonhydrostaticModel(grid); Δt = 0.1, verbose = false)
    nested = NestedModel(parent, child)
    times = Float64[]
    add_callback!(child, sim -> push!(times, time(sim)), TimeInterval(Float64(0.3f0)))

    for n in 1:3
        time_step!(nested, 0.1)
        @test child.model.clock.iteration == n
        @test child.model.clock.time == parent.model.clock.time == Float32(nested.clock.time)
    end
    @test last(times) == child.model.clock.time
    @test child.Δt == 0.1f0
end

@testset "NestedModel: an incommensurate child Δt still lands on the exchange time" begin
    nested = exchange_test_nest(parent_Δt = 1.0, child_Δt = 0.3)
    child = nested.child

    time_step!(nested, 1.0)
    @test child.model.clock.time == 1
    @test child.model.clock.iteration == 4
    @test child.Δt == 0.3
end

@testset "NestedModel: three levels meet at every exchange time" begin
    grid = RectilinearGrid(size = (4, 4, 4), extent = (1, 1, 1), topology = (Periodic, Periodic, Bounded))
    coarse = Simulation(NonhydrostaticModel(grid); Δt = 1.0, verbose = false)
    medium = Simulation(NonhydrostaticModel(grid); Δt = 0.5, verbose = false)
    fine = Simulation(NonhydrostaticModel(grid); Δt = 0.25, verbose = false)

    nest = NestedModel(NestedSimulation(coarse, medium; Δt = 1.0, verbose = false), fine)
    for _ in 1:2
        time_step!(nest, 1.0)
    end

    @test coarse.model.clock.time == medium.model.clock.time == fine.model.clock.time == 2
    @test (coarse.model.clock.iteration, medium.model.clock.iteration, fine.model.clock.iteration) == (2, 4, 8)
end

@testset "NestedSimulation: stop_time lands every level" begin
    nested = exchange_test_nest(parent_Δt = 0.4, child_Δt = 0.15)
    simulation = Simulation(nested; Δt = 0.4, stop_time = 1.0, verbose = false)
    run!(simulation)

    @test nested.parent.model.clock.time == nested.child.model.clock.time == 1
end

@testset "NestedSimulation: picks up from a checkpoint (adaptive = $adaptive)" for adaptive in (false, true)
    dir = mktempdir()
    function nested_simulation(stop_time)
        nested = exchange_test_nest(parent_Δt = 0.5, child_Δt = 0.25)
        if adaptive
            for sim in (nested.parent, nested.child)
                conjure_time_step_wizard!(sim, IterationInterval(1); cfl = 0.4)
            end
        end
        set!(nested.parent.model, u = (x, y, z) -> sin(2π * x) * z, v = (x, y, z) -> cos(2π * y))
        set!(nested.child.model, u = (x, y, z) -> cos(2π * y) * z, v = (x, y, z) -> sin(2π * x))
        return Simulation(nested; Δt = 1.0, stop_time, verbose = false)
    end

    function checkpointed_simulation(stop_time)
        simulation = nested_simulation(stop_time)
        simulation.output_writers[:checkpointer] = Checkpointer(simulation.model; schedule = IterationInterval(1), dir, prefix = "nested")
        return simulation
    end

    run!(checkpointed_simulation(2))
    simulation = checkpointed_simulation(3)
    run!(simulation; pickup = true)

    reference = nested_simulation(3)
    run!(reference)

    nested = simulation.model
    @test nested.clock.iteration == 3
    @test nested.parent.model.clock.time == nested.child.model.clock.time == 3
    if !adaptive
        @test nested.child.model.clock.iteration == 12
    end

    for level in (:parent, :child)
        restarted = getproperty(nested, level)
        uninterrupted = getproperty(reference.model, level)
        @test restarted.Δt == uninterrupted.Δt
        @test restarted.model.clock.iteration == uninterrupted.model.clock.iteration
        for name in (:u, :v, :w)
            @test interior(fields(restarted.model)[name]) == interior(fields(uninterrupted.model)[name])
        end
    end
end

@testset "NestedModel: rejects model callbacks on the outer Simulation" begin
    nested = exchange_test_nest(parent_Δt = 1.0, child_Δt = 1.0)
    callback = Callback(model -> nothing, IterationInterval(1); callsite = Oceananigans.TendencyCallsite())
    @test_throws ArgumentError time_step!(nested, 1.0; callbacks = (callback,))
end

# `interpolate` locates the vertical through the source grid's `znodes`, which on a terrain-following
# grid are the reference levels, so a terrain-following source is queried at the reference node.
@testset "interpolation_node samples a terrain-following source in its own vertical coordinate" begin
    plateau = 400.0
    z = collect(range(0, 12000, length = 25))
    horizontal = (size = (6, 6, length(z) - 1), longitude = (-100, -96), latitude = (34, 38), halo = (5, 5, 5),
                  topology = (Bounded, Bounded, Bounded))
    grid = LatitudeLongitudeGrid(; horizontal..., z = TerrainFollowingVerticalDiscretization(z))
    Breeze.materialize_terrain!(grid, (λ, φ) -> plateau)
    flat_grid = LatitudeLongitudeGrid(; horizontal..., z)

    reference = interpolation_node(3, 3, 1, grid, Center(), Center(), Center(), grid)
    physical  = interpolation_node(3, 3, 1, grid, Center(), Center(), Center(), flat_grid)
    @test reference[3] ≈ rnode(3, 3, 1, grid, Center(), Center(), Center())
    @test physical[3]  ≈ znode(3, 3, 1, grid, Center(), Center(), Center())
    @test physical[3] - reference[3] ≈ plateau rtol = 0.05

    source = CenterField(grid)
    set!(source, (λ, φ, z) -> z)
    target = interpolate_from_parent!(CenterField(grid), source)
    @test Array(interior(target)) ≈ Array(interior(source))
end

telescope_vertical_levels = collect(range(0, 12000, length = 17))
ridge(λ, φ) = 400 * exp(-((λ + 98)^2 + (φ - 36)^2) / 0.5)

telescope_grid(extent; arch = CPU()) =
    LatitudeLongitudeGrid(arch; size = (8, 8, length(telescope_vertical_levels) - 1),
                          longitude = (-98 - extent / 2, -98 + extent / 2),
                          latitude = (36 - extent / 2, 36 + extent / 2),
                          z = TerrainFollowingVerticalDiscretization(telescope_vertical_levels), halo = (5, 5, 5),
                          topology = (Bounded, Bounded, Bounded))

function telescope_terrain(grid)
    terrain = Field{Center, Center, Nothing}(grid)
    set!(terrain, ridge)
    return terrain
end

function live_telescope_root(extent; arch = CPU())
    grid = telescope_grid(extent; arch)
    Breeze.materialize_terrain!(grid, ridge)
    root = atmosphere_model(grid)
    set!(root; θ = 300, u = 8, qᵗ = 4e-3)
    update_state!(root)
    return root
end

function telescope_nest(parent, extent; arch = CPU(), kw...)
    grid = telescope_grid(extent; arch)
    return nested_atmosphere_model(parent, grid; terrain = telescope_terrain(grid), terrain_blend_width = 2,
                                   relaxation_rate = 1/300, relaxation_width = 2, balancer = false, kw...)
end

@testset "Live parents start child clocks and preserve user callbacks" begin
    @testset "Model at nonzero time" begin
        root = live_telescope_root(4.0)
        for _ in 1:6
            time_step!(root, 0.5)
        end
        nest = telescope_nest(root, 2.0)
        @test nest.child.model.clock.time == nest.clock.time == 3
        @test nest.child.model.clock.iteration == 0
        @test nest.child.model.clock !== root.clock
        time_step!(nest, 0.5)
        @test root.clock.time == nest.clock.time == time(nest.child) == 3.5
        @test nest.exchanger.windows.ρᵈ.times == [3.0, 3.5]
    end

    @testset "Simulation with its own step and output cadence" begin
        root = live_telescope_root(4.0)
        parent = Simulation(root; Δt = 0.25, verbose = false)
        times = Float64[]
        add_callback!(parent, sim -> push!(times, time(sim)), IterationInterval(2); name = :record_time)
        for _ in 1:4
            time_step!(parent)
        end
        empty!(times)
        nest = telescope_nest(parent, 2.0)
        @test nest.parent === parent
        @test nest.clock.time == 1
        @test !haskey(parent.callbacks, :stop_time_exceeded)
        @test haskey(parent.callbacks, :record_time)
        for _ in 1:2
            time_step!(nest, 0.5)
        end
        @test times == [1.5, 2.0]
        @test time(parent) == time(nest.child) == 2
        @test parent.Δt == 0.25
        @test root.clock.iteration == 8
        @test nest.exchanger.windows.ρᵈ.times == [1.5, 2.0]
    end

    @testset "Explicit child clock" begin
        root = live_telescope_root(4.0)
        custom = Clock(time = 0.0)
        nest = telescope_nest(root, 2.0; clock = custom)
        @test nest.child.model.clock === custom
    end
end

@testset "Parent stop callbacks and accumulated exchange roundoff" begin
    for (Δt, stop) in ((0.1, 10.0), (12.3, 1230.0)), align in (true, false)
        nest = exchange_test_nest(parent_Δt = Δt, child_Δt = Δt)
        @test !haskey(nest.parent.callbacks, :stop_time_exceeded)
        sim = nest.parent
        sim.align_time_step = align
        step_until!(sim, stop)
        @test time(sim) == stop
        @test sim.model.clock.iteration == 100
        @test sim.Δt == Δt
    end
    # A short, physically distinct last step is still taken.
    nest = exchange_test_nest(parent_Δt = 1.0, child_Δt = 0.1)
    step_until!(nest.child, 1.000001)
    @test time(nest.child) == 1.000001
    @test nest.child.model.clock.iteration == 11
end

@testset "nested_atmosphere_model in a live parent inherits its state and steps with it" begin
    parent = live_telescope_root(4.0)
    nest = telescope_nest(parent, 2.0)

    child = nest.child.model
    @test maximum(abs, Array(interior(child.velocities.u)) .- 8) < 0.1

    nest.child.Δt = 0.25
    run!(Simulation(nest; Δt = 0.5, stop_iteration = 3))

    @test parent.clock.iteration == 3
    @test child.clock.iteration == 6
    @test nest.exchanger.windows.ρᵈ.times == [1.0, 1.5]
    @test parent.clock.time ≈ child.clock.time
    for field in prognostic_fields(child)
        @test all(isfinite, Array(interior(field)))
    end
end

@testset "Live atmospheric parent supplies the same boundary data after pickup" begin
    function live_nest()
        nest = telescope_nest(live_telescope_root(4.0), 2.0)
        nest.child.Δt = 0.25
        return Simulation(nest; Δt=0.5, stop_iteration=3, verbose=false)
    end

    reference = live_nest()
    time_step!(reference)
    time_step!(reference)
    resumed = live_nest()
    mktempdir() do dir
        filepath = joinpath(dir, "nest.jld2")
        Oceananigans.OutputWriters.checkpoint(reference; filepath)
        set!(resumed; checkpoint=filepath)
    end

    # Surface exchange reads the child's diagnostic fields before its first step.
    for name in (:θ, :u, :v)
        expected = fields(reference.model)[name]
        actual = fields(resumed.model)[name]
        @test interior(actual) ≈ interior(expected) atol=1e-12
    end

    # The restored parent is the lower time level for the child's first exchange.
    start = Time(reference.model.clock.time)
    time_step!(reference)
    run!(resumed)
    for name in (:θ, :u, :v)
        expected = reference.model.exchanger.windows[name][start]
        actual = resumed.model.exchanger.windows[name][start]
        @test interior(actual) ≈ interior(expected) atol=1e-12
    end
end

function telescope_land(extent)
    grid = LatitudeLongitudeGrid(size = (8, 8), longitude = (-98 - extent / 2, -98 + extent / 2),
                                 latitude = (36 - extent / 2, 36 + extent / 2), halo = (5, 5),
                                 topology = (Bounded, Bounded, Flat))
    land = SlabLand(grid)
    set!(land.temperature, 295)
    set!(land.water_storage, 50)
    update_state!(land)
    return land
end

land_coupled(nest, extent) = AtmosphereLandModel(Simulation(nest; Δt = 0.5, verbose = false), telescope_land(extent))

# A nest in a live parent, coupled to land and to a radiative transfer model that solves every `interval` steps.
function radiating_nest(interval)
    nest = telescope_nest(live_telescope_root(4.0), 2.0)
    child = component_model(nest.child)
    radiation = RadiativeTransferModel(child.grid, GrayOptics(), child.thermodynamic_constants;
                                       solar_position = ApparentSolarPosition(epoch = DateTime(2024, 3, 20, 18)),
                                       surface_albedo = 0.2, surface_emissivity = 0.95,
                                       schedule = IterationInterval(interval))
    model = AtmosphereLandModel(Simulation(nest; Δt = 2, verbose = false), telescope_land(2.0); radiation)
    return Simulation(model; Δt = 2, verbose = false)
end

# Before 0.15.6 Breeze refills some density halos without a clock, which reads an older parent snapshot,
# and its radiative transfer model reads the pressure halo. Neither resumes exactly.
const breeze_resumes_exactly = pkgversion(Breeze) >= v"0.15.6"

@testset "A radiating nest resumes with the saved fluxes (solve every $interval, $steps_before_pickup steps before pickup)" for
        (interval, steps_before_pickup) in ((2, 0), (100, 0), (100, 6))
    # Iteration 4 is on the schedule of `interval = 2`, so the first resumed step solves for the fluxes.
    reference = radiating_nest(interval)
    for _ in 1:4
        time_step!(reference)
    end
    # Pickup must also discard the tendencies of a simulation that has already run past the checkpoint.
    resumed = radiating_nest(interval)
    for _ in 1:steps_before_pickup
        time_step!(resumed)
    end
    mktempdir() do dir
        filepath = joinpath(dir, "radiating_nest.jld2")
        Oceananigans.OutputWriters.checkpoint(reference; filepath)
        set!(resumed; checkpoint = filepath)
    end

    child(simulation) = component_model(component_model(simulation.model.atmosphere).child)
    saved_flux = Array(interior(reference.model.radiation.upwelling_longwave_flux))

    # Initializing the resumed atmosphere updates its state, but not the restored fluxes.
    update_state!(child(resumed))
    @test Array(interior(resumed.model.radiation.upwelling_longwave_flux)) == saved_flux

    time_step!(reference)
    time_step!(resumed)
    @test Array(interior(reference.model.radiation.upwelling_longwave_flux)) != saved_flux
    if breeze_resumes_exactly
        @test interior(resumed.model.radiation.upwelling_longwave_flux) ≈
              interior(reference.model.radiation.upwelling_longwave_flux) atol=1e-7
    end
    for (name, field) in pairs(prognostic_fields(child(reference)))
        difference = maximum(abs, interior(prognostic_fields(child(resumed))[name]) .- interior(field))
        @test difference < (breeze_resumes_exactly ? 1e-9 : 1e-3)
    end
    @test interior(resumed.model.land.temperature) ≈ interior(reference.model.land.temperature) atol=1e-10
end

@testset "A checkpoint without radiation solves for the fluxes after pickup" begin
    reference = radiating_nest(100)
    for _ in 1:3
        time_step!(reference)
    end
    state = Base.structdiff(Oceananigans.prognostic_state(reference.model), NamedTuple{(:radiation,)})
    resumed = radiating_nest(100)
    @test radiation_cache_is_valid(resumed.model.radiation) # construction solves for the initial state
    Oceananigans.restore_prognostic_state!(resumed.model, state)
    @test !radiation_cache_is_valid(resumed.model.radiation)
    time_step!(resumed)
    @test radiation_cache_is_valid(resumed.model.radiation)
end

# A prescribed parent drives three Breeze nests, each coupled to its own land and each the live parent
# of the next; every level steps once per exchange.
@testset "Three-level telescope of land-coupled nests steps every level and every land" begin
    root_grid = LatitudeLongitudeGrid(size = (12, 12, 16), longitude = (-101, -95), latitude = (33, 39),
                                      z = (0, 16000), halo = (5, 5, 5), topology = (Bounded, Bounded, Bounded))
    root = PrescribedAtmosphere(root_grid, [0.0, 3600.0])
    set!(root.temperature,       (λ, φ, z, t) -> 300 - 6.5e-3 * z)
    set!(root.specific_humidity, (λ, φ, z, t) -> 4e-3)
    set!(root.velocities.u,      (λ, φ, z, t) -> 8)
    set!(root.velocities.v,      (λ, φ, z, t) -> 0)
    set!(root.pressure,          (λ, φ, z, t) -> 1e5 * exp(-z / 8000))

    outer_grid = telescope_grid(4.0)
    outer = nested_atmosphere_model(root, outer_grid; terrain = telescope_terrain(outer_grid),
                                    terrain_blend_width = 2, base_pressure = 1e5, parent_condensates = nothing,
                                    relaxation_rate = 1/300, relaxation_width = 2)

    outer_alm  = land_coupled(outer, 4.0)
    middle_alm = land_coupled(telescope_nest(outer_alm, 2.0), 2.0)
    inner_alm  = land_coupled(telescope_nest(middle_alm, 1.0), 1.0)

    middle = component_model(middle_alm.atmosphere)
    inner  = component_model(inner_alm.atmosphere)
    @test middle.parent.model === outer_alm
    @test inner.parent.model === middle_alm

    Δt = 0.5
    run!(Simulation(inner_alm; Δt, stop_iteration = 4))

    for alm in (inner_alm, middle_alm, outer_alm)
        child = component_model(alm.atmosphere).child.model
        @test alm.clock.iteration == 4
        @test child.clock.iteration == 4
        @test alm.land.clock.iteration == 4
        @test alm.clock.time ≈ 4Δt
        @test child.clock.time ≈ 4Δt
        @test alm.land.clock.time ≈ 4Δt
        for field in prognostic_fields(child)
            @test all(isfinite, Array(interior(field)))
        end
        @test all(isfinite, Array(interior(alm.land.temperature)))
    end
    @test root.clock.time ≈ 4Δt
end
