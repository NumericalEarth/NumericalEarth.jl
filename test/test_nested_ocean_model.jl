include("runtests_setup.jl")

using NumericalEarth.Bathymetry: bottom_height_from_mask
using NumericalEarth.DataWrangling: bracketing_dates, sea_level_includes_inverse_barometer
using NumericalEarth.Oceans: open_boundary_sides, parent_ocean_sources, relaxation_masks, sample_parent!,
                             BoundaryTimeSeries, BarotropicBoundaryTransport, ConsistentBoundaryVelocity,
                             OceanBoundaryExchanger, ocean_boundary_relaxation
using NumericalEarth.Oceans: fill_prescribed_halo_regions!, forcing_barotropic_potential
using Oceananigans.Grids: TwoSided, halo_size, topology
using NumericalEarth.EarthSystemModels: BoundaryPrescribedComponent, ocean_surface_temperature, ocean_surface_salinity,
                                        ocean_temperature, prognostic_model
using NumericalEarth.EarthSystemModels.InterfaceComputations: ComponentExchanger
using Oceananigans.BoundaryConditions: fill_halo_regions!, getbc, GravityWaveRadiation, NormalFlow, NormalRadiation,
                                       ObliqueRadiation, SurfaceWaveRadiation, TracerReservoir, Value
using Oceananigans.Grids: MutableVerticalDiscretization, inactive_cell
using Oceananigans.ImmersedBoundaries: bottom_height_field, has_active_cells_map
using Oceananigans.Operators: Azᶜᶜᶜ, Δzᶠᶜᶜ, rotation_angle
using Oceananigans.OrthogonalSphericalShellGrids: RotatedLatitudeLongitudeGrid
using Oceananigans: prognostic_state, restore_prognostic_state!
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.Units: days

# The synthetic ocean: 10°, land over λ ∈ [-60, 20] and φ ∈ [-30, 40], and uniform u = 0.1, v = -0.05 and η = 0.2
synthetic_dates = (DateTime(2000, 1, 1), DateTime(2000, 3, 1))

function synthetic_regional_grid(arch; longitude, latitude, size = (16, 12, 6))
    grid = LatitudeLongitudeGrid(arch; size, longitude, latitude, z = (-4000, 0), halo = (7, 7, 7))
    return ImmersedBoundaryGrid(grid, GridFittedBottom(synthetic_bottom_height(grid)))
end

# The western edge of this box, λ = 10°, runs over land from 30°S to 40°N.
coastal_grid(arch; size = (16, 12, 6)) = synthetic_regional_grid(arch; longitude = (10, 50), latitude = (-25, 35), size)

wet_maximum(field) = maximum(abs, filter(!iszero, Array(interior(field))))

@testset "Open boundary sides follow the coastline" begin
    for arch in test_architectures
        open_ocean = synthetic_regional_grid(arch; longitude = (100, 140), latitude = (-40, 0))
        @test open_boundary_sides(open_ocean) == (:west, :east, :south, :north)
        @test open_boundary_sides(coastal_grid(arch)) == (:east, :south, :north)

        periodic = LatitudeLongitudeGrid(arch; size = (16, 12, 6), longitude = (0, 360), latitude = (-40, 0),
                                         z = (-4000, 0), topology = (Periodic, Bounded, Bounded))
        @test open_boundary_sides(periodic) == (:south, :north)
    end
end

@testset "Volumetric PrescribedOcean from a dataset on $(arch)" for arch in test_architectures
    region = BoundingBox(longitude = (0, 60), latitude = (-35, 45))
    ocean = PrescribedOcean(region, synthetic_dates, SyntheticOcean(); architecture = arch)
    @test ocean isa PrescribedOcean
    @test size(ocean.temperature, 3) == 4
    @test location(ocean.free_surface) == (Center, Center, Nothing)
    @test length(ocean.times) == 3

    time_step!(ocean, 86400)
    @test ocean.clock.time == 86400
end

function check_nested_ocean(nested, grid)
    model = nested.child.model
    u, v, w = model.velocities
    T, S = model.tracers
    Nx, Ny, Nz = size(grid)
    j = Ny ÷ 2

    # Five conditions on each open side, none on the closed (land) west side
    @test u.boundary_conditions.east.classification isa NormalFlow
    @test u.boundary_conditions.east.condition isa Union{BoundaryTimeSeries, ConsistentBoundaryVelocity}
    @test u.boundary_conditions.south.condition isa BoundaryTimeSeries    # tangential
    @test v.boundary_conditions.north.classification isa NormalFlow
    @test v.boundary_conditions.east.condition isa BoundaryTimeSeries     # tangential
    @test T.boundary_conditions.south.condition isa BoundaryTimeSeries
    @test !(T.boundary_conditions.west.condition isa BoundaryTimeSeries)
    @test !(u.boundary_conditions.west.condition isa BoundaryTimeSeries)

    clock = model.clock
    @allowscalar begin
        @test getbc(u.boundary_conditions.east.condition, j, Nz, grid, clock) ≈ 0.1 rtol = 1e-6
        @test getbc(v.boundary_conditions.north.condition, Nx ÷ 2, Nz, grid, clock) ≈ -0.05 rtol = 1e-6

        # Flather: the parent transport through the child's wet column, and the parent's η
        cpu_grid = on_architecture(CPU(), grid)
        U_bcs = model.free_surface.barotropic_velocities.U.boundary_conditions
        exterior = on_architecture(CPU(), U_bcs.east.condition)
        @test first(exterior) isa BarotropicBoundaryTransport
        Uᵉˣᵗ, ηᵉˣᵗ = getbc(exterior, j, 1, cpu_grid, clock)
        wet_depth = sum(Δzᶠᶜᶜ(Nx + 1, j, k, cpu_grid) for k in 1:Nz if !inactive_cell(Nx, j, k, cpu_grid))
        @test Uᵉˣᵗ ≈ 0.1 * wet_depth rtol = 1e-6
        @test ηᵉˣᵗ ≈ 0.2 rtol = 1e-6

        @test S[Nx, j, Nz] > 33   # a wet cell; immersed cells hold zeros
    end

    return nothing
end

@testset "nested_ocean_model in a synthetic dataset on $(arch)" for arch in test_architectures
    grid = coastal_grid(arch)
    nested = nested_ocean_model(grid, SyntheticOcean(); dates = synthetic_dates, parent_padding = 10, relaxation_width = 3)

    @test nested isa NestedModel
    @test nested.parent isa BoundaryPrescribedComponent
    @test keys(nested.exchanger.bands) == (:east, :south, :north)
    check_nested_ocean(nested, grid)

    # The interior starts from the parent's full-domain snapshot
    @test wet_maximum(nested.child.model.velocities.u) ≈ 0.1 rtol = 1e-6
    @test wet_maximum(nested.child.model.free_surface.displacement) ≈ 0.2 rtol = 1e-6

    # The parent steps first, and the bands then bracket the child's step
    time_step!(nested, 60)
    @test nested.parent.clock.time == nested.child.model.clock.time == 60
    @test (nested.exchanger.times.previous, nested.exchanger.times.current) == (0, 60)
    time_step!(nested, 60)
    @test !any(isnan, interior(nested.child.model.velocities.u))
    @test !any(isnan, interior(nested.child.model.tracers.T))
end

@testset "nested_ocean_simulation wraps the nested ocean in a Simulation on $(arch)" for arch in test_architectures
    grid = coastal_grid(arch)
    ocean = nested_ocean_simulation(grid, SyntheticOcean(); dates = synthetic_dates, parent_padding = 10,
                                    relaxation_width = 3, Δt = 60)

    @test ocean isa NestedSimulation
    @test ocean.Δt == 60
    @test keys(ocean.model.exchanger.bands) == (:east, :south, :north)

    ocean.stop_iteration = 2
    run!(ocean)
    @test iteration(ocean) == 2
    @test ocean.model.parent.clock.time == ocean.model.child.model.clock.time == 120
    @test !any(isnan, interior(ocean.model.child.model.tracers.T))
end

band_levels(band) = (Array(parent(band.previous)), Array(parent(band.current)))
band_levels(::Nothing) = ()

# The times and both levels of every band, which a step after a restore must reproduce
exchanger_state(exchanger) = (exchanger.times.previous, exchanger.times.current,
                              [level for side in exchanger.bands for band in side for level in band_levels(band)]...,
                              [level for band in exchanger.depth_means for level in band_levels(band)]...)

@testset "A restored nested ocean brings its parent to the checkpoint time on $(arch)" for arch in test_architectures
    nested(grid) = nested_ocean_model(grid, SyntheticOcean(); dates = synthetic_dates, parent_padding = 10,
                                      relaxation_width = 3)
    grid = coastal_grid(arch)
    continuous = nested(grid)
    restarted = nested(grid)

    for n in 1:3
        time_step!(continuous, 60)
    end

    restore_prognostic_state!(restarted, prognostic_state(continuous))
    @test restarted.parent.clock.time == restarted.child.model.clock.time == 180
    @test (restarted.exchanger.times.previous, restarted.exchanger.times.current) == (180, 180)

    time_step!(continuous, 60)
    time_step!(restarted, 60)
    @test exchanger_state(restarted.exchanger) == exchanger_state(continuous.exchanger)
end

@testset "nested_ocean_model in a full-domain PrescribedOcean on $(arch)" for arch in test_architectures
    child_grid = coastal_grid(arch)
    parent_region = BoundingBox(longitude = (0, 60), latitude = (-35, 45))

    # A full-domain prescribed parent also initializes the child
    prescribed = PrescribedOcean(parent_region, synthetic_dates, SyntheticOcean(); architecture = arch)
    nested = nested_ocean_model(prescribed, child_grid; relaxation_width = 3)
    @test nested.parent === prescribed
    check_nested_ocean(nested, child_grid)

    # The open sides are `Open` on the child's grid; the grid passed in keeps its walls
    @test topology(nested.child.model.grid)[1:2] == (TwoSided{Closed, Open}, TwoSided{Open, Open})
    @test topology(child_grid)[1:2] == (Bounded, Bounded)
    @test wet_maximum(nested.child.model.velocities.u) ≈ 0.1 rtol = 1e-6

    time_step!(nested, 60)
    time_step!(nested, 60)
    @test prescribed.clock.time == nested.child.model.clock.time == 120
    @test nested.exchanger.times.current == 120
    @test !any(isnan, interior(nested.child.model.velocities.u))
end

@testset "A nested ocean couples like an ocean on $(arch)" for arch in test_architectures
    grid = coastal_grid(arch)
    nested = nested_ocean_model(grid, SyntheticOcean(); dates = synthetic_dates, parent_padding = 10, relaxation_width = 3)
    ocean = Simulation(nested; Δt = 60)

    atmosphere = synthetic_prescribed_atmosphere(arch)
    radiation = synthetic_prescribed_radiation(arch)
    coupled_model = OceanOnlyModel(ocean; atmosphere, radiation)

    for _ in 1:2
        time_step!(coupled_model, 60)
    end

    @test nested.child.model.clock.time == nested.parent.clock.time == 120
    @test !any(isnan, interior(nested.child.model.tracers.T))
end

#####
##### A resting or uniformly flowing prescribed parent around an open-ocean child
#####

const lateral_sides = (:west, :east, :south, :north)

function nesting_test_parent(arch; u = 0.1, T = 15, S = 35, η = 0)
    grid = LatitudeLongitudeGrid(arch; size = (12, 12, 6),
                                 longitude = (-2, 2), latitude = (28, 32), z = (-1000, 0),
                                 topology = (Bounded, Bounded, Bounded))

    parent_ocean = PrescribedOcean(grid, [0.0, 10days])
    set!(parent_ocean; T, S, u, v = 0, η)

    return parent_ocean
end

# The halo must cover the default WENO(order=7) tracer advection stencil.
nesting_test_child_grid(arch) = LatitudeLongitudeGrid(arch; size = (20, 20, 6), halo = (7, 7, 7),
                                                      longitude = (-1, 1), latitude = (29, 31), z = (-1000, 0),
                                                      topology = (Bounded, Bounded, Bounded))

@testset "PrescribedOcean: grid vertical size selects surface vs volumetric fields" begin
    surface_grid = LatitudeLongitudeGrid(size = (8, 8, 1), longitude = (-1, 1), latitude = (-1, 1),
                                         z = (-1, 0), topology = (Bounded, Bounded, Bounded))
    surface_ocean = PrescribedOcean(surface_grid)

    @test location(surface_ocean.temperature)  == (Center, Center, Nothing)
    @test location(surface_ocean.salinity)     == (Center, Center, Nothing)
    @test location(surface_ocean.velocities.u) == (Center, Center, Nothing)
    @test isnothing(surface_ocean.free_surface)

    volumetric_grid = LatitudeLongitudeGrid(size = (8, 8, 4), longitude = (-1, 1), latitude = (-1, 1),
                                            z = (-100, 0), topology = (Bounded, Bounded, Bounded))
    volumetric_ocean = PrescribedOcean(volumetric_grid)

    @test location(volumetric_ocean.temperature)  == (Center, Center, Center)
    @test location(volumetric_ocean.velocities.v) == (Center, Center, Center)
    @test location(volumetric_ocean.free_surface) == (Center, Center, Nothing)
    @test all(interior(volumetric_ocean.salinity) .== 35)
    @test keys(parent_ocean_sources(volumetric_ocean)) == (:u, :v, :η, :T, :S)

    @test size(ocean_temperature(volumetric_ocean)) == (8, 8, 4, 1)
    @test size(ocean_surface_temperature(surface_ocean)) == (8, 8, 1)
end

@testset "PrescribedOcean: surface fields hold the top level at the ocean clock on $(arch)" for arch in test_architectures
    grid = LatitudeLongitudeGrid(arch; size = (8, 8, 4), longitude = (-1, 1), latitude = (-1, 1),
                                 z = (-100, 0), topology = (Bounded, Bounded, Bounded))
    times = [0, 2days]
    T = FieldTimeSeries{Center, Center, Center}(grid, times)
    S = FieldTimeSeries{Center, Center, Center}(grid, times)
    for n in 1:2, k in 1:4
        view(interior(T), :, :, k, n) .= 10k + n
        view(interior(S), :, :, k, n) .= 30 + k
    end
    ocean = PrescribedOcean(grid, times; temperature = T, salinity = S)
    exchanger = ComponentExchanger(ocean, grid)

    @test all(Array(interior(ocean_surface_temperature(ocean))) .== 41)
    @test all(Array(interior(ocean_surface_salinity(ocean))) .== 34)

    time_step!(ocean, 1days)
    NumericalEarth.EarthSystemModels.interpolate_state!(exchanger, grid, ocean, nothing)

    @test all(Array(interior(ocean_surface_temperature(ocean))) .≈ 41.5)
    @test all(Array(interior(exchanger.state.T, :, :, 4)) .≈ 41.5)
    @test all(Array(interior(exchanger.state.S, :, :, 4)) .== 34)
end

@testset "nested_ocean_model: boundary conditions land where the nest needs them on $(arch)" for arch in test_architectures
    model = nested_ocean_model(nesting_test_parent(arch), nesting_test_child_grid(arch))
    child = model.child.model

    free_surface = child.free_surface
    U_bcs = free_surface.barotropic_velocities.U.boundary_conditions
    V_bcs = free_surface.barotropic_velocities.V.boundary_conditions

    # Flather on the barotropic transport, on the sides each component is normal to
    for side in (:west, :east)
        @test getproperty(U_bcs, side).classification isa NormalFlow
        @test getproperty(U_bcs, side).classification.scheme isa GravityWaveRadiation
    end

    for side in (:south, :north)
        @test getproperty(V_bcs, side).classification isa NormalFlow
        @test getproperty(V_bcs, side).classification.scheme isa GravityWaveRadiation
    end

    # Chapman on the free surface at the Flather sides
    η_bcs = free_surface.displacement.boundary_conditions
    for side in lateral_sides
        @test getproperty(η_bcs, side).classification isa Value
        @test getproperty(η_bcs, side).classification.scheme isa SurfaceWaveRadiation
    end

    # Tracers are reservoirs (Value); momentum radiates obliquely, NormalFlow on its own side and Value on the others
    for side in lateral_sides
        for name in (:T, :S)
            bc = getproperty(child.tracers[name].boundary_conditions, side)
            @test bc.classification isa Value
            @test bc.classification.scheme isa TracerReservoir
        end

        u_bc = getproperty(child.velocities.u.boundary_conditions, side)
        v_bc = getproperty(child.velocities.v.boundary_conditions, side)
        @test u_bc.classification isa (side in (:west, :east) ? NormalFlow : Value)
        @test v_bc.classification isa (side in (:south, :north) ? NormalFlow : Value)
        @test u_bc.classification.scheme isa ObliqueRadiation
        @test v_bc.classification.scheme isa ObliqueRadiation
    end

    # The coupled interface reaches the child through the wrapper
    @test prognostic_model(model) === child
end

@testset "nested_ocean_model: schemes can be set per side on $(arch)" for arch in test_architectures
    narrow = TracerReservoir(inflow_length_scale = 5e3, outflow_length_scale = 0)
    wide   = TracerReservoir(inflow_length_scale = 5e4, outflow_length_scale = 0)
    tracer_scheme = (west = narrow, east = wide, south = narrow, north = wide)
    child = nested_ocean_model(nesting_test_parent(arch), nesting_test_child_grid(arch); tracer_scheme).child.model

    for side in lateral_sides, name in (:T, :S)
        scheme = getproperty(child.tracers[name].boundary_conditions, side).classification.scheme
        @test scheme.inflow_length_scale == tracer_scheme[side].inflow_length_scale
    end
end

@testset "nested_ocean_model: tracers radiate with NormalRadiation on $(arch)" for arch in test_architectures
    T₀, S₀ = 15.0, 35.0
    tracer_scheme = NormalRadiation(inflow_timescale = 1days, outflow_timescale = 360days)
    model = nested_ocean_model(nesting_test_parent(arch; u = 0, T = T₀, S = S₀), nesting_test_child_grid(arch); tracer_scheme)

    for side in lateral_sides, name in (:T, :S)
        @test getproperty(model.child.model.tracers[name].boundary_conditions, side).classification.scheme isa NormalRadiation
    end

    set!(model, T = T₀, S = S₀, u = 0, v = 0)
    update_state!(model)

    for n in 1:20
        time_step!(model, 60.0)
    end

    @test maximum(abs, Array(interior(model.child.model.tracers.T)) .- T₀) < 1e-10
    @test maximum(abs, Array(interior(model.child.model.tracers.S)) .- S₀) < 1e-10
end

@testset "nested_ocean_model: a quiescent parent leaves the child unchanged on $(arch)" for arch in test_architectures
    T₀, S₀ = 15.0, 35.0
    model = nested_ocean_model(nesting_test_parent(arch; u = 0, T = T₀, S = S₀), nesting_test_child_grid(arch))
    set!(model, T = T₀, S = S₀, u = 0, v = 0)
    update_state!(model)

    for n in 1:20
        time_step!(model, 60.0)
    end

    T = Array(interior(model.child.model.tracers.T))
    S = Array(interior(model.child.model.tracers.S))

    # Radiating boundaries on all four sides must not manufacture a gradient out of a uniform state
    @test maximum(abs, T .- T₀) < 1e-10
    @test maximum(abs, S .- S₀) < 1e-10
    @test model.parent.clock.time == model.clock.time == 20 * 60.0
end

# A child on a rotated grid, nested in a parent that covers it with uniform eastward and northward velocities
function rotated_nested_ocean(arch; north_pole, longitude, latitude, uₑ, vₑ)
    grid = RotatedLatitudeLongitudeGrid(arch; size = (16, 16, 6), halo = (7, 7, 7), north_pole, longitude, latitude,
                                        z = (-1000, 0))

    box = BoundingBox(grid; padding = 1)
    parent_grid = LatitudeLongitudeGrid(arch; size = (24, 24, 6), longitude = box.longitude, latitude = box.latitude,
                                        z = (-1000, 0), topology = (Bounded, Bounded, Bounded))

    parent_ocean = PrescribedOcean(parent_grid, [0.0, 10days])
    set!(parent_ocean; T = 15, S = 35, u = uₑ, v = vₑ, η = 0)

    return nested_ocean_model(parent_ocean, grid)
end

# Eastward `uₑ` and northward `vₑ` along the axes of `grid` at its `u` and `v` points, from the corners straddling each
function velocities_along_grid_axes(grid, uₑ, vₑ)
    Nx, Ny, _ = size(grid)
    λ = Array(grid.λᶠᶠᵃ[1:Nx+1, 1:Ny+1])
    φ = Array(grid.φᶠᶠᵃ[1:Nx+1, 1:Ny+1])

    function east_north(i₁, j₁, i₂, j₂)
        δe = cosd((φ[i₁, j₁] + φ[i₂, j₂]) / 2) * (λ[i₂, j₂] - λ[i₁, j₁])
        δn = φ[i₂, j₂] - φ[i₁, j₁]
        return δe / hypot(δe, δn), δn / hypot(δe, δn)
    end

    y_lines = [east_north(i, j, i, j + 1) for i in 1:Nx+1, j in 1:Ny]
    x_lines = [east_north(i, j, i + 1, j) for i in 1:Nx, j in 1:Ny+1]

    u = [uₑ * n - vₑ * e for (e, n) in y_lines]
    v = [vₑ * e - uₑ * n for (e, n) in x_lines]

    return u, v
end

@testset "A nested ocean on a rotated grid takes the parent's velocities along its own axes on $(arch)" for arch in test_architectures
    uₑ, vₑ = 0.1, -0.05

    nested = rotated_nested_ocean(arch; north_pole = (-150, 40), longitude = (118, 122), latitude = (-2, 2), uₑ, vₑ)
    grid = nested.child.model.grid
    Nx, Ny, Nz = size(grid)
    @test topology(grid, 1) == topology(grid, 2) == TwoSided{Open, Open}
    @test keys(nested.exchanger.bands) == lateral_sides

    u★, v★ = velocities_along_grid_axes(grid, uₑ, vₑ)
    @test !(u★[1, 1] ≈ uₑ) && !(v★[1, 1] ≈ vₑ)

    u = Array(interior(nested.child.model.velocities.u))
    v = Array(interior(nested.child.model.velocities.v))
    @test all(isapprox(u[:, :, k], u★; atol = 1e-4) for k in 1:Nz)
    @test all(isapprox(v[:, :, k], v★; atol = 1e-4) for k in 1:Nz)

    bands = nested.exchanger.bands
    @test Array(interior(bands.west.u.current))[1, :, 1]    ≈ u★[1, :]    atol = 1e-4
    @test Array(interior(bands.east.u.current))[end, :, 1]  ≈ u★[Nx+1, :] atol = 1e-4
    @test Array(interior(bands.south.v.current))[:, 1, 1]   ≈ v★[:, 1]    atol = 1e-4
    @test Array(interior(bands.north.v.current))[:, end, 1] ≈ v★[:, Ny+1] atol = 1e-4
    @test Array(interior(bands.west.v.current))[1, :, 1]    ≈ v★[1, :]    atol = 1e-4

    for n in 1:3
        time_step!(nested, 60)
    end

    @test !any(isnan, Array(interior(nested.child.model.velocities.u)))
    @test maximum(abs, Array(interior(nested.child.model.tracers.T)) .- 15) < 1e-10

    # A few degrees from the pole the axes turn by degrees per cell, so a face needs its own angle, not a centre's
    nested = rotated_nested_ocean(arch; north_pole = (180, 0), longitude = (172, 176), latitude = (-2, 2), uₑ, vₑ)
    grid = on_architecture(CPU(), nested.child.model.grid)
    u★, v★ = velocities_along_grid_axes(grid, uₑ, vₑ)
    u = Array(interior(nested.child.model.velocities.u))[:, :, Nz]
    v = Array(interior(nested.child.model.velocities.v))[:, :, Nz]

    θ = [rotation_angle(i, j, grid, Center(), Center()) for i in 1:Nx+1, j in 1:Ny+1]
    uᶜ = [uₑ * cos(θ[i, j]) - vₑ * sin(θ[i, j]) for i in 1:Nx+1, j in 1:Ny]
    vᶜ = [uₑ * sin(θ[i, j]) + vₑ * cos(θ[i, j]) for i in 1:Nx, j in 1:Ny+1]
    @test maximum(abs, u .- u★) < maximum(abs, uᶜ .- u★) / 10
    @test maximum(abs, v .- v★) < maximum(abs, vᶜ .- v★) / 10

    # The x axis of this grid points south at its center, and its y axis east
    nested = rotated_nested_ocean(arch; north_pole = (90, 0), longitude = (-122, -118), latitude = (-2, 2), uₑ, vₑ)
    u = Array(interior(nested.child.model.velocities.u))
    v = Array(interior(nested.child.model.velocities.v))
    @test u[Nx÷2 + 1, Ny÷2, Nz] ≈ -vₑ atol = 1e-3
    @test v[Nx÷2, Ny÷2 + 1, Nz] ≈ uₑ atol = 1e-3
    time_step!(nested, 60)
    @test !any(isnan, Array(interior(nested.child.model.velocities.v)))
end

@testset "Split-explicit substeps past the child step hold the parent, not extrapolate it, on $(arch)" for arch in test_architectures
    # A parent free surface rising from 0 to 1 m over its 10 days
    parent_ocean = nesting_test_parent(arch)
    interior(parent_ocean.free_surface)[:, :, 1, 2] .= 1
    fill_prescribed_halo_regions!(parent_ocean)

    grid = nesting_test_child_grid(arch)
    model = nested_ocean_model(parent_ocean, grid)
    Δt = 600.0
    time_step!(model, Δt)

    U_condition = on_architecture(CPU(), model.child.model.free_surface.barotropic_velocities.U.boundary_conditions.west.condition)
    η_parent(t) = t / 10days
    η_boundary(t) = getbc(U_condition, 10, 1, on_architecture(CPU(), grid), (; time = t))[2]

    @test η_boundary(Δt / 2) ≈ η_parent(Δt / 2)
    @test η_boundary(Δt) ≈ η_parent(Δt)
    @test η_boundary(3Δt / 2) ≈ η_parent(Δt)
end

@testset "Flather adds the child's inverse-barometer sea level to the parent's on $(arch)" for arch in test_architectures
    η₀ = 0.2
    model = nested_ocean_model(nesting_test_parent(arch; η = η₀), nesting_test_child_grid(arch))
    child = model.child.model
    grid = child.grid
    Nx, Ny, Nz = size(grid)

    # A pressure potential pᵃ / ρ₀ rising northward by 10 m² s⁻² per degree, as the atmosphere would fill it
    pᵃ = Field{Center, Center, Nothing}(grid)
    set!(pᵃ, (λ, φ) -> 10 * (φ - 29) + λ)
    parent(forcing_barotropic_potential(child)) .= parent(pᵃ)
    η_before = Array(interior(child.free_surface.displacement, :, :, 1))
    update_state!(model)

    cpu_grid = on_architecture(CPU(), grid)
    g = child.free_surface.gravitational_acceleration
    p = Array(interior(pᵃ, :, :, 1))
    Az = [Azᶜᶜᶜ(i, j, Nz, cpu_grid) for i in 1:Nx, j in 1:Ny]
    p̄ = sum(p .* Az) / sum(Az)
    inverse_barometer = model.child.callbacks[:inverse_barometer].parameters
    ηᴵᴮ = Array(interior(inverse_barometer.sea_level, :, :, 1))
    wet = Array(interior(inverse_barometer.wet_surface_area, :, :, 1)) .> 0

    @test ηᴵᴮ ≈ (p̄ .- p) ./ g
    @test abs(sum(ηᴵᴮ .* Az)) < 1e-12 * sum(abs, ηᴵᴮ .* Az)

    bcs = child.free_surface.barotropic_velocities
    η_boundary(bc, s) = getbc(on_architecture(CPU(), bc.condition), s, 1, cpu_grid, (; time = 0.0))[2]

    @test [η_boundary(bcs.U.boundary_conditions.west, j) for j in 1:Ny] ≈ η₀ .+ ηᴵᴮ[1, :]
    @test [η_boundary(bcs.U.boundary_conditions.east, j) for j in 1:Ny] ≈ η₀ .+ ηᴵᴮ[Nx, :]
    @test [η_boundary(bcs.V.boundary_conditions.south, i) for i in 1:Nx] ≈ η₀ .+ ηᴵᴮ[:, 1]
    @test [η_boundary(bcs.V.boundary_conditions.north, i) for i in 1:Nx] ≈ η₀ .+ ηᴵᴮ[:, Ny]

    η_initial = Array(interior(child.free_surface.displacement, :, :, 1))
    @test any(wet)
    @test η_initial ≈ η_before .+ ηᴵᴮ .* wet

    # The radiating boundary η follows the adjusted interior
    η_data = on_architecture(CPU(), child.free_surface.displacement).data
    @test η_data[0, 1:Ny, Nz+1] == η_data[1, 1:Ny, Nz+1]
    @test η_data[Nx+1, 1:Ny, Nz+1] == η_data[Nx, 1:Ny, Nz+1]

    update_state!(model)
    @test Array(interior(child.free_surface.displacement, :, :, 1)) == η_initial

    time_step!(model, 600)
    η_stepped = Array(interior(child.free_surface.displacement, :, :, 1))
    @test all(isfinite, η_stepped)

    parent(forcing_barotropic_potential(child)) .*= 2
    update_state!(model)
    @test Array(interior(child.free_surface.displacement, :, :, 1)) == η_stepped
end

@testset "The inverse-barometer sea level follows the parent dataset and the child's pressure on $(arch)" for arch in test_architectures
    @test !sea_level_includes_inverse_barometer(GLORYSDaily())

    η₀ = 0.2

    for parent_includes_inverse_barometer in (false, true), pressure in (false, true)
        model = nested_ocean_model(nesting_test_parent(arch; η = η₀), nesting_test_child_grid(arch);
                                   parent_includes_inverse_barometer)
        child = model.child.model
        grid = child.grid
        _, Ny, Nz = size(grid)

        pᵃ = Field{Center, Center, Nothing}(grid)
        pressure && set!(pᵃ, (λ, φ) -> 10 * (φ - 29))
        parent(forcing_barotropic_potential(child)) .= parent(pᵃ)
        update_state!(model)

        cpu_grid = on_architecture(CPU(), grid)
        g = child.free_surface.gravitational_acceleration
        p = Array(interior(pᵃ, 1, :, 1))
        Az = [Azᶜᶜᶜ(1, j, Nz, cpu_grid) for j in 1:Ny]
        ηᴵᴮ = (sum(p .* Az) / sum(Az) .- p) ./ g
        expected = parent_includes_inverse_barometer ? fill(η₀, Ny) : η₀ .+ ηᴵᴮ

        west = on_architecture(CPU(), child.free_surface.barotropic_velocities.U.boundary_conditions.west.condition)
        η_west = [getbc(west, j, 1, cpu_grid, (; time = 0.0))[2] for j in 1:Ny]

        @test haskey(model.child.callbacks, :inverse_barometer) == !parent_includes_inverse_barometer
        @test η_west ≈ expected
    end
end

@testset "A nested ocean without atmospheric pressure takes the parent's sea level on $(arch)" for arch in test_architectures
    η₀ = 0.2
    model = nested_ocean_model(nesting_test_parent(arch; η = η₀), nesting_test_child_grid(arch); atmospheric_pressure = false)
    child = model.child.model
    grid = child.grid
    _, Ny, _ = size(grid)

    @test isnothing(forcing_barotropic_potential(model))
    @test !haskey(model.child.callbacks, :inverse_barometer)

    update_state!(model)
    cpu_grid = on_architecture(CPU(), grid)
    west = on_architecture(CPU(), child.free_surface.barotropic_velocities.U.boundary_conditions.west.condition)
    @test [getbc(west, j, 1, cpu_grid, (; time = 0.0))[2] for j in 1:Ny] ≈ fill(η₀, Ny)

    time_step!(model, 600)
    @test all(isfinite, Array(interior(child.free_surface.displacement)))
end

@testset "The atmosphere's surface pressure reaches a nested ocean's child on $(arch)" for arch in test_architectures
    model = nested_ocean_model(nesting_test_parent(arch), nesting_test_child_grid(arch))
    ocean = Simulation(model; Δt = 600)

    atmosphere_grid = LatitudeLongitudeGrid(arch; size = (8, 8), longitude = (-2, 2), latitude = (28, 32),
                                            topology = (Bounded, Bounded, Flat))
    atmosphere = PrescribedAtmosphere(atmosphere_grid, [0.0, 10days])
    for n in 1:2
        set!(atmosphere.pressure[n], (λ, φ) -> 1e5 + 100 * (φ - 30))
    end

    coupled_model = OceanSeaIceModel(ocean, nothing; atmosphere, radiation = nothing)
    update_state!(coupled_model)

    ρᵒᶜ = coupled_model.interfaces.ocean_properties.reference_density
    Nx, Ny, _ = size(model.child.model.grid)
    Hx, Hy, _ = halo_size(model.child.model.grid)
    potential = Array(parent(forcing_barotropic_potential(model.child.model)))[Hx+1:Hx+Nx, Hy+1:Hy+Ny, 1]
    @test all(potential .> 9e4 / ρᵒᶜ)

    time_step!(coupled_model, 600)
    @test all(isfinite, Array(interior(model.child.model.free_surface.displacement)))
end

@testset "Open boundary conditions move to the CPU with the child's fields on $(arch)" for arch in test_architectures
    # As when output written on `arch` is read back on the CPU
    model = nested_ocean_model(nesting_test_parent(arch), nesting_test_child_grid(arch))
    child = model.child.model
    fields = (u = child.velocities.u, v = child.velocities.v, T = child.tracers.T)

    for name in keys(fields)
        field = fields[name]
        cpu_field = on_architecture(CPU(), field)
        fill_halo_regions!(field)
        fill_halo_regions!(cpu_field)
        @test Array(parent(cpu_field)) ≈ Array(parent(field))
    end
end

@testset "A z★ child samples the parent at its reference depths on $(arch)" for arch in test_architectures
    parent_ocean = nesting_test_parent(arch; T = (λ, φ, z, t) -> 20 + z / 100)
    T_parent = parent_ocean_sources(parent_ocean).T

    zstar_grid(arch) = LatitudeLongitudeGrid(arch; size = (20, 20, 6), halo = (7, 7, 7),
                                             longitude = (-1, 1), latitude = (29, 31),
                                             z = MutableVerticalDiscretization((-1000, 0)),
                                             topology = (Bounded, Bounded, Bounded))

    # A 50 m rise of the free surface lifts every z★ level, and the top cell above the parent's top level
    grid = zstar_grid(arch)
    fill!(grid.z.ηⁿ, 50)

    T_static = CenterField(nesting_test_child_grid(arch))
    T_zstar = CenterField(grid)
    sample_parent!(T_static, (Center(), Center(), Center()), T_parent, 0)
    sample_parent!(T_zstar, (Center(), Center(), Center()), T_parent, 0)
    @test Array(interior(T_zstar)) ≈ Array(interior(T_static))

    model = nested_ocean_model(parent_ocean, zstar_grid(arch))
    time_step!(model, 60.0)
    @test all(isfinite, Array(interior(model.child.model.tracers.T)))
end

@testset "A child deeper than its parent takes the parent's deepest level on $(arch)" for arch in test_architectures
    parent_ocean = nesting_test_parent(arch; T = (λ, φ, z, t) -> 20 + z / 100)
    T_parent = parent_ocean_sources(parent_ocean).T

    # The child's three deepest levels lie below the parent's 1000 m
    grid = LatitudeLongitudeGrid(arch; size = (20, 20, 9), halo = (7, 7, 7),
                                 longitude = (-1, 1), latitude = (29, 31), z = (-1500, 0),
                                 topology = (Bounded, Bounded, Bounded))

    T = CenterField(grid)
    sample_parent!(T, (Center(), Center(), Center()), T_parent, 0)

    z = znodes(T_parent.grid, Center())
    @test all(Array(interior(T, :, :, 1:3)) .≈ 20 + z[1] / 100)
    @test Array(interior(T, 1, 1, 4:9)) ≈ 20 .+ Array(z[1:6]) ./ 100
end

@testset "nested_ocean_model: Flather holds the volume budget on $(arch)" for arch in test_architectures
    u₀ = 0.1
    model = nested_ocean_model(nesting_test_parent(arch; u = u₀), nesting_test_child_grid(arch); coriolis = nothing)
    set!(model, T = 15, S = 35, u = u₀, v = 0)
    update_state!(model)

    grid = on_architecture(CPU(), model.child.model.grid)
    Nx, Ny, _ = size(grid)
    cell_area = [Azᶜᶜᶜ(i, j, 1, grid) for i in 1:Nx, j in 1:Ny]
    displacement = model.child.model.free_surface.displacement
    total_volume() = sum(Array(interior(displacement))[:, :, 1] .* cell_area)

    initial_volume = total_volume()
    for n in 1:200
        time_step!(model, 60.0)
    end

    # A steady throughflow leaves the mean sea level alone to within a micrometer over ~3 hours
    mean_sea_level_drift = (total_volume() - initial_volume) / sum(cell_area)
    @test abs(mean_sea_level_drift) < 1e-6
end

@testset "Flather takes the parent's own depth mean, and the normal velocity integrates to it, on $(arch)" for arch in test_architectures
    # A sheared parent current, u = 0.1 + 0.01k on its six levels, over a 500 m seafloor
    parent_ocean = nesting_test_parent(arch)
    for k in 1:6
        interior(parent_ocean.velocities.u)[:, :, k, :] .= 0.1 + 0.01k
    end
    fill_prescribed_halo_regions!(parent_ocean)

    parent_bottom_height = Field{Center, Center, Nothing}(parent_ocean.grid)
    set!(parent_bottom_height, -500)

    grid = nesting_test_child_grid(arch)
    model = nested_ocean_model(parent_ocean, grid; parent_bottom_height)
    child = model.child.model
    clock = child.clock
    Nz = size(grid, 3)
    Δz = 1000 / Nz

    @allowscalar begin
        u_condition = child.velocities.u.boundary_conditions.west.condition
        @test u_condition isa ConsistentBoundaryVelocity
        U_condition = child.free_surface.barotropic_velocities.U.boundary_conditions.west.condition

        # The parent's levels with centers above -500 m are k = 4, 5, 6: ū = 0.15, over the child's 1000 m column
        Uᵉˣᵗ, _ = getbc(on_architecture(CPU(), U_condition), 10, 1, on_architecture(CPU(), grid), clock)
        @test Uᵉˣᵗ ≈ 0.15 * 1000

        transport = sum(getbc(on_architecture(CPU(), u_condition), 10, k, on_architecture(CPU(), grid), clock) * Δz for k in 1:Nz)
        @test transport ≈ Uᵉˣᵗ
    end
end

@testset "nested_ocean_model blends the child bathymetry toward the parent's seafloor on $(arch)" for arch in test_architectures
    parent_ocean = nesting_test_parent(arch)

    # A flat 1000 m seafloor, with land in the southwest corner
    underlying_grid = nesting_test_child_grid(arch)
    coastal_bottom(λ, φ) = (λ < -0.8) & (φ < 29.5) ? 0 : -1000
    grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(coastal_bottom))

    parent_bottom_height = Field{Center, Center, Nothing}(parent_ocean.grid)
    set!(parent_bottom_height, -500)

    model = nested_ocean_model(parent_ocean, grid; parent_bottom_height, open_sides = (:west, :east, :north))

    # The parent's seafloor in the open sides' boundary cells, the child's beyond the blend, on the closed side and on land
    bottom_height = Array(interior(bottom_height_field(model.child.model.grid)))
    @test bottom_height[1, 10, 1] ≈ -500
    @test bottom_height[20, 10, 1] ≈ -500
    @test bottom_height[10, 20, 1] ≈ -500
    @test bottom_height[10, 10, 1] ≈ -1000
    @test bottom_height[10, 1, 1] ≈ -1000
    @test bottom_height[1, 1, 1] == 0

    # The grid passed in keeps its own seafloor
    @test Array(interior(bottom_height_field(grid)))[1, 10, 1] ≈ -1000

    # Partial cells keep their minimum fractional cell height, and an active cells map follows the blended seafloor
    partial_cell_grid = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(coastal_bottom; minimum_fractional_cell_height = 0.3);
                                             active_cells_map = true)
    set!(parent_bottom_height, -350)
    model = nested_ocean_model(parent_ocean, partial_cell_grid; parent_bottom_height, open_sides = (:west, :east, :north))
    child_grid = model.child.model.grid
    @test child_grid.immersed_boundary isa PartialCellBottom
    @test child_grid.immersed_boundary.minimum_fractional_cell_height ≈ 0.3
    @test has_active_cells_map(child_grid)

    # A -350 m seafloor leaves a bottom cell 0.1Δz tall, which the partial cell deepens to 0.3Δz
    Δz = 1000 / size(underlying_grid, 3)
    @test Array(interior(bottom_height_field(child_grid)))[1, 10, 1] ≈ -2Δz - 0.3Δz
    reference_grid = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(bottom_height_field(child_grid); minimum_fractional_cell_height = 0.3);
                                          active_cells_map = true)
    @test length(child_grid.interior_active_cells) == length(reference_grid.interior_active_cells)
    @test length(child_grid.interior_active_cells) < length(partial_cell_grid.interior_active_cells)

    # The child steps from the parent's time
    @test_throws ArgumentError nested_ocean_model(parent_ocean, underlying_grid; clock = Clock(time = 60.0))
end

@testset "The blended seafloor is level across the open boundary cells on $(arch)" for arch in test_architectures
    parent_ocean = nesting_test_parent(arch)
    underlying_grid = nesting_test_child_grid(arch)
    Nx, Ny, _ = size(underlying_grid)

    # A flat 1000 m seafloor with land in the southwest, under a parent seafloor deepening outward, on partial cells
    coastal_bottom(λ, φ) = (λ < -0.8) & (φ < 29.5) ? 0 : -1000
    grid = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(coastal_bottom; minimum_fractional_cell_height = 0.2))
    parent_bottom_height = Field{Center, Center, Nothing}(parent_ocean.grid)
    set!(parent_bottom_height, (λ, φ) -> -500 - 100 * (abs(λ) + abs(φ - 30)))

    model = nested_ocean_model(parent_ocean, grid; parent_bottom_height, open_sides = (:west, :east, :north))
    h = Array(interior(bottom_height_field(model.child.model.grid)))[:, :, 1]
    parent_on_child = Field{Center, Center, Nothing}(underlying_grid)
    interpolate!(parent_on_child, parent_bottom_height)
    hᵖ = Array(interior(parent_on_child))[:, :, 1]

    # No open boundary cell is deeper or shallower than the first cell inward, corners included
    @test h[Nx, 2:Ny] ≈ h[Nx-1, 2:Ny]
    @test h[1, Ny÷2:Ny] ≈ h[2, Ny÷2:Ny]
    @test h[2:Nx-1, Ny] ≈ h[2:Nx-1, Ny-1]
    @test h[Nx, Ny] ≈ h[Nx-1, Ny-1]

    # The first cell inward holds the parent's seafloor, the closed south side stays the child's, land stays land
    @test h[Nx÷2, Ny-1] ≈ hᵖ[Nx÷2, Ny-1]
    @test h[Nx-1, Ny÷2] ≈ hᵖ[Nx-1, Ny÷2]
    @test h[Nx÷2, 1] ≈ -1000
    @test h[1, 1] == 0

    # A one-cell blend still levels the boundary with the parent's seafloor one cell inward
    model = nested_ocean_model(parent_ocean, grid; parent_bottom_height, open_sides = (:north,), bathymetry_blend_width = 1)
    h = Array(interior(bottom_height_field(model.child.model.grid)))[:, :, 1]
    @test h[Nx÷2, Ny] ≈ h[Nx÷2, Ny-1] ≈ hᵖ[Nx÷2, Ny-1]
    @test h[Nx÷2, Ny-2] ≈ -1000
end

@testset "Boundary relaxation: cos² masks, and velocities relax only their baroclinic part" begin
    grid = nesting_test_child_grid(CPU())
    width = 4
    masks = relaxation_masks(grid, lateral_sides, width)
    μ = Array(interior(masks.c))[:, :, 1]
    m = cos(π / 4width)^2   # half a cell from a boundary face

    @test μ[1, 10] ≈ m
    @test μ[1, 1] ≈ 1 - (1 - m)^2      # two sides combine near a corner
    @test μ[10, 10] == 0

    # A band stops at the first land cell in from its side
    coastal_bottom(λ, φ) = (λ < -0.8) & (φ < 29.5) ? 0 : -1000
    coastal = ImmersedBoundaryGrid(grid, GridFittedBottom(coastal_bottom))
    μ = Array(interior(relaxation_masks(coastal, (:west,), width).c))[:, :, 1]
    @test μ[1, 3] == 0 && μ[3, 3] == 0   # behind the land in rows j ≤ 5
    @test μ[1, 10] ≈ m

    # A sheared child current under a uniform parent one: the relaxation removes the shear, not the transport
    model = nested_ocean_model(nesting_test_parent(CPU(); u = 0.1), grid; coriolis = nothing)
    set!(model, u = (λ, φ, z) -> 0.1 + 1e-4 * (z + 500), v = 0, T = 15, S = 35)
    child = model.child.model
    forcing = child.forcing.u
    model_fields = merge(child.velocities, child.tracers)
    column = [forcing(2, 10, k, grid, child.clock, model_fields) for k in 1:size(grid, 3)]
    @test maximum(abs, column) > 0
    @test abs(sum(column)) < 1e-12 * maximum(abs, column)   # uniform levels: the depth integral is the sum

    # A rank of a distributed grid away from every open side relaxes nothing
    forcings = ocean_boundary_relaxation(grid, NamedTuple(); rate = 1e-4, width)
    @test keys(forcings) == (:u, :v, :T, :S)
    @test forcings.T(2, 10, 1, grid, child.clock, model_fields) == 0
end

@testset "Boundary relaxation: flow-dependent tracer rates" begin
    grid = nesting_test_child_grid(CPU())
    Nx, Ny, Nz = size(grid)
    j = Ny ÷ 2
    rate = (inflow = 1e-4, outflow = 0)

    # An eastward current enters through the west side and leaves through the east side
    model = nested_ocean_model(nesting_test_parent(CPU(); u = 0.1, T = 15), grid; coriolis = nothing, relaxation_rate = rate)
    set!(model, u = (λ, φ, z) -> 0.1 + 1e-4 * (z + 500), v = 0, T = 10, S = 35)
    child = model.child.model
    model_fields = merge(child.velocities, child.tracers)
    T_forcing(i) = [child.forcing.T(i, j, k, grid, child.clock, model_fields) for k in 1:Nz]
    u_forcing(i) = [child.forcing.u(i, j, k, grid, child.clock, model_fields) for k in 1:Nz]

    @test all(T_forcing(2) .> 0)
    @test all(T_forcing(Nx - 1) .== 0)

    # The velocities relax at the inflow rate on either side
    @test maximum(abs, u_forcing(2)) > 0
    @test maximum(abs, u_forcing(Nx - 1)) > 0
end

@testset "A flow-dependent relaxation steps on $(arch)" for arch in test_architectures
    model = nested_ocean_model(nesting_test_parent(arch; u = 0.1, T = 15), nesting_test_child_grid(arch);
                               coriolis = nothing, relaxation_rate = (inflow = 1e-4, outflow = 0))
    set!(model, u = 0.1, v = 0, T = 10, S = 35)
    time_step!(model, 60)
    T = Array(interior(model.child.model.tracers.T))
    @test all(isfinite, T)
    @test maximum(T) > 10
end

@testset "regrid_bathymetry from the missing values of an ocean dataset on $(arch)" for arch in test_architectures
    grid = coastal_grid(arch).underlying_grid
    metadatum = Metadatum(:temperature; dataset = SyntheticOcean(), date = first(synthetic_dates),
                          region = BoundingBox(grid; padding = 10))

    bottom_height = Array(interior(regrid_bathymetry(grid, metadatum; major_basins = Inf, cache = false)))

    # The western columns lie on the synthetic continent (λ ≤ 20°); the eastern ones are open ocean
    @test all(bottom_height[1, :, 1] .== 0)
    @test all(bottom_height[end, :, 1] .< -1000)
end

@testset "A daily-mean parent brackets the run with its samples" begin
    # GLORYSDaily samples sit at noon, so a run starting at midnight needs the day before
    dates = (DateTime(2018, 1, 29), DateTime(2018, 2, 5))
    @test bracketing_dates(GLORYSDaily(), :temperature, dates) == DateTime(2018, 1, 28):Day(1):DateTime(2018, 2, 5)
    @test bracketing_dates(GLORYSDaily(), :temperature, [first(dates)]) == [DateTime(2018, 1, 28), DateTime(2018, 1, 29)]
end

@testset "bottom_height_from_mask: the seafloor a dataset marks with missing values" begin
    # z runs bottom-to-top: k = 1 is the deepest cell, whose bottom face sits at -100
    grid = LatitudeLongitudeGrid(size = (3, 1, 4), longitude = (-1, 1), latitude = (-1, 1),
                                 z = (-100, 0), topology = (Bounded, Bounded, Bounded))

    mask = Field{Center, Center, Center}(grid, Bool)

    # Column 1 wet throughout, column 2 wet only in the top two cells, column 3 dry throughout
    interior(mask)[1, 1, :] .= false
    interior(mask)[2, 1, :] .= (true, true, false, false)
    interior(mask)[3, 1, :] .= true

    bottom_height = Array(interior(bottom_height_from_mask(mask)))

    @test bottom_height[1, 1, 1] == -100
    @test bottom_height[2, 1, 1] == -50
    @test bottom_height[3, 1, 1] == 0
end
