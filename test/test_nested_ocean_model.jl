include("runtests_setup.jl")

using NumericalEarth.DataWrangling: bracketing_dates
using NumericalEarth.EarthSystemModels: ocean_surface_salinity, ocean_surface_temperature
using NumericalEarth.Oceans: fill_prescribed_halo_regions!, forcing_barotropic_potential, open_boundary_sides
using Oceananigans: prognostic_fields, prognostic_state, restore_prognostic_state!
using Oceananigans.BoundaryConditions: fill_halo_regions!, getbc, GravityWaveRadiation, NormalFlow, NormalRadiation,
                                       ObliqueRadiation, SurfaceWaveRadiation, TracerReservoir, Value
using Oceananigans.Grids: MutableVerticalDiscretization, TwoSided, inactive_cell, topology
using Oceananigans.ImmersedBoundaries: bottom_height_field
using Oceananigans.Operators: Azᶜᶜᶜ, Δzᶠᶜᶜ, rotation_angle
using Oceananigans.OrthogonalSphericalShellGrids: RotatedLatitudeLongitudeGrid
using Oceananigans.Units: days
using ClimaSeaIce.SeaIceThermodynamics: melting_temperature

# The synthetic ocean: 10°, land over λ ∈ [-60, 20] and φ ∈ [-30, 40], and uniform u = 0.1, v = -0.05 and η = 0.2
synthetic_dates = (DateTime(2000, 1, 1), DateTime(2000, 3, 1))

# The western edge of this box, λ = 10°, runs over land from 30°S to 40°N, so it is closed.
function coastal_grid(arch)
    grid = LatitudeLongitudeGrid(arch; size = (16, 12, 6), longitude = (10, 50), latitude = (-25, 35), z = (-4000, 0),
                                 halo = (7, 7, 7), topology = (TwoSided{Closed, Open}, Open, Bounded))
    return ImmersedBoundaryGrid(grid, GridFittedBottom(synthetic_bottom_height(grid)))
end

@testset "A periodic direction has no open boundary sides" begin
    grid = LatitudeLongitudeGrid(size = (16, 12, 6), longitude = (0, 360), latitude = (-40, 0), z = (-4000, 0),
                                 topology = (Periodic, Open, Bounded))
    @test Set(open_boundary_sides(grid)) == Set((:south, :north))
end

# The open sides read the parent
function check_nested_ocean(nested)
    model = nested.child.model
    grid = on_architecture(CPU(), model.grid)
    clock = model.clock
    Nx, Ny, Nz = size(grid)
    j = Ny ÷ 2

    east_normal_velocity = on_architecture(CPU(), model.velocities.u.boundary_conditions.east.condition)
    north_normal_velocity = on_architecture(CPU(), model.velocities.v.boundary_conditions.north.condition)
    @test getbc(east_normal_velocity, j, Nz, grid, clock, nothing) ≈ 0.1 rtol = 1e-6
    @test getbc(north_normal_velocity, Nx ÷ 2, Nz, grid, clock, nothing) ≈ -0.05 rtol = 1e-6

    # Flather: the parent transport through the child's wet column, and the parent's sea level
    exterior = on_architecture(CPU(), model.free_surface.barotropic_velocities.U.boundary_conditions.east.condition)
    exterior_transport, exterior_sea_level = getbc(exterior, j, 1, grid, clock, nothing)

    wet_depth = 0.0
    for k in 1:Nz
        if !inactive_cell(Nx, j, k, grid)
            wet_depth += Δzᶠᶜᶜ(Nx + 1, j, k, grid)
        end
    end

    @test exterior_transport ≈ 0.1 * wet_depth rtol = 1e-6
    @test exterior_sea_level ≈ 0.2 rtol = 1e-6

    # A wet cell; immersed cells hold zeros
    @test Array(interior(model.tracers.S))[Nx, j, Nz] > 33

    return nothing
end

@testset "A nested ocean in a synthetic dataset couples like an ocean on $(arch)" for arch in test_architectures
    ocean = nested_ocean_simulation(coastal_grid(arch), SyntheticOcean(); dates = synthetic_dates, parent_padding = 10,
                                    relaxation_width = 3, Δt = 60)
    nested = ocean.model
    child = nested.child.model
    check_nested_ocean(nested)

    # The interior starts from the parent's full-domain snapshot
    @test maximum(abs, filter(!iszero, Array(interior(child.velocities.u)))) ≈ 0.1 rtol = 1e-6
    @test maximum(abs, filter(!iszero, Array(interior(child.free_surface.displacement)))) ≈ 0.2 rtol = 1e-6

    atmosphere = synthetic_prescribed_atmosphere(arch)
    radiation = synthetic_prescribed_radiation(arch)
    coupled_model = OceanOnlyModel(ocean; atmosphere, radiation)

    for _ in 1:2
        time_step!(coupled_model, 60)
    end

    @test nested.parent.clock.time == child.clock.time == 120
    @test !any(isnan, Array(interior(child.velocities.u)))
    @test !any(isnan, Array(interior(child.tracers.T)))

    # The atmosphere's surface pressure reaches the child
    ρᵒᶜ = coupled_model.interfaces.ocean_properties.reference_density
    Nx, Ny, _ = size(child.grid)
    potential = on_architecture(CPU(), forcing_barotropic_potential(ocean))
    @test all(potential[1:Nx, 1:Ny, 1] .≈ 101325 / ρᵒᶜ)
end

@testset "A restored nested ocean resumes at the checkpoint time on $(arch)" for arch in test_architectures
    grid = coastal_grid(arch)
    continuous = nested_ocean_model(grid, SyntheticOcean(); dates = synthetic_dates, parent_padding = 10, relaxation_width = 3)
    restarted = nested_ocean_model(grid, SyntheticOcean(); dates = synthetic_dates, parent_padding = 10, relaxation_width = 3)

    for n in 1:3
        time_step!(continuous, 60)
    end

    restore_prognostic_state!(restarted, prognostic_state(continuous))
    @test restarted.parent.clock.time == restarted.child.model.clock.time == 180

    time_step!(continuous, 60)
    time_step!(restarted, 60)

    for (restarted_field, continuous_field) in zip(prognostic_fields(restarted), prognostic_fields(continuous))
        @test Array(interior(restarted_field)) ≈ Array(interior(continuous_field))
    end
end

@testset "nested_ocean_model in a full-domain PrescribedOcean on $(arch)" for arch in test_architectures
    region = BoundingBox(longitude = (0, 60), latitude = (-35, 45))
    parent_ocean = PrescribedOcean(region, synthetic_dates, SyntheticOcean(); architecture = arch)

    # The dataset's four levels, at the monthly samples that bracket the dates
    @test size(parent_ocean.temperature, 3) == 4
    @test length(parent_ocean.times) == 3

    check_nested_ocean(nested_ocean_model(parent_ocean, coastal_grid(arch); relaxation_width = 3))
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

nesting_test_child_grid(arch; topology = (Open, Open, Bounded)) =
    LatitudeLongitudeGrid(arch; size = (20, 20, 6), halo = (7, 7, 7), longitude = (-1, 1), latitude = (29, 31), z = (-1000, 0),
                          topology)

@testset "A nested ocean forms frazil in its child on $(arch)" for arch in test_architectures
    model = nested_ocean_model(nesting_test_parent(arch; u = 0, T = -2.5), nesting_test_child_grid(arch))
    child = model.child.model

    # The first step initializes the child, so the cold state is set after it
    time_step!(model, 60)
    set!(child, T = -2.5)
    time_step!(model, 60)

    frazil = model.child.callbacks[:frazil].func
    z = reshape(Array(znodes(child.grid, Center())), 1, 1, :)
    Tₘ = melting_temperature.(Ref(frazil.liquidus), 35, z)

    @test all(Array(interior(child.tracers.T)) .≈ max.(Tₘ, -2.5))
    @test all(Array(interior(frazil.heat)) .< 0)
end

@testset "PrescribedOcean: surface fields on a single level, volumetric ones otherwise, on $(arch)" for arch in test_architectures
    surface_grid = LatitudeLongitudeGrid(arch; size = (8, 8, 1), longitude = (-1, 1), latitude = (-1, 1), z = (-1, 0),
                                         topology = (Bounded, Bounded, Bounded))
    surface_ocean = PrescribedOcean(surface_grid)

    @test location(surface_ocean.temperature)  == (Center, Center, Nothing)
    @test location(surface_ocean.salinity)     == (Center, Center, Nothing)
    @test location(surface_ocean.velocities.u) == (Center, Center, Nothing)

    grid = LatitudeLongitudeGrid(arch; size = (8, 8, 4), longitude = (-1, 1), latitude = (-1, 1), z = (-100, 0),
                                 topology = (Bounded, Bounded, Bounded))
    Nz = size(grid, 3)
    times = [0, 2days]
    T = FieldTimeSeries{Center, Center, Center}(grid, times)
    S = FieldTimeSeries{Center, Center, Center}(grid, times)
    for n in 1:2, k in 1:Nz
        view(interior(T), :, :, k, n) .= 10k + n
        view(interior(S), :, :, k, n) .= 30 + k
    end
    ocean = PrescribedOcean(grid, times; temperature = T, salinity = S)

    @test location(ocean.velocities.v) == (Center, Center, Center)
    @test location(ocean.free_surface) == (Center, Center, Nothing)

    # The surface fields hold the top level at the ocean clock
    @test all(Array(interior(ocean_surface_temperature(ocean))) .== 10Nz + 1)
    @test all(Array(interior(ocean_surface_salinity(ocean))) .== 30 + Nz)

    time_step!(ocean, 1days)
    @test all(Array(interior(ocean_surface_temperature(ocean))) .≈ 10Nz + 1.5)
end

@testset "nested_ocean_model: boundary conditions land where the nest needs them on $(arch)" for arch in test_architectures
    model = nested_ocean_model(nesting_test_parent(arch), nesting_test_child_grid(arch))
    child = model.child.model
    U = child.free_surface.barotropic_velocities.U
    V = child.free_surface.barotropic_velocities.V
    η = child.free_surface.displacement

    # Flather on the barotropic transport, on the sides each component is normal to
    for side in (:west, :east)
        bc = getproperty(U.boundary_conditions, side)
        @test bc.classification isa NormalFlow
        @test bc.classification.scheme isa GravityWaveRadiation
    end

    for side in (:south, :north)
        bc = getproperty(V.boundary_conditions, side)
        @test bc.classification isa NormalFlow
        @test bc.classification.scheme isa GravityWaveRadiation
    end

    # Chapman on the free surface, reservoirs on the tracers, and oblique radiation on the velocities
    for side in lateral_sides
        bc = getproperty(η.boundary_conditions, side)
        @test bc.classification isa Value
        @test bc.classification.scheme isa SurfaceWaveRadiation

        for name in (:T, :S)
            bc = getproperty(child.tracers[name].boundary_conditions, side)
            @test bc.classification isa Value
            @test bc.classification.scheme isa TracerReservoir
        end

        bc = getproperty(child.velocities.u.boundary_conditions, side)
        @test bc.classification isa (side in (:west, :east) ? NormalFlow : Value)
        @test bc.classification.scheme isa ObliqueRadiation

        bc = getproperty(child.velocities.v.boundary_conditions, side)
        @test bc.classification isa (side in (:south, :north) ? NormalFlow : Value)
        @test bc.classification.scheme isa ObliqueRadiation
    end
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

@testset "nested_ocean_model: a quiescent parent leaves a uniform child unchanged on $(arch)" for arch in test_architectures
    T₀, S₀ = 15.0, 35.0
    reservoir = TracerReservoir(inflow_length_scale = 2e4, outflow_length_scale = 0)
    radiation = NormalRadiation(inflow_timescale = 1days, outflow_timescale = 360days)

    # Radiating boundaries on all four sides must not manufacture a gradient out of a uniform state
    for tracer_scheme in (reservoir, radiation)
        model = nested_ocean_model(nesting_test_parent(arch; u = 0, T = T₀, S = S₀), nesting_test_child_grid(arch); tracer_scheme)

        for n in 1:20
            time_step!(model, 60.0)
        end

        @test maximum(abs, Array(interior(model.child.model.tracers.T)) .- T₀) < 1e-10
        @test maximum(abs, Array(interior(model.child.model.tracers.S)) .- S₀) < 1e-10
        @test model.parent.clock.time == model.clock.time == 20 * 60.0
    end
end

# A child on a rotated grid, nested in a parent that covers it with uniform eastward and northward velocities
function rotated_nested_ocean(arch; north_pole, longitude, latitude, eastward_velocity, northward_velocity)
    grid = RotatedLatitudeLongitudeGrid(arch; size = (16, 16, 6), halo = (7, 7, 7), north_pole, longitude, latitude,
                                        z = (-1000, 0), topology = (Open, Open, Bounded))

    box = BoundingBox(grid; padding = 1)
    parent_grid = LatitudeLongitudeGrid(arch; size = (24, 24, 6), longitude = box.longitude, latitude = box.latitude,
                                        z = (-1000, 0), topology = (Bounded, Bounded, Bounded))

    parent_ocean = PrescribedOcean(parent_grid, [0.0, 10days])
    set!(parent_ocean; T = 15, S = 35, u = eastward_velocity, v = northward_velocity, η = 0)

    return nested_ocean_model(parent_ocean, grid)
end

# The eastward and northward velocities along the axes of the CPU `grid` at its `u` and `v` points, from the corners straddling each
function velocities_along_grid_axes(grid, eastward_velocity, northward_velocity)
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

    u = [eastward_velocity * n - northward_velocity * e for (e, n) in y_lines]
    v = [northward_velocity * e - eastward_velocity * n for (e, n) in x_lines]

    return u, v
end

@testset "A nested ocean on a rotated grid takes the parent's velocities along its own axes on $(arch)" for arch in test_architectures
    eastward_velocity, northward_velocity = 0.1, -0.05

    nested = rotated_nested_ocean(arch; north_pole = (-150, 40), longitude = (118, 122), latitude = (-2, 2),
                                  eastward_velocity, northward_velocity)
    grid = on_architecture(CPU(), nested.child.model.grid)
    Nx, Ny, Nz = size(grid)

    expected_x_velocity, expected_y_velocity = velocities_along_grid_axes(grid, eastward_velocity, northward_velocity)
    u = Array(interior(nested.child.model.velocities.u))
    v = Array(interior(nested.child.model.velocities.v))
    for k in 1:Nz
        @test u[:, :, k] ≈ expected_x_velocity atol = 1e-4
        @test v[:, :, k] ≈ expected_y_velocity atol = 1e-4
    end

    for n in 1:3
        time_step!(nested, 60)
    end

    @test !any(isnan, Array(interior(nested.child.model.velocities.u)))
    @test maximum(abs, Array(interior(nested.child.model.tracers.T)) .- 15) < 1e-10

    # A few degrees from the pole the axes turn by degrees per cell, so a face needs its own angle, not a center's
    nested = rotated_nested_ocean(arch; north_pole = (180, 0), longitude = (172, 176), latitude = (-2, 2),
                                  eastward_velocity, northward_velocity)
    grid = on_architecture(CPU(), nested.child.model.grid)
    expected_x_velocity, expected_y_velocity = velocities_along_grid_axes(grid, eastward_velocity, northward_velocity)
    u = Array(interior(nested.child.model.velocities.u))[:, :, Nz]
    v = Array(interior(nested.child.model.velocities.v))[:, :, Nz]

    θ = [rotation_angle(i, j, grid, Center(), Center()) for i in 1:Nx+1, j in 1:Ny+1]
    center_rotated_x_velocity = [eastward_velocity * cos(θ[i, j]) - northward_velocity * sin(θ[i, j]) for i in 1:Nx+1, j in 1:Ny]
    center_rotated_y_velocity = [eastward_velocity * sin(θ[i, j]) + northward_velocity * cos(θ[i, j]) for i in 1:Nx, j in 1:Ny+1]
    @test maximum(abs, u .- expected_x_velocity) < maximum(abs, center_rotated_x_velocity .- expected_x_velocity) / 10
    @test maximum(abs, v .- expected_y_velocity) < maximum(abs, center_rotated_y_velocity .- expected_y_velocity) / 10

    # The x axis of this grid points south at its center, and its y axis east
    nested = rotated_nested_ocean(arch; north_pole = (90, 0), longitude = (-122, -118), latitude = (-2, 2),
                                  eastward_velocity, northward_velocity)
    u = Array(interior(nested.child.model.velocities.u))
    v = Array(interior(nested.child.model.velocities.v))
    @test u[Nx÷2 + 1, Ny÷2, Nz] ≈ -northward_velocity atol = 1e-3
    @test v[Nx÷2, Ny÷2 + 1, Nz] ≈ eastward_velocity atol = 1e-3
    time_step!(nested, 60)
    @test !any(isnan, Array(interior(nested.child.model.velocities.v)))
end

@testset "Split-explicit substeps past the child step hold the parent, not extrapolate it, on $(arch)" for arch in test_architectures
    # A parent free surface rising from 0 to 1 m over its 10 days
    parent_ocean = nesting_test_parent(arch)
    interior(parent_ocean.free_surface)[:, :, 1, 2] .= 1
    fill_prescribed_halo_regions!(parent_ocean)

    model = nested_ocean_model(parent_ocean, nesting_test_child_grid(arch))
    Δt = 600.0
    time_step!(model, Δt)

    grid = on_architecture(CPU(), model.child.model.grid)
    exterior = on_architecture(CPU(), model.child.model.free_surface.barotropic_velocities.U.boundary_conditions.west.condition)
    parent_sea_level(t) = t / 10days
    exterior_sea_level(t) = getbc(exterior, size(grid, 2) ÷ 2, 1, grid, (; time = t), nothing)[2]

    @test exterior_sea_level(Δt / 2) ≈ parent_sea_level(Δt / 2)
    @test exterior_sea_level(Δt) ≈ parent_sea_level(Δt)
    @test exterior_sea_level(3Δt / 2) ≈ parent_sea_level(Δt)
end

@testset "Flather adds the child's inverse-barometer sea level to the parent's on $(arch)" for arch in test_architectures
    parent_sea_level = 0.2
    model = nested_ocean_model(nesting_test_parent(arch; η = parent_sea_level), nesting_test_child_grid(arch))
    child = model.child.model
    grid = on_architecture(CPU(), child.grid)
    Nx, Ny, Nz = size(grid)

    # A pressure potential pᵃᵗ / ρᵒᶜ rising northward by 10 m² s⁻² per degree, as the atmosphere would fill it
    pressure_potential = Field{Center, Center, Nothing}(child.grid)
    set!(pressure_potential, (λ, φ) -> 10 * (φ - 29) + λ)
    parent(forcing_barotropic_potential(child)) .= parent(pressure_potential)
    initial_sea_level = Array(interior(child.free_surface.displacement, :, :, 1))
    update_state!(model)

    g = child.free_surface.gravitational_acceleration
    potential = Array(interior(pressure_potential, :, :, 1))
    Az = [Azᶜᶜᶜ(i, j, Nz, grid) for i in 1:Nx, j in 1:Ny]
    inverse_barometer_sea_level = (sum(potential .* Az) / sum(Az) .- potential) ./ g

    U = child.free_surface.barotropic_velocities.U
    V = child.free_surface.barotropic_velocities.V
    exterior_sea_level(bc, s) = getbc(on_architecture(CPU(), bc.condition), s, 1, grid, (; time = 0.0), nothing)[2]

    @test [exterior_sea_level(U.boundary_conditions.west, j) for j in 1:Ny] ≈ parent_sea_level .+ inverse_barometer_sea_level[1, :]
    @test [exterior_sea_level(U.boundary_conditions.east, j) for j in 1:Ny] ≈ parent_sea_level .+ inverse_barometer_sea_level[Nx, :]
    @test [exterior_sea_level(V.boundary_conditions.south, i) for i in 1:Nx] ≈ parent_sea_level .+ inverse_barometer_sea_level[:, 1]
    @test [exterior_sea_level(V.boundary_conditions.north, i) for i in 1:Nx] ≈ parent_sea_level .+ inverse_barometer_sea_level[:, Ny]

    # Before the first step the interior takes the inverse barometer too, moving no volume, and the halos follow it
    sea_level = Array(interior(child.free_surface.displacement, :, :, 1))
    @test sea_level ≈ initial_sea_level .+ inverse_barometer_sea_level
    @test abs(sum((sea_level .- initial_sea_level) .* Az)) < 1e-12 * sum(abs, (sea_level .- initial_sea_level) .* Az)

    displacement = on_architecture(CPU(), child.free_surface.displacement).data
    @test displacement[0, 1:Ny, Nz+1] == displacement[1, 1:Ny, Nz+1]
    @test displacement[Nx+1, 1:Ny, Nz+1] == displacement[Nx, 1:Ny, Nz+1]

    time_step!(model, 600)
    @test all(isfinite, Array(interior(child.free_surface.displacement)))

    # A parent sea level that holds the inverse barometer already is taken as it is
    model = nested_ocean_model(nesting_test_parent(arch; η = parent_sea_level), nesting_test_child_grid(arch);
                               parent_includes_inverse_barometer = true)
    parent(forcing_barotropic_potential(model)) .= parent(pressure_potential)
    update_state!(model)
    west = model.child.model.free_surface.barotropic_velocities.U.boundary_conditions.west
    @test [exterior_sea_level(west, j) for j in 1:Ny] ≈ fill(parent_sea_level, Ny)

    # So is the parent's sea level for a child that feels no atmospheric pressure
    model = nested_ocean_model(nesting_test_parent(arch; η = parent_sea_level), nesting_test_child_grid(arch);
                               atmospheric_pressure = false)
    @test isnothing(forcing_barotropic_potential(model))
    update_state!(model)
    west = model.child.model.free_surface.barotropic_velocities.U.boundary_conditions.west
    @test [exterior_sea_level(west, j) for j in 1:Ny] ≈ fill(parent_sea_level, Ny)

    time_step!(model, 600)
    @test all(isfinite, Array(interior(model.child.model.free_surface.displacement)))
end

@testset "Open boundary conditions move to the CPU with the child's fields on $(arch)" for arch in test_architectures
    # As when output written on `arch` is read back on the CPU
    model = nested_ocean_model(nesting_test_parent(arch), nesting_test_child_grid(arch))
    child = model.child.model

    for field in (child.velocities.u, child.velocities.v, child.tracers.T)
        cpu_field = on_architecture(CPU(), field)
        fill_halo_regions!(field)
        fill_halo_regions!(cpu_field)
        @test Array(parent(cpu_field)) ≈ Array(parent(field))
    end
end

@testset "A z★ child samples the parent at its reference depths on $(arch)" for arch in test_architectures
    # A parent sea level 50 m up lifts every z★ level of the child, and its top cell above the parent's top level
    parent_ocean = nesting_test_parent(arch; u = 0, T = (λ, φ, z, t) -> 20 + z / 100, η = 50)
    grid = LatitudeLongitudeGrid(arch; size = (20, 20, 6), halo = (7, 7, 7), longitude = (-1, 1), latitude = (29, 31),
                                 z = MutableVerticalDiscretization((-1000, 0)), topology = (Open, Open, Bounded))
    model = nested_ocean_model(parent_ocean, grid)
    time_step!(model, 60.0)

    # The boundaries take the parent at the child's reference depths, so every column keeps the profile it started with
    Nx, Ny, _ = size(grid)
    T = Array(interior(model.child.model.tracers.T))
    @test maximum(abs, T .- T[Nx÷2:Nx÷2, Ny÷2:Ny÷2, :]) < 1e-8
end

@testset "nested_ocean_model: Flather holds the volume budget on $(arch)" for arch in test_architectures
    model = nested_ocean_model(nesting_test_parent(arch; u = 0.1), nesting_test_child_grid(arch); coriolis = nothing)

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

@testset "Flather takes the parent's own depth mean on $(arch)" for arch in test_architectures
    # A sheared parent current, u = 0.1 + 0.01k on its six levels, over a 500 m seafloor
    parent_ocean = nesting_test_parent(arch)
    for k in 1:6
        interior(parent_ocean.velocities.u)[:, :, k, :] .= 0.1 + 0.01k
    end
    fill_prescribed_halo_regions!(parent_ocean)

    parent_bottom_height = Field{Center, Center, Nothing}(parent_ocean.grid)
    set!(parent_bottom_height, -500)

    model = nested_ocean_model(parent_ocean, nesting_test_child_grid(arch); parent_bottom_height)
    child = model.child.model
    grid = on_architecture(CPU(), child.grid)
    exterior = on_architecture(CPU(), child.free_surface.barotropic_velocities.U.boundary_conditions.west.condition)

    # The parent's levels with centers above -500 m are k = 4, 5, 6: ū = 0.15, over the child's 1000 m column
    exterior_transport, _ = getbc(exterior, size(grid, 2) ÷ 2, 1, grid, child.clock, nothing)
    @test exterior_transport ≈ 0.15 * 1000
end

# A flat 1000 m seafloor, with land in the southwest corner
coastal_bottom(λ, φ) = (λ < -0.8) & (φ < 29.5) ? 0 : -1000

@testset "nested_ocean_model blends the child bathymetry toward the parent's seafloor on $(arch)" for arch in test_architectures
    parent_ocean = nesting_test_parent(arch)
    underlying_grid = nesting_test_child_grid(arch; topology = (Open, TwoSided{Closed, Open}, Bounded))
    Nx, Ny, Nz = size(underlying_grid)

    grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(coastal_bottom))
    parent_bottom_height = Field{Center, Center, Nothing}(parent_ocean.grid)
    set!(parent_bottom_height, -500)
    model = nested_ocean_model(parent_ocean, grid; parent_bottom_height)

    # The parent's seafloor in the open sides' boundary cells, the child's beyond the blend, on the closed side and on land
    bottom_height = Array(interior(bottom_height_field(model.child.model.grid)))[:, :, 1]
    @test bottom_height[1, Ny÷2] ≈ -500
    @test bottom_height[Nx, Ny÷2] ≈ -500
    @test bottom_height[Nx÷2, Ny] ≈ -500
    @test bottom_height[Nx÷2, Ny÷2] ≈ -1000
    @test bottom_height[Nx÷2, 1] ≈ -1000
    @test bottom_height[1, 1] == 0

    # The grid passed in keeps its own seafloor
    @test Array(interior(bottom_height_field(grid)))[1, Ny÷2, 1] ≈ -1000

    # Partial cells keep their minimum fractional cell height, and an active cells map follows the blended seafloor:
    # a -350 m seafloor leaves a bottom cell 0.1Δz tall, which the partial cell deepens to 0.3Δz
    partial_cell_grid = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(coastal_bottom; minimum_fractional_cell_height = 0.3);
                                             active_cells_map = true)
    set!(parent_bottom_height, -350)
    model = nested_ocean_model(parent_ocean, partial_cell_grid; parent_bottom_height)
    child_grid = model.child.model.grid
    Δz = 1000 / Nz
    @test Array(interior(bottom_height_field(child_grid)))[1, Ny÷2, 1] ≈ -2Δz - 0.3Δz

    reference_grid = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(bottom_height_field(child_grid); minimum_fractional_cell_height = 0.3);
                                          active_cells_map = true)
    @test length(child_grid.interior_active_cells) == length(reference_grid.interior_active_cells)
    @test length(child_grid.interior_active_cells) < length(partial_cell_grid.interior_active_cells)

    # Under a parent seafloor deepening outward, no open boundary cell is deeper or shallower than the first cell inward,
    # corners included, and the first cell inward holds the parent's seafloor
    partial_cell_grid = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(coastal_bottom; minimum_fractional_cell_height = 0.2))
    set!(parent_bottom_height, (λ, φ) -> -500 - 100 * (abs(λ) + abs(φ - 30)))
    model = nested_ocean_model(parent_ocean, partial_cell_grid; parent_bottom_height)
    bottom_height = Array(interior(bottom_height_field(model.child.model.grid)))[:, :, 1]

    interpolated_parent_height = Field{Center, Center, Nothing}(underlying_grid)
    interpolate!(interpolated_parent_height, parent_bottom_height)
    parent_height = Array(interior(interpolated_parent_height))[:, :, 1]

    @test bottom_height[Nx, 2:Ny] ≈ bottom_height[Nx-1, 2:Ny]
    @test bottom_height[1, Ny÷2:Ny] ≈ bottom_height[2, Ny÷2:Ny]
    @test bottom_height[2:Nx-1, Ny] ≈ bottom_height[2:Nx-1, Ny-1]
    @test bottom_height[Nx, Ny] ≈ bottom_height[Nx-1, Ny-1]
    @test bottom_height[Nx÷2, Ny-1] ≈ parent_height[Nx÷2, Ny-1]
    @test bottom_height[Nx-1, Ny÷2] ≈ parent_height[Nx-1, Ny÷2]
    @test bottom_height[Nx÷2, 1] ≈ -1000
    @test bottom_height[1, 1] == 0

    # The narrowest blend, two cells, takes the parent's seafloor on the boundary cells and the first cells inward only
    north_grid = ImmersedBoundaryGrid(nesting_test_child_grid(arch; topology = (Bounded, TwoSided{Closed, Open}, Bounded)),
                                      PartialCellBottom(coastal_bottom; minimum_fractional_cell_height = 0.2))
    model = nested_ocean_model(parent_ocean, north_grid; parent_bottom_height, bathymetry_blend_width = 2)
    bottom_height = Array(interior(bottom_height_field(model.child.model.grid)))[:, :, 1]
    @test bottom_height[Nx÷2, Ny] ≈ bottom_height[Nx÷2, Ny-1] ≈ parent_height[Nx÷2, Ny-1]
    @test bottom_height[Nx÷2, Ny-2] ≈ -1000
end

# The boundary relaxation's contribution to the child's tendencies
function relaxation_tendencies(model)
    child = model.child
    G = child.model.timestepper.Gⁿ
    for name in (:u, :v, :T, :S)
        fill!(G[name], 0)
    end
    for name in (:boundary_velocity_relaxation, :boundary_tracer_relaxation)
        child.callbacks[name](child.model)
    end
    return G
end

@testset "Boundary relaxation removes the shear, not the transport, and stops at the coast" begin
    # A sheared and colder child under a uniform parent, nested through its west side only
    child_grid = nesting_test_child_grid(CPU(); topology = (TwoSided{Open, Closed}, Bounded, Bounded))
    grid = ImmersedBoundaryGrid(child_grid, GridFittedBottom(coastal_bottom))
    Ny = size(grid, 2)
    model = nested_ocean_model(nesting_test_parent(CPU(); u = 0.1, T = 15), grid; coriolis = nothing)
    set!(model, u = (λ, φ, z) -> 0.1 + 1e-4 * (z + 500), v = 0, T = 10, S = 35)
    tendencies = relaxation_tendencies(model)

    column = Array(interior(tendencies.u))[2, Ny÷2, :]
    @test maximum(abs, column) > 0
    @test abs(sum(column)) < 1e-12 * maximum(abs, column)   # uniform levels: the depth integral is the sum

    # Behind the land in rows j ≤ 5 nothing relaxes
    temperature_tendency = Array(interior(tendencies.T))[:, :, 1]
    @test temperature_tendency[2, Ny÷2] > 0
    @test temperature_tendency[3, 3] == 0
end

@testset "Boundary relaxation: flow-dependent tracer rates on $(arch)" for arch in test_architectures
    grid = nesting_test_child_grid(arch)
    Nx, Ny, _ = size(grid)

    # An eastward current enters through the west side and leaves through the east side
    model = nested_ocean_model(nesting_test_parent(arch; u = 0.1, T = 15), grid; coriolis = nothing,
                               relaxation_rate = (inflow = 1e-4, outflow = 0))
    set!(model, u = (λ, φ, z) -> 0.1 + 1e-4 * (z + 500), v = 0, T = 10, S = 35)

    # Inflow and outflow are judged by the transport velocities, which a time step computes
    time_step!(model, 60)
    tendencies = relaxation_tendencies(model)
    temperature_tendency = Array(interior(tendencies.T))[:, Ny÷2, :]
    velocity_tendency = Array(interior(tendencies.u))[:, Ny÷2, :]

    # Inflow relaxes and outflow does not, and the interior beyond the relaxation width is left alone
    @test all(temperature_tendency[2, :] .> 0)
    @test all(temperature_tendency[Nx - 1, :] .== 0)
    @test all(temperature_tendency[Nx ÷ 2, :] .== 0)

    # The velocities relax at the inflow rate on either side
    @test maximum(abs, velocity_tendency[2, :]) > 0
    @test maximum(abs, velocity_tendency[Nx - 1, :]) > 0

    T = Array(interior(model.child.model.tracers.T))
    @test all(isfinite, T)
    @test maximum(T) > 10
end

@testset "regrid_bathymetry from the missing values of an ocean dataset on $(arch)" for arch in test_architectures
    grid = LatitudeLongitudeGrid(arch; size = (16, 12, 6), longitude = (10, 50), latitude = (-25, 35), z = (-4000, 0))
    metadatum = Metadatum(:temperature; dataset = SyntheticOcean(), date = first(synthetic_dates),
                          region = BoundingBox(grid; padding = 10))

    bottom_height = Array(interior(regrid_bathymetry(grid, metadatum; major_basins = Inf, cache = false)))

    # The western columns lie on the synthetic continent (λ ≤ 20°); the eastern ones reach the dataset's 5000 m bottom
    @test all(bottom_height[1, :, 1] .== 0)
    @test all(bottom_height[end, :, 1] .≈ -5000)
end

@testset "A daily-mean parent brackets the run with its samples" begin
    # GLORYSDaily samples sit at noon, so a run starting at midnight needs the day before
    dates = (DateTime(2018, 1, 29), DateTime(2018, 2, 5))
    @test bracketing_dates(GLORYSDaily(), :temperature, dates) == DateTime(2018, 1, 28):Day(1):DateTime(2018, 2, 5)
    @test bracketing_dates(GLORYSDaily(), :temperature, [first(dates)]) == [DateTime(2018, 1, 28), DateTime(2018, 1, 29)]
end
