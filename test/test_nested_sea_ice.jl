include("runtests_setup.jl")

using NumericalEarth.SeaIces: boundary_ice_velocity
using Oceananigans.BoundaryConditions: fill_halo_regions!, getbc, NormalFlow, TracerReservoir, Value
using Oceananigans.Units: days, minutes
using ClimaSeaIce: IncrementalRemapping

function nested_sea_ice_test_ocean(arch)
    parent_grid = LatitudeLongitudeGrid(arch; size = (12, 12, 6),
                                        longitude = (-2, 2), latitude = (28, 32), z = (-1000, 0),
                                        topology = (Bounded, Bounded, Bounded))

    parent_ocean = PrescribedOcean(parent_grid, [0.0, 10days])
    set!(parent_ocean; T = 15, S = 35, u = 0.1, v = -0.05, η = 0)

    grid = LatitudeLongitudeGrid(arch; size = (20, 20, 6), halo = (7, 7, 7),
                                 longitude = (-1, 1), latitude = (29, 31), z = (-1000, 0),
                                 topology = (Open, Open, Bounded))

    return Simulation(nested_ocean_model(parent_ocean, grid); Δt = 10minutes)
end

# The parent ice varies along both directions, so that a boundary read at the wrong index shows.
function nested_sea_ice_test_parent(grid)
    times = [0.0, 10days]
    series() = FieldTimeSeries{Center, Center, Nothing}(grid, times)
    h, ℵ, u, v = series(), series(), series(), series()

    for n in eachindex(times)
        set!(h[n], (λ, φ) -> 1 + (λ + 1) / 4 + (φ - 29) / 8 + n / 10)
        set!(ℵ[n], (λ, φ) -> φ > 30.5 ? NaN : 0.9)
        set!(u[n], 0.2)
        set!(v[n], -0.1)
    end

    return (; h, ℵ, u, v)
end

@testset "set_parent_sea_ice! makes the parent's thickness and concentration consistent on $(arch)" for arch in test_architectures
    ocean = nested_sea_ice_test_ocean(arch)
    grid = ocean.model.child.model.grid
    parent_ice = nested_sea_ice_test_parent(grid)

    # Negative thickness, thickness without concentration, concentration above one, and missing concentration
    set!(parent_ice.h[1], (λ, φ) -> λ < -0.5 ? -0.1 : 1)
    set!(parent_ice.ℵ[1], (λ, φ) -> φ < 29.5 ? 0 : φ < 30 ? 1.2 : φ < 30.5 ? 0.5 : NaN)
    sea_ice = sea_ice_simulation(grid, ocean)
    set_parent_sea_ice!(sea_ice, parent_ice)

    h = Array(interior(sea_ice.model.ice_thickness))
    ℵ = Array(interior(sea_ice.model.ice_concentration))
    @test all(h .≥ 0)
    @test all(0 .≤ ℵ .≤ 1)
    @test (h .> 0) == (ℵ .> 0)
    @test any(h .> 0)
end

@testset "boundary_ice_velocity: parent ice enters, ice leaves, is not pulled in, and follows the interior without parent ice" begin
    # inward = 1: a west or south side
    @test boundary_ice_velocity(0.2, 0.9, 0.0, 0.05, 1) == 0.2     # parent inflow faster than the interior
    @test boundary_ice_velocity(0.2, 0.9, 0.0, 0.0, 1) == 0.2      # parent inflow into an ice-free boundary cell
    @test boundary_ice_velocity(0.2, 0.9, 0.0, 0.3, 1) == 0.3      # interior faster: no divergence on the boundary row
    @test boundary_ice_velocity(-0.2, 0.9, 0.0, 0.05, 1) == 0.0    # parent outflow, interior inward: clamp
    @test boundary_ice_velocity(-0.2, 0.9, 0.0, -0.05, 1) == -0.05 # parent outflow, interior outward: pass through
    @test boundary_ice_velocity(0.0, 0.9, -0.3, 0.05, 1) == 0.0    # free drift: the ocean decides the direction
    @test boundary_ice_velocity(0.0, 0.9, 0.3, 0.0, 1) == 0.3
    @test boundary_ice_velocity(0.2, NaN, 0.0, -0.05, 1) == -0.05  # no parent ice
    @test boundary_ice_velocity(0.2, 0.0, 0.0, -0.05, 1) == -0.05

    # inward = -1: an east or north side
    @test boundary_ice_velocity(-0.2, 0.9, 0.0, -0.05, -1) == -0.2
    @test boundary_ice_velocity(-0.2, 0.9, 0.0, 0.0, -1) == -0.2
    @test boundary_ice_velocity(-0.2, 0.9, 0.0, -0.3, -1) == -0.3
    @test boundary_ice_velocity(0.2, 0.9, 0.0, -0.05, -1) == 0.0
    @test boundary_ice_velocity(0.2, 0.9, 0.0, 0.05, -1) == 0.05
end

@testset "nested_sea_ice_boundary_conditions: the ice opens where the ocean does on $(arch)" for arch in test_architectures
    ocean = nested_sea_ice_test_ocean(arch)
    grid = ocean.model.child.model.grid
    parent_ice = nested_sea_ice_test_parent(grid)

    bcs = nested_sea_ice_boundary_conditions(ocean, parent_ice)

    # The thickness and concentration relax toward the parent, and inflowing ice carries no snow
    for side in (:west, :east, :south, :north)
        for name in (:h, :ℵ, :hs)
            bc = getproperty(bcs[name], side)
            @test bc.classification isa Value
            @test bc.classification.scheme isa TracerReservoir
        end
        @test getproperty(bcs.hs, side).condition == 0
    end

    @test bcs.u.west.classification isa NormalFlow
    @test bcs.u.east.classification isa NormalFlow
    @test bcs.v.south.classification isa NormalFlow
    @test bcs.v.north.classification isa NormalFlow

    # Each boundary reads the parent at its own row or column; open water is no ice
    cpu_grid = on_architecture(CPU(), grid)
    h = on_architecture(CPU(), parent_ice.h)
    ℵ = on_architecture(CPU(), parent_ice.ℵ)
    Nx, Ny, _ = size(grid)
    west_thickness = on_architecture(CPU(), bcs.h.west.condition)
    north_thickness = on_architecture(CPU(), bcs.h.north.condition)
    east_concentration = on_architecture(CPU(), bcs.ℵ.east.condition)

    @test [getbc(west_thickness, j, 1, cpu_grid, nothing, nothing) for j in 1:Ny] ≈ [h[1, j, 1, 1] for j in 1:Ny]
    @test [getbc(north_thickness, i, 1, cpu_grid, nothing, nothing) for i in 1:Nx] ≈ [h[i, Ny, 1, 1] for i in 1:Nx]
    @test [getbc(east_concentration, j, 1, cpu_grid, nothing, nothing) for j in 1:Ny] == [isnan(ℵ[Nx, j, 1, 1]) ? 0.0 : 0.9 for j in 1:Ny]
    @test getbc(west_thickness, Ny + 5, 1, cpu_grid, nothing, nothing) == getbc(west_thickness, Ny, 1, cpu_grid, nothing, nothing)
end

@testset "nested sea ice: a plain value condition puts the parent on the boundary face on $(arch)" for arch in test_architectures
    ocean = nested_sea_ice_test_ocean(arch)
    grid = ocean.model.child.model.grid
    parent_ice = nested_sea_ice_test_parent(grid)

    bcs = nested_sea_ice_boundary_conditions(ocean, parent_ice; tracer_scheme = nothing)
    sea_ice = sea_ice_simulation(grid, ocean; boundary_conditions = bcs)
    set_parent_sea_ice!(sea_ice, parent_ice)
    fill_halo_regions!(sea_ice.model.ice_thickness, sea_ice.model.clock, fields(sea_ice.model))

    Nx, Ny, _ = size(grid)
    thickness = on_architecture(CPU(), sea_ice.model.ice_thickness)
    parent_thickness = on_architecture(CPU(), parent_ice.h[1])
    face_value(i₀, i₁, j) = (thickness[i₀, j, 1] + thickness[i₁, j, 1]) / 2

    @test [face_value(0, 1, j) for j in 1:Ny] ≈ [parent_thickness[1, j, 1] for j in 1:Ny]
    @test [face_value(Nx, Nx + 1, j) for j in 1:Ny] ≈ [parent_thickness[Nx, j, 1] for j in 1:Ny]
end

@testset "nested_sea_ice_simulation starts from the parent and steps with the ocean on $(arch)" for arch in test_architectures
    ocean = nested_sea_ice_test_ocean(arch)
    grid = ocean.model.child.model.grid
    parent_ice = nested_sea_ice_test_parent(grid)

    sea_ice = nested_sea_ice_simulation(ocean, parent_ice)
    manual = sea_ice_simulation(grid, ocean; boundary_conditions = nested_sea_ice_boundary_conditions(ocean, parent_ice))
    set_parent_sea_ice!(manual, parent_ice)

    @test Array(interior(sea_ice.model.ice_thickness)) == Array(interior(manual.model.ice_thickness))
    @test Array(interior(sea_ice.model.ice_concentration)) == Array(interior(manual.model.ice_concentration))

    coupled = OceanSeaIceModel(ocean, sea_ice)
    for _ in 1:3
        time_step!(coupled, 10minutes)
    end

    @test all(isfinite, Array(interior(sea_ice.model.ice_thickness)))
    @test all(isfinite, Array(interior(sea_ice.model.velocities.u)))
    @test all(isfinite, Array(interior(ocean.model.child.model.velocities.u)))
end

@testset "nested sea ice: parent ice flows into an ice-free boundary row on $(arch)" for arch in test_architectures
    ocean = nested_sea_ice_test_ocean(arch)
    grid = ocean.model.child.model.grid
    parent_ice = nested_sea_ice_test_parent(grid)

    sea_ice = nested_sea_ice_simulation(ocean, parent_ice; Δt = 10minutes, advection = IncrementalRemapping())
    set!(sea_ice.model, h = 0, ℵ = 0)

    coupled = OceanSeaIceModel(ocean, sea_ice)
    for _ in 1:3
        time_step!(coupled, 10minutes)
    end

    # The parent ice drifts east (u = 0.2) through the west side, where it covers the southern rows.
    # The thickness import there needs CliMA/ClimaSeaIce.jl#222, so only the velocity is checked
    u = Array(interior(sea_ice.model.velocities.u, 1, :, 1))
    Ny = size(grid, 2)
    @test all(>(0), u[1:Ny÷2])
end
