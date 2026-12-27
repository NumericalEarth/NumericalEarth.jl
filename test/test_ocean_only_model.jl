include("runtests_setup.jl")

using CUDA
using Oceananigans.OrthogonalSphericalShellGrids

@testset "OceanOnly Time stepping test" begin
    for arch in test_architectures

        A = typeof(arch)

        λ★, φ★ = 35.1, 50.1

        grid = RectilinearGrid(arch, size = 200, x = λ★, y = φ★,
                                z = (-400, 0), topology = (Flat, Flat, Bounded))

        ocean = ocean_simulation(grid)
        data = Int[]
        pushdata(sim) = push!(data, iteration(sim))
        add_callback!(ocean, pushdata)
        atmosphere = synthetic_prescribed_atmosphere(arch; radiation = true)
        coupled_model = EarthSystemModel((; atmosphere, ocean))
        Δt = 60
        for n = 1:3
            time_step!(coupled_model, Δt)
        end
        @test data == [0, 1, 2, 3]

        # TODO: do the same for a SeaIceSimulation, and eventually prognostic Atmos

        #####
        ##### Ocean and prescribed atmosphere
        #####

        grid = TripolarGrid(arch;
                            size = (50, 50, 10),
                            halo = (7, 7, 7),
                            z = (-5000, 0))

        bottom_height = synthetic_bottom_height(grid;
                                                minimum_depth = 10,
                                                interpolation_passes = 5,
                                                major_basins = 1)

        grid = ImmersedBoundaryGrid(grid, GridFittedBottom(bottom_height); active_cells_map=true)

        free_surface = SplitExplicitFreeSurface(grid; substeps=20)
        ocean = ocean_simulation(grid; free_surface)

        @test NumericalEarth.Oceans.get_radiative_forcing(ocean) isa NumericalEarth.Oceans.TwoColorRadiation

        atmosphere = synthetic_prescribed_atmosphere(arch; radiation = true)

        # Fluxes are computed when the model is constructed, so we just test that this works.
        @test begin
            coupled_model = EarthSystemModel((; atmosphere, ocean))
            time_step!(coupled_model, 1)
            true
        end

        @info "Testing an ocean without atmospheric pressure on $A..."
        ocean_without_pressure = ocean_simulation(grid; free_surface, atmospheric_pressure=false)
        @test isnothing(NumericalEarth.Oceans.forcing_barotropic_potential(ocean_without_pressure))

        @test begin
            coupled_model = EarthSystemModel((; atmosphere, ocean = ocean_without_pressure))
            time_step!(coupled_model, 1)
            true
        end

        #####
        ##### Ocean with prescribed atmosphere and rivers
        #####

        @info "Testing an ocean with PrescribedRivers on $A..."
        rivers = synthetic_prescribed_rivers(arch)

        @test begin
            ocean_with_rivers = ocean_simulation(grid; free_surface)
            coupled_model = EarthSystemModel((; atmosphere, rivers, ocean = ocean_with_rivers))

            @test haskey(coupled_model.exchanger.values.rivers, :runoff)
            @test coupled_model.components.rivers.freshwater_flux === rivers.freshwater_flux

            time_step!(coupled_model, 1)
            true
        end
    end
end

@testset "ocean_simulation merges partial boundary conditions with defaults" begin
    for arch in test_architectures
        A = typeof(arch)
        @info "Testing ocean_simulation partial boundary conditions on $A..."

        grid = LatitudeLongitudeGrid(arch;
                                     size = (20, 16, 4),
                                     longitude = (5, 25),
                                     latitude = (67, 75),
                                     z = (-1000, 0),
                                     halo = (7, 7, 7))

        T_lateral_bcs = FieldBoundaryConditions(east = ValueBoundaryCondition(2),
                                                west = ValueBoundaryCondition(4))
        u_lateral_bcs = FieldBoundaryConditions(east = NormalFlowBoundaryCondition(0.1))

        reference = ocean_simulation(grid)
        ocean = ocean_simulation(grid; boundary_conditions = (u = u_lateral_bcs, T = T_lateral_bcs))

        T_bcs = ocean.model.tracers.T.boundary_conditions
        u_bcs = ocean.model.velocities.u.boundary_conditions

        # The user-prescribed lateral sides survive...
        @test T_bcs.east.condition == 2
        @test T_bcs.west.condition == 4
        @test u_bcs.east.condition == 0.1

        # ... and the default top fluxes (read by the coupling), bottom drag, and
        # immersed drag survive alongside them.
        reference_T_bcs = reference.model.tracers.T.boundary_conditions
        reference_u_bcs = reference.model.velocities.u.boundary_conditions

        @test typeof(T_bcs.top) == typeof(reference_T_bcs.top)
        @test typeof(u_bcs.top) == typeof(reference_u_bcs.top)
        @test typeof(u_bcs.bottom) == typeof(reference_u_bcs.bottom)
        @test typeof(u_bcs.immersed) == typeof(reference_u_bcs.immersed)
    end
end

@testset "ocean_simulation default Δt on an immersed rectilinear grid" begin
    for arch in test_architectures
        A = typeof(arch)
        @info "Testing ocean_simulation default Δt on an immersed RectilinearGrid on $A..."

        underlying_grid = RectilinearGrid(arch; size = (8, 8, 8), halo = (7, 7, 7), x = (0, 8e3), y = (0, 8e3), z = (-100, 0),
                                          topology = (Bounded, Bounded, Bounded))
        grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(-80))

        ocean = ocean_simulation(grid; coriolis = nothing)
        @test ocean.Δt == NumericalEarth.Oceans.estimate_maximum_Δt(underlying_grid)
    end
end

@testset "reset! an ocean-only EarthSystemModel" begin
    for arch in test_architectures
        grid = RectilinearGrid(arch; size=(4, 4, 2), x=(0, 1), y=(0, 1), z=(-1, 0))
        ocean = ocean_simulation(grid; momentum_advection=nothing, tracer_advection=nothing, closure=nothing)
        coupled_model = EarthSystemModel((; ocean))
        @test NumericalEarth.Oceans.frazil(ocean) isa Frazil

        time_step!(coupled_model, 60)
        @test coupled_model.clock.time == 60

        Oceananigans.TimeSteppers.reset!(coupled_model)
        @test coupled_model.clock.time == 0
        @test coupled_model.clock.iteration == 0
        @test ocean.model.clock.time == 0
        @test ocean.model.clock.iteration == 0
    end
end
