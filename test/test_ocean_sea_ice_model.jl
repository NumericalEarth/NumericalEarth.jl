include("runtests_setup.jl")

using CUDA
using Oceananigans.OrthogonalSphericalShellGrids
using Oceananigans.Grids: znode
using ClimaSeaIce.SeaIceDynamics
using ClimaSeaIce.SeaIceThermodynamics: melting_temperature
using ClimaSeaIce.Rheologies

@inline kernel_melting_temperature(i, j, k, grid, liquidus, S) =
    @inbounds melting_temperature(liquidus, S[i, j, k], znode(i, j, k, grid, Center(), Center(), Center()))

@testset "Time stepping test" begin
    for arch in test_architectures
        A = typeof(arch)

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

        #####
        ##### Coupled ocean-sea ice and prescribed atmosphere
        #####

        initial_state = MetadataSet(:temperature, :salinity; dataset=SyntheticOcean(), date=DateTime(2000, 1, 1))

        ocean = ocean_simulation(grid; free_surface)

        sea_ice  = sea_ice_simulation(grid, ocean; advection=WENO(order=7))
        liquidus = sea_ice.model.phase_transitions.liquidus

        # Set the ocean temperature and salinity; the coupled model starts the ocean above freezing
        set!(ocean.model, initial_state)
        atmosphere = synthetic_prescribed_atmosphere(arch)
        radiation = synthetic_prescribed_radiation(arch)
        coupled_model = EarthSystemModel((; atmosphere, radiation, sea_ice, ocean))

        # Test that ocean temperatures are above freezing
        T = on_architecture(CPU(), ocean.model.tracers.T)
        S = on_architecture(CPU(), ocean.model.tracers.S)

        Tm = KernelFunctionOperation{Center, Center, Center}(kernel_melting_temperature, grid, liquidus, S)
        @test all(T .≥ Tm)

        # Fluxes are computed when the model is constructed; we test that we can time step with sea ice.
        @test begin
            time_step!(coupled_model, 1)
            true
        end

        @info "Testing ocean and sea ice with land on $A..."
        land = synthetic_prescribed_land(arch)

        @test begin
            ocean_with_land = ocean_simulation(grid; free_surface)
            set!(ocean_with_land.model, initial_state)
            sea_ice_with_land = sea_ice_simulation(grid, ocean_with_land; advection=WENO(order=7))

            coupled_model = EarthSystemModel((; atmosphere, land, radiation, sea_ice = sea_ice_with_land, ocean = ocean_with_land))
            @test haskey(coupled_model.exchange.values.land, :runoff)
            time_step!(coupled_model, 1)
            true
        end
    end
end

@testset "The ice's stress on the ocean follows the ice" begin
    for arch in test_architectures
        grid  = LatitudeLongitudeGrid(arch; size = (8, 8, 2), longitude = (0, 8), latitude = (70, 78), z = (-100, 0))
        ocean = ocean_simulation(grid; momentum_advection = nothing, tracer_advection = nothing, closure = nothing, warn = false)
        set!(ocean.model; T = -1, S = 34)

        sea_ice = sea_ice_simulation(grid, ocean)
        set!(sea_ice.model, h = 1, ℵ = 1)
        coupled_model = EarthSystemModel((; sea_ice, ocean))

        # The ocean is at rest: the ice drags it once the ice moves.
        set!(sea_ice.model.velocities.u, 0.1)
        update_state!(coupled_model)
        @test any(Array(interior(coupled_model.boundaries.ocean.sea_ice.x_ice_stress)) .!= 0)
    end
end
