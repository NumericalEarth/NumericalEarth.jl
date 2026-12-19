include("runtests_setup.jl")

using Glob
using MPI

function run_mpi_script(filename, script; nranks=4)
    script_path = joinpath(@__DIR__, filename)
    write(script_path, script)

    try
        run(`$(mpiexec()) -n $(nranks) $(Base.julia_cmd()) -O0 $(script_path)`)
    finally
        rm(script_path, force=true)
    end

    return nothing
end

function distributed_ecco_download_script()
    return raw"""
    include("runtests_setup.jl")

    using MPI
    MPI.Init()

    using CFTime
    using Dates
    using NumericalEarth.DataWrangling: metadata_path
    using Oceananigans.DistributedComputations

    @testset "Distributed ECCO download" begin
        dates = DateTimeProlepticGregorian(1992, 1, 1) : Month(1) : DateTimeProlepticGregorian(1994, 4, 1)
        metadata = Metadata(:u_velocity; dataset=ECCO4Monthly(), dates)
        download(metadata)

        @root for metadatum in metadata
            @test isfile(metadata_path(metadatum))
        end
    end

    MPI.Barrier(MPI.COMM_WORLD)
    MPI.Finalize()
    """
end

function distributed_bathymetry_interpolation_script()
    return raw"""
    include("runtests_setup.jl")

    using MPI
    MPI.Init()

    using Oceananigans.DistributedComputations

    @testset "Distributed Bathymetry interpolation" begin
        metadata = Metadatum(:bottom_height; dataset = SyntheticBathymetry())

        global_grid = LatitudeLongitudeGrid(CPU();
                                            size = (40, 40, 1),
                                            longitude = (0, 100),
                                            latitude = (0, 20),
                                            z = (0, 1))

        interpolation_passes = 4
        global_height = regrid_bathymetry(global_grid, metadata; interpolation_passes, cache = false)

        arch_x  = Distributed(CPU(), partition=Partition(4, 1))
        arch_y  = Distributed(CPU(), partition=Partition(1, 4))
        arch_xy = Distributed(CPU(), partition=Partition(2, 2))

        for arch in (arch_x, arch_y, arch_xy)
            local_grid = LatitudeLongitudeGrid(arch;
                                               size = (40, 40, 1),
                                               longitude = (0, 100),
                                               latitude = (0, 20),
                                               z = (0, 1))

            local_height = regrid_bathymetry(local_grid, metadata; interpolation_passes, cache = false)

            Nx, Ny, _ = size(local_grid)
            rx, ry, _ = arch.local_index
            irange = (rx - 1) * Nx + 1 : rx * Nx
            jrange = (ry - 1) * Ny + 1 : ry * Ny

            begin
                @test interior(global_height, irange, jrange, 1) == interior(local_height, :, :, 1)
            end
        end
    end

    MPI.Barrier(MPI.COMM_WORLD)
    MPI.Finalize()
    """
end

function distributed_grids_script()
    return raw"""
    include("runtests_setup.jl")

    using MPI
    MPI.Init()

    using NumericalEarth.DataWrangling.ORCA: ORCAOne
    using Oceananigans.DistributedComputations
    using Oceananigans.DistributedComputations: all_reduce, concatenate_local_sizes, local_size
    using Oceananigans.Grids: Sides, Closed
    using Oceananigans.Operators: Azᶜᶜᶜ
    using NumericalEarth.Lands: build_flux_routing
    using NumericalEarth.Oceans: river_mouth_vertical_diffusivity
    using Oceananigans.BoundaryConditions: regularize_boundary_condition, LeftBoundary
    using Oceananigans.Grids: topology

    # The window of the serial grid held by this rank
    function rank_window(arch, global_size, local_size_)
        sizes = local_size(arch, global_size)
        rx, ry, _ = arch.local_index
        istart = 1 + sum(concatenate_local_sizes(sizes, arch, 1)[1:rx-1])
        jstart = 1 + sum(concatenate_local_sizes(sizes, arch, 2)[1:ry-1])
        return istart:istart+local_size_[1]-1, jstart:jstart+local_size_[2]-1
    end

    # Each rank's metrics are its window of the serial grid
    @testset "Distributed ORCAGrid" begin
        orca(arch) = ORCAGrid(arch; dataset = ORCAOne(), Nz = 5, z = (-5000, 0), with_bathymetry = false)

        global_grid = orca(CPU())

        for partition in (Partition(1, 4), Partition(2, 2))
            arch = Distributed(CPU(); partition)
            local_grid = orca(arch)
            irange, jrange = rank_window(arch, size(global_grid), size(local_grid))

            for metric in (:λᶜᶜᵃ, :φᶜᶜᵃ, :Δxᶜᶜᵃ, :Δyᶜᶜᵃ, :Azᶜᶜᵃ)
                local_metric  = getproperty(local_grid, metric)[1:length(irange), 1:length(jrange)]
                global_metric = getproperty(global_grid, metric)[irange, jrange]
                @test local_metric == global_metric
            end
        end
    end

    # Each rank's bottom height, basins removed, is its window of the serial one
    @testset "Distributed ORCAGrid bathymetry" begin
        orca(arch) = ORCAGrid(arch; dataset = ORCAOne(), Nz = 5, z = (-5000, 0), major_basins = 1)

        global_grid = orca(CPU())

        for partition in (Partition(1, 4), Partition(2, 2))
            arch = Distributed(CPU(); partition)
            local_grid = orca(arch)
            irange, jrange = rank_window(arch, size(global_grid), size(local_grid))

            local_bottom  = local_grid.immersed_boundary.bottom_height[1:length(irange), 1:length(jrange), 1]
            global_bottom = global_grid.immersed_boundary.bottom_height[irange, jrange, 1]
            @test local_bottom == global_bottom
        end
    end

    # Every rank regularizes the west boundary condition, but only the westmost ranks keep it, so a source
    # spanning only the child's west edge must not be checked against the other ranks' local edges.
    @testset "Distributed interpolated boundary source bracket" begin
        loc = (Center(), Center(), Center())

        for (longitude, valid) in (((-101, -99), true), ((-99, -97), false))
            source_grid = LatitudeLongitudeGrid(CPU(); size = (8, 8, 4), longitude, latitude = (29, 41), z = (0, 1),
                                                topology = (Bounded, Bounded, Bounded))
            source = NumericalEarth.NestedModels.Interpolated(CenterField(source_grid))

            for partition in (Partition(4, 1), Partition(2, 2))
                grid = LatitudeLongitudeGrid(Distributed(CPU(); partition); size = (20, 20, 4), longitude = (-100, -90),
                                             latitude = (30, 40), z = (0, 1), topology = (Bounded, Bounded, Bounded))
                west_rank = topology(grid, 1) <: Sides{Closed}

                if valid || !west_rank
                    @test regularize_boundary_condition(source, grid, loc, 1, LeftBoundary) isa NumericalEarth.NestedModels.Interpolated
                else
                    @test_throws ArgumentError regularize_boundary_condition(source, grid, loc, 1, LeftBoundary)
                end
            end
        end
    end

    # Every mouth is routed by exactly one rank, so the ranks together deposit the serial total
    @testset "Distributed river routing" begin
        function coastal_grid(arch)
            underlying = LatitudeLongitudeGrid(arch; size = (20, 20, 1), longitude = (-10, 10), latitude = (-10, 10),
                                               z = (-10, 0), halo = (4, 4, 4))
            return ImmersedBoundaryGrid(underlying, GridFittedBottom((λ, φ) -> ifelse(λ < 0, -10, 10)))
        end

        # A JRA55-like per-area flux on the coastal land column of a finer source grid
        source_grid = LatitudeLongitudeGrid(CPU(); size = (40, 40), longitude = (-10, 10), latitude = (-10, 10),
                                            topology = (Bounded, Bounded, Flat))
        flux_time_series = FieldTimeSeries{Center, Center, Nothing}(source_grid, [0.0])
        coast_i = findfirst(>(0), Array(λnodes(source_grid, Center(), Center(), Center())))
        interior(flux_time_series[1])[coast_i, :, 1] .= 1:40
        source_flux = Array(interior(flux_time_series[1]))[:, :, 1]

        function deposited_mass_rate(routing, grid)
            ti, tj, offsets = Array(routing.target_i), Array(routing.target_j), Array(routing.offsets)
            oi, oj, weight = Array(routing.contribution_outlet_i), Array(routing.contribution_outlet_j), Array(routing.contribution_weight)
            return sum((weight[k] * source_flux[oi[k], oj[k]] * Azᶜᶜᶜ(ti[c], tj[c], 1, grid)
                        for c in eachindex(ti) for k in offsets[c]:offsets[c+1]-1); init = 0.0)
        end

        serial_grid = coastal_grid(CPU())
        serial_mass_rate = deposited_mass_rate(build_flux_routing(serial_grid, flux_time_series), serial_grid)
        @test serial_mass_rate ≈ sum(source_flux[coast_i, j] * Azᶜᶜᶜ(coast_i, j, 1, source_grid) for j in 1:40)

        for partition in (Partition(1, 4), Partition(2, 2))
            arch = Distributed(CPU(); partition)
            local_grid = coastal_grid(arch)
            routing = build_flux_routing(local_grid, flux_time_series)
            @test all_reduce(+, deposited_mass_rate(routing, local_grid), arch) ≈ serial_mass_rate

            river_mixing = river_mouth_vertical_diffusivity(local_grid, (; rivers = routing))
            @test count(>(0), interior(river_mixing.κ.parameters)) == length(routing.target_i)
        end
    end

    MPI.Barrier(MPI.COMM_WORLD)
    MPI.Finalize()
    """
end

function distributed_earth_system_checkpointing_script()
    return raw"""
    include("runtests_setup.jl")

    using Glob
    using MPI
    MPI.Init()

    using Oceananigans.OutputWriters: Checkpointer
    using NumericalEarth.SeaIces: sea_ice_dynamics
    using ClimaSeaIce.SeaIceDynamics: SplitExplicitSolver

    mpi_ranks = MPI.Comm_size(MPI.COMM_WORLD)

    # An x-partitioned LatitudeLongitudeGrid, and a y-partitioned immersed TripolarGrid
    # (which carries the fold and the sea ice at high latitudes). Sizes divide by mpi_ranks.
    x_arch = Distributed(CPU(), partition=Partition(mpi_ranks, 1))
    latitude_longitude_grid = LatitudeLongitudeGrid(x_arch;
                                                    size = (12 * mpi_ranks, 24, 4),
                                                    z = (-100, 0),
                                                    latitude = (-10, 10),
                                                    longitude = (0, 24),
                                                    halo = (6, 6, 6))

    y_arch = Distributed(CPU(), partition=Partition(1, mpi_ranks))
    # An immersed grid needs one more halo cell than the ocean model's (6, 6, 4)
    underlying_tripolar_grid = TripolarGrid(y_arch; size = (40, 12 * mpi_ranks, 4), z = (-100, 0), halo = (7, 7, 7))

    # Land over the two north poles (the grid singularities) and south of the southernmost latitude
    λp = underlying_tripolar_grid.conformal_mapping.first_pole_longitude
    φp = underlying_tripolar_grid.conformal_mapping.north_poles_latitude
    φm = underlying_tripolar_grid.conformal_mapping.southernmost_latitude
    near_pole(λ, φ, λ₀) = (abs(λ - λ₀) < 5) & (abs(φp - φ) < 5)
    bottom_height(λ, φ) = near_pole(λ, φ, λp) | near_pole(λ, φ, λp + 180) | (φ < φm) ? 0 : -100

    tripolar_grid = ImmersedBoundaryGrid(underlying_tripolar_grid, GridFittedBottom(bottom_height);
                                         active_cells_map = true)

    @testset "Distributed EarthSystemModel checkpointing on $name" for (name, grid, arch) in
            (("x-partitioned LatitudeLongitudeGrid", latitude_longitude_grid, x_arch),
             ("y-partitioned immersed TripolarGrid", tripolar_grid, y_arch))

        function make_coupled_model(grid, arch)
            @inline hi(λ, φ) = φ > 70 || φ < -70

            # extend_halos = false: extended halos for 30 substeps would exceed the local grid size
            free_surface = SplitExplicitFreeSurface(grid; substeps=30, extend_halos=false)
            ocean = ocean_simulation(grid; free_surface, closure=nothing)
            set!(ocean.model, T=20, S=35, u=0.01, v=-0.005)

            # The sea-ice split-explicit solver extends the halo to 2 substeps + 3 cells, which must fit in
            # the local grid (12 cells), so use 4 substeps instead of the default 150
            dynamics = sea_ice_dynamics(grid, ocean; solver=SplitExplicitSolver(grid; substeps=4))
            sea_ice = sea_ice_simulation(grid, ocean; dynamics)
            set!(sea_ice.model, h=hi, ℵ=hi)

            atmosphere = JRA55PrescribedAtmosphere(arch; time_indices_in_memory=4)

            return OceanSeaIceModel(ocean, sea_ice; atmosphere)
        end

        # Reference run: run to 3, then continue to 6.
        model = make_coupled_model(grid, arch)
        simulation = Simulation(model, Δt=60, stop_iteration=3)
        run!(simulation)

        simulation = Simulation(model, Δt=60, stop_iteration=6)
        run!(simulation)

        ref_T  = Array(interior(model.ocean.model.tracers.T))
        ref_S  = Array(interior(model.ocean.model.tracers.S))
        ref_u  = Array(interior(model.ocean.model.velocities.u))
        ref_v  = Array(interior(model.ocean.model.velocities.v))
        ref_h  = Array(interior(model.sea_ice.model.ice_thickness))
        ref_ui = Array(interior(model.sea_ice.model.velocities.u))
        ref_vi = Array(interior(model.sea_ice.model.velocities.v))
        ref_time = model.clock.time
        ref_iteration = model.clock.iteration

        # Checkpointed run: run to 3 and checkpoint.
        model = make_coupled_model(grid, arch)
        simulation = Simulation(model, Δt=60, stop_iteration=3)

        # The Checkpointer appends "_rank$r" to the prefix on distributed architectures.
        prefix = "distributed_osm_checkpointer_test_$(nameof(typeof(grid)))"
        rank_prefix = "$(prefix)_rank$(MPI.Comm_rank(MPI.COMM_WORLD))"
        simulation.output_writers[:checkpointer] = Checkpointer(simulation.model;
                                                                schedule = IterationInterval(3),
                                                                prefix = prefix)
        run!(simulation)

        @test !isempty(glob("$(rank_prefix)_iteration3*.jld2"))

        # Recreate and restore from latest checkpoint.
        model = make_coupled_model(grid, arch)
        simulation = Simulation(model, Δt=60, stop_iteration=6)
        simulation.output_writers[:checkpointer] = Checkpointer(model;
                                                                schedule = IterationInterval(3),
                                                                prefix = prefix)

        set!(simulation; checkpoint=:latest)
        @test simulation.model.clock.iteration == 3

        set!(simulation; iteration=3)
        @test simulation.model.clock.iteration == 3

        run!(simulation)

        T  = Array(interior(model.ocean.model.tracers.T))
        S  = Array(interior(model.ocean.model.tracers.S))
        u  = Array(interior(model.ocean.model.velocities.u))
        v  = Array(interior(model.ocean.model.velocities.v))
        h  = Array(interior(model.sea_ice.model.ice_thickness))
        ui = Array(interior(model.sea_ice.model.velocities.u))
        vi = Array(interior(model.sea_ice.model.velocities.v))

        # Match serial checkpointer tolerances.
        @test T ≈ ref_T rtol=1e-13
        @test S ≈ ref_S rtol=1e-13
        @test h ≈ ref_h rtol=1e-13
        @test u ≈ ref_u rtol=1e-10
        @test v ≈ ref_v rtol=1e-10
        @test ui ≈ ref_ui rtol=1e-10
        @test vi ≈ ref_vi rtol=1e-10
        @test model.clock.time == ref_time
        @test model.clock.iteration == ref_iteration

        rm.(glob("$(rank_prefix)_iteration*.jld2"), force=true)
    end

    MPI.Barrier(MPI.COMM_WORLD)
    MPI.Finalize()
    """
end

function distributed_inpainted_cache_script()
    return raw"""
    include("runtests_setup.jl")

    using MPI
    MPI.Init()

    using NumericalEarth.DataWrangling: inpainted_metadata_path, NearestNeighborInpainting
    using Oceananigans.DistributedComputations

    @testset "Distributed inpainted-data cache" begin
        # one data directory for all ranks
        dir = MPI.bcast(mktempdir(), MPI.COMM_WORLD)
        metadatum  = Metadatum(:temperature; dataset = SyntheticOcean(), dir)
        inpainting = NearestNeighborInpainting(10)
        @root download(metadatum)

        # Only rank 0 needs this field: it inpaints it and caches it without waiting for the other ranks
        MPI.Comm_rank(MPI.COMM_WORLD) == 0 && Field(metadatum; inpainting)
        @test MPI.Allreduce(1, +, MPI.COMM_WORLD) == MPI.Comm_size(MPI.COMM_WORLD)
        @test isfile(inpainted_metadata_path(metadatum))

        cached = Field(metadatum; inpainting)
        fresh  = Field(metadatum; inpainting, cache_inpainted_data = false)
        @test interior(cached) == interior(fresh)
        MPI.Barrier(MPI.COMM_WORLD)    # the directory goes when rank 0 exits
    end

    MPI.Barrier(MPI.COMM_WORLD)
    MPI.Finalize()
    """
end

function distributed_glorys_script()
    return raw"""
    include("runtests_setup.jl")

    using MPI
    MPI.Init()

    using CopernicusMarine
    using NumericalEarth.DataWrangling: BoundingBox
    using NumericalEarth.DataWrangling.GLORYS: GLORYSDaily
    using Oceananigans.DistributedComputations

    @testset "Distributed GLORYS set! matches serial" begin
        # A bbox-restricted GLORYS field, set! onto a distributed target grid, must
        # reproduce the serial result rank-by-rank: each rank's local interior equals
        # the matching window of the field assembled on a single process.
        region = BoundingBox(longitude=(200, 210), latitude=(30, 40))
        md = Metadatum(:temperature; dataset=GLORYSDaily(), region)

        # The CopernicusMarine extension already guards the subset call with `@root`.
        download(md)
        MPI.Barrier(MPI.COMM_WORLD)

        target_grid(arch) = LatitudeLongitudeGrid(arch;
                                                  size = (20, 20, 10),
                                                  longitude = (201, 209),
                                                  latitude = (31, 39),
                                                  z = (-1000, 0))

        serial = CenterField(target_grid(CPU()))
        set!(serial, md; inpainting=nothing)
        serial_interior = Array(interior(serial))

        for partition in (Partition(4, 1), Partition(1, 4), Partition(2, 2))
            arch = Distributed(CPU(); partition)
            local_field = CenterField(target_grid(arch))
            set!(local_field, md; inpainting=nothing)

            Nx, Ny, _ = size(local_field.grid)
            rx, ry, _ = arch.local_index
            irange = (rx - 1) * Nx + 1 : rx * Nx
            jrange = (ry - 1) * Ny + 1 : ry * Ny

            @test Array(interior(local_field)) ≈ serial_interior[irange, jrange, :]
        end
    end

    MPI.Barrier(MPI.COMM_WORLD)
    MPI.Finalize()
    """
end

@testset "Distributed ECCO download" begin
    run_mpi_script("distributed_ecco_download.jl", distributed_ecco_download_script())
end

@testset "Distributed Bathymetry interpolation" begin
    run_mpi_script("distributed_bathymetry_interpolation.jl", distributed_bathymetry_interpolation_script())
end

@testset "Distributed grids and river routing" begin
    run_mpi_script("distributed_grids.jl", distributed_grids_script())
end

@testset "Distributed inpainted-data cache" begin
    run_mpi_script("distributed_inpainted_cache.jl", distributed_inpainted_cache_script())
end

@testset "Distributed GLORYS set! matches serial" begin
    run_mpi_script("distributed_glorys.jl", distributed_glorys_script())
end

@testset "Distributed EarthSystemModel checkpointing" begin
    run_mpi_script("distributed_earth_system_checkpointing.jl", distributed_earth_system_checkpointing_script())
end

function distributed_coupled_interfaces_script()
    return raw"""
    include("runtests_setup.jl")

    using MPI
    MPI.Init()

    using Oceananigans.DistributedComputations
    using Oceananigans.DistributedComputations: cpu_architecture, reconstruct_global_field
    using SeawaterPolynomials.TEOS10: θ_from_Θ
    using NumericalEarth.SeaIces: sea_ice_dynamics
    using ClimaSeaIce.SeaIceDynamics: SplitExplicitSolver

    # After a coupled step, the exchanger holds the ocean's surface potential temperature over the whole interface range,
    # the rows of halo next to each rank edge included
    @testset "Distributed exchanger ocean state" begin
        for partition in (Partition(4, 1), Partition(1, 4), Partition(2, 2))
            arch = Distributed(CPU(); partition)
            grid = LatitudeLongitudeGrid(arch; size = (40, 40, 4), longitude = (0, 20), latitude = (10, 30), z = (-100, 0),
                                         halo = (7, 7, 7))

            ocean = ocean_simulation(grid; closure = nothing, Δt = 60)
            set!(ocean.model, T = (λ, φ, z) -> 20 + 5 * cosd(20λ) * cosd(20φ), S = 35)

            atmosphere = PrescribedAtmosphere(grid, [0.0, 86400.0])
            for n in 1:2
                set!(atmosphere.velocities.u[n], 10)
                set!(atmosphere.temperature[n], 290)
            end

            model = OceanOnlyModel(ocean; atmosphere, radiation = PrescribedRadiation(grid))
            time_step!(model, 60)

            T, S = ocean.model.tracers.T, ocean.model.tracers.S

            Tᵉˣ = model.interfaces.exchanger.ocean.state.T
            Nx, Ny, Nz = size(grid)
            @test all(Tᵉˣ[i, j, 1] == θ_from_Θ(max(0, S[i, j, Nz]), T[i, j, Nz]) for i in 0:Nx+1, j in 0:Ny+1)
        end
    end

    function ocean_sea_ice_model(grid; dynamics = false)
        ocean = ocean_simulation(grid; closure = nothing, Δt = 60, free_surface = SplitExplicitFreeSurface(grid; substeps = 20))
        set!(ocean.model, T = (λ, φ, z) -> -2.5 + 0.1λ, S = 34, u = 0.1)

        ice_dynamics = dynamics ? sea_ice_dynamics(grid, ocean; solver = SplitExplicitSolver(grid; substeps = 8)) : nothing
        sea_ice = sea_ice_simulation(grid, ocean; dynamics = ice_dynamics)
        patch(λ, φ) = exp(-(λ - 10)^2 - (φ - 55)^2)
        set!(sea_ice.model, h = patch, ℵ = (λ, φ) -> min(1, 1.2patch(λ, φ)))

        atmosphere_grid = LatitudeLongitudeGrid(size = (24, 14), longitude = (-1, 23), latitude = (49, 63),
                                                topology = (Bounded, Bounded, Flat))
        atmosphere = PrescribedAtmosphere(atmosphere_grid, [0.0, 86400.0])
        for n in 1:2
            set!(atmosphere.velocities.u[n], 10)
            set!(atmosphere.velocities.v[n], -5)
            set!(atmosphere.temperature[n], 253)
        end

        return OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation = PrescribedRadiation(atmosphere_grid))
    end

    ocean_sea_ice_grid(arch) = LatitudeLongitudeGrid(arch; size = (80, 80, 4), longitude = (0, 20), latitude = (50, 60),
                                                     z = (-100, 0), halo = (7, 7, 7))

    # The part of a serial field held by the rank that holds `field`
    rank_window(serial, field) = Oceananigans.DistributedComputations.partition(interior(serial),
                                                                                cpu_architecture(field.grid.architecture),
                                                                                size(interior(field)))

    # A supercooled ocean under an ice patch that crosses the rank edges
    @testset "Distributed ocean-sea ice initial fluxes" begin
        serial = ocean_sea_ice_model(ocean_sea_ice_grid(CPU()))
        τˢ = serial.interfaces.net_fluxes.ocean

        for partition in (Partition(4, 1), Partition(1, 4), Partition(2, 2))
            model = ocean_sea_ice_model(ocean_sea_ice_grid(Distributed(CPU(); partition)))
            τ = model.interfaces.net_fluxes.ocean
            @test interior(τ.u) == rank_window(τˢ.u, τ.u)
            @test interior(τ.v) == rank_window(τˢ.v, τ.v)
        end
    end

    # The ice-ocean drag coefficients on the velocity faces off the walls, with elasto-visco-plastic sea-ice dynamics
    @testset "Distributed ice-ocean drag" begin
        serial = ocean_sea_ice_model(ocean_sea_ice_grid(CPU()); dynamics = true)
        λˣˢ = interior(serial.interfaces.sea_ice_ocean_interface.fluxes.x_momentum_coefficient)
        λʸˢ = interior(serial.interfaces.sea_ice_ocean_interface.fluxes.y_momentum_coefficient)

        for partition in (Partition(4, 1), Partition(1, 4), Partition(2, 2))
            model = ocean_sea_ice_model(ocean_sea_ice_grid(Distributed(CPU(); partition)); dynamics = true)
            fluxes = model.interfaces.sea_ice_ocean_interface.fluxes
            λˣ = interior(reconstruct_global_field(fluxes.x_momentum_coefficient))
            λʸ = interior(reconstruct_global_field(fluxes.y_momentum_coefficient))
            @test λˣ[2:end-1, :, :] == λˣˢ[2:end-1, :, :]
            @test λʸ[:, 2:end-1, :] == λʸˢ[:, 2:end-1, :]
        end
    end

    MPI.Barrier(MPI.COMM_WORLD)
    MPI.Finalize()
    """
end

function distributed_field_time_series_script()
    return raw"""
    include("runtests_setup.jl")

    using MPI
    MPI.Init()

    using NumericalEarth.DataWrangling: all_dates, local_serial_grid, series_boundary_conditions, interpolate_physical!
    using Oceananigans.BoundaryConditions: fill_halo_regions!
    using Oceananigans.OutputReaders: update_field_time_series!
    using Oceananigans.Architectures: architecture
    using Oceananigans.Grids: halo_size, node, MutableVerticalDiscretization
    using Oceananigans.DistributedComputations
    using Oceananigans.DistributedComputations: all_reduce

    @testset "Dataset FieldTimeSeries advanced on one rank" begin
        arch = Distributed(CPU(), partition = Partition(4, 1))
        grid = LatitudeLongitudeGrid(arch; size = (16, 8, 4), longitude = (0, 80), latitude = (-20, 20), z = (-1000, 0))
        dates = all_dates(SyntheticOcean(), :temperature)[1:4]
        metadata = Metadata(:temperature; dataset = SyntheticOcean(), dates)
        kw = (; time_indices_in_memory = 2, cache_inpainted_data = false)

        # Mid-run, only some ranks may advance a series (eg open-boundary data on boundary ranks)
        alone = FieldTimeSeries(metadata, grid; kw...)
        @test architecture(alone.grid) isa CPU
        @test size(alone.grid) == size(grid)

        arch.local_rank == 0 && update_field_time_series!(alone, 3)
        @test all_reduce(min, arch.field_count[], arch) == all_reduce(max, arch.field_count[], arch)

        immersed_grid = ImmersedBoundaryGrid(grid, GridFittedBottom(-500))
        immersed = FieldTimeSeries(metadata, immersed_grid; kw...)
        @test immersed.grid isa ImmersedBoundaryGrid
        @test architecture(immersed.grid) isa CPU

        # The interpolated halo facing a neighbour matches what a halo exchange delivers
        together = FieldTimeSeries(metadata, grid; kw...)
        exchanged = CenterField(grid)
        interior(exchanged) .= interior(together[3])
        fill_halo_regions!(exchanged)
        Nx, Ny, Nz = size(grid)
        east_halo = (Nx+1:Nx+halo_size(grid)[1], 1:Ny, 1:Nz)

        if arch.local_rank == 0
            @test interior(alone[3]) ≈ interior(exchanged)
            @test alone[3].data[east_halo...] ≈ exchanged.data[east_halo...]
        end
    end

    @testset "Rank-local interpolation onto a mutable grid" begin
        arch = Distributed(CPU(), partition = Partition(2, 2))
        distributed_grid = LatitudeLongitudeGrid(arch; size = (16, 8, 4), halo = (3, 3, 3), longitude = (0, 80), latitude = (-20, 20),
                                                 z = MutableVerticalDiscretization((-1000, 0)))
        grid = local_serial_grid(distributed_grid)
        @test grid.z.ηⁿ === distributed_grid.z.ηⁿ

        source_grid = LatitudeLongitudeGrid(CPU(); size = (60, 40, 4), longitude = (-30, 110), latitude = (-40, 40), z = (-1000, 0))
        source = CenterField(source_grid)
        set!(source, (λ, φ, z) -> λ + 2φ)
        fill_halo_regions!(source)

        for loc in ((Face(), Center(), Center()), (Center(), Face(), Center()), (Face(), Face(), Center()))
            field = Field(loc, grid; boundary_conditions = series_boundary_conditions(grid, loc))
            interpolate_physical!(field, source)

            Nx, Ny, Nz = size(grid)
            Hx, Hy, _ = halo_size(grid)
            expected(is, js) = [node(i, j, 1, grid, loc...)[1] + 2 * node(i, j, 1, grid, loc...)[2] for i in is, j in js]

            @test field.data[1:Nx, 1:Ny, 1] ≈ expected(1:Nx, 1:Ny)

            # Halos facing a neighbour are interpolated, not exchanged
            arch.local_index[1] == 1 && @test field.data[Nx+1:Nx+Hx, 1:Ny, 1] ≈ expected(Nx+1:Nx+Hx, 1:Ny)
            arch.local_index[2] == 1 && @test field.data[1:Nx, Ny+1:Ny+Hy, 1] ≈ expected(1:Nx, Ny+1:Ny+Hy)
        end
    end

    MPI.Barrier(MPI.COMM_WORLD)
    MPI.Finalize()
    """
end

@testset "Distributed coupled interfaces match serial" begin
    run_mpi_script("distributed_coupled_interfaces.jl", distributed_coupled_interfaces_script())
end

@testset "Distributed dataset FieldTimeSeries" begin
    run_mpi_script("distributed_field_time_series.jl", distributed_field_time_series_script())
end

function distributed_nested_atmosphere_script()
    return raw"""
    include("runtests_setup.jl")

    using MPI
    MPI.Init()

    using Breeze
    using Oceananigans.DistributedComputations
    using Oceananigans: prognostic_fields
    using NumericalEarth.NestedModels: nested_atmosphere_model, blend_parent_terrain!

    # Every rank treats its seams as interior to the nested domain, so each rank's window of a partitioned
    # nested atmosphere steps exactly as the serial one.
    @testset "Distributed nested atmosphere matches serial on $(arch)" for arch in test_architectures
        ext   = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
        times = [0.0, 4.0, 8.0]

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

        strips = BoundaryPrescribedComponent(west  = parent_atmosphere((-2, 0), (34.6, 38.6), 6, 12),
                                             east  = parent_atmosphere((0, 2),  (34.6, 38.6), 6, 12),
                                             south = parent_atmosphere((-2, 2), (34.6, 36.6), 12, 6),
                                             north = parent_atmosphere((-2, 2), (36.6, 38.6), 12, 6))
        snapshot = parent_atmosphere((-2, 2), (34.6, 38.6), 12, 12, times[1:1])
        width = 3

        child_grid(child_arch) = LatitudeLongitudeGrid(child_arch; size = (24, 24, 8), longitude = (-1, 1),
                                                       latitude = (35.6, 37.6), z = (0, 16000), halo = (5, 5, 5),
                                                       topology = (Bounded, Bounded, Bounded))

        function stepped_child(child_arch)
            model = nested_atmosphere_model(strips, child_grid(child_arch); relaxation_rate = 1/30,
                                            relaxation_width = width, base_pressure = 1e5, coriolis = nothing,
                                            parent_condensates = nothing)
            prognostic = ext.child_prognostic_state(snapshot, model.exchanger)
            ext.initialize_nested_child!(model; balancer = false, prognostic)
            for _ in 1:4
                time_step!(model, 0.5)
            end
            return model.child
        end

        function blended_terrain(child_arch)
            elevation = Field{Center, Center, Nothing}(child_grid(child_arch))
            set!(elevation, 1)
            blend_parent_terrain!(elevation, Field{Center, Center, Nothing}(elevation.grid); width)
            return elevation
        end

        serial_child   = stepped_child(arch)
        serial_terrain = Array(interior(blended_terrain(arch)))

        for partition in (Partition(4, 1), Partition(1, 4), Partition(2, 2))
            distributed_arch = Distributed(arch; partition)
            child = stepped_child(distributed_arch)
            Nx, Ny, _ = size(child.grid)
            rx, ry, _ = distributed_arch.local_index

            # A face field on the last rank of a bounded direction carries the closing face
            function serial_window(serial, local_field)
                nx, ny, _ = size(local_field)
                return serial[(rx - 1) * Nx .+ (1:nx), (ry - 1) * Ny .+ (1:ny), :]
            end

            terrain = Array(interior(blended_terrain(distributed_arch)))
            @test terrain == serial_window(serial_terrain, terrain)

            # The turbulent kinetic energy ρe stays near zero, so it needs an absolute tolerance for roundoff
            for (name, field) in pairs(prognostic_fields(child))
                local_interior = Array(interior(field))
                serial = Array(interior(prognostic_fields(serial_child)[name]))
                @test local_interior ≈ serial_window(serial, local_interior) rtol = 1e-12 atol = 1e-12
            end
        end
    end

    MPI.Barrier(MPI.COMM_WORLD)
    MPI.Finalize()
    """
end

@testset "Distributed nested atmosphere matches serial" begin
    run_mpi_script("distributed_nested_atmosphere.jl", distributed_nested_atmosphere_script())
end
