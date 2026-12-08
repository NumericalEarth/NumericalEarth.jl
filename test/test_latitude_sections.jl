include("runtests_setup.jl")

using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Grids: φnode, peripheral_node, FaceFolded
using Oceananigans.Operators: Axᶠᶜᶜ, Ayᶜᶠᶜ
using NumericalEarth.Diagnostics: LatitudeSections, OverturningTransport, DepthCoordinate, PotentialDensityCoordinate,
                                  ZonalAverage
using SeawaterPolynomials: TEOS10EquationOfState
using Oceananigans.Units: minutes
using JLD2: jldopen

# Volume fluxes through the faces, zero through walls (as in the diagnostic)
@inline x_volume_flux(i, j, k, grid, u) = ifelse(peripheral_node(i, j, k, grid, Face(), Center(), Center()), 0, @inbounds u[i, j, k] * Axᶠᶜᶜ(i, j, k, grid))
@inline y_volume_flux(i, j, k, grid, v) = ifelse(peripheral_node(i, j, k, grid, Center(), Face(), Center()), 0, @inbounds v[i, j, k] * Ayᶜᶠᶜ(i, j, k, grid))

function volume_fluxes_on_cpu(model)
    grid = model.grid
    U = Field(KernelFunctionOperation{Face, Center, Center}(x_volume_flux, grid, model.velocities.u))
    V = Field(KernelFunctionOperation{Center, Face, Center}(y_volume_flux, grid, model.velocities.v))
    compute!(U); compute!(V)
    fill_halo_regions!((U, V))
    return on_architecture(CPU(), U), on_architecture(CPU(), V)
end

function test_model(grid)
    model = HydrostaticFreeSurfaceModel(grid; tracers = (:T, :S),
                                        buoyancy = SeawaterBuoyancy(equation_of_state = TEOS10EquationOfState()))
    set!(model, u = (λ, φ, z) -> 0.1 * sind(3λ) * cosd(2φ) + 0.01 * z / 1000,
                v = (λ, φ, z) -> 0.1 * cosd(5λ) * sind(4φ) - 0.02 * z / 1000,
                T = (λ, φ, z) -> 2 + 20 * cosd(φ) * exp(z / 500),
                S = (λ, φ, z) -> 34.5 + 0.5 * sind(λ))
    fill_halo_regions!(model.velocities)
    return model
end

for arch in test_architectures
    A = typeof(arch)

    @testset "LatitudeSections on a latitude-longitude grid on $A" begin
        grid = LatitudeLongitudeGrid(arch; size = (36, 16, 3), longitude = (0, 360), latitude = (-80, 80), z = (-1000, 0))
        model = test_model(grid)
        sections = LatitudeSections(grid; latitudes = -60:20:60)

        # Every latitude lies between two rows, so each section is one full row of y-faces
        @test length(sections.i) == 7 * 36
        @test summary(sections) == "LatitudeSections at 7 latitudes from -60.0 to 60.0 with 252 crossing faces"

        transport = Array(OverturningTransport(model, sections)(model))
        @test size(transport) == (7, 3)

        _, V = volume_fluxes_on_cpu(model)
        for (n, φ) in enumerate(sections.latitudes)
            j = findfirst(j -> φnode(1, j, 1, grid, Center(), Center(), Center()) > φ, 1:16)   # the y-face south of row j
            for k in 1:3
                @test transport[n, k] ≈ sum(V[i, j, k] for i in 1:36)
            end
        end

        # A basin mask that covers every column changes nothing, and an empty one removes every face
        everywhere = LatitudeSections(grid; latitudes = -60:20:60, basin = trues(36, 16))
        @test Array(OverturningTransport(model, everywhere)(model)) ≈ transport
        nowhere = LatitudeSections(grid; latitudes = -60:20:60, basin = falses(36, 16))
        @test length(nowhere.i) == 0

        # Zonal averages of a field that depends on depth only are the level depths
        c = CenterField(grid)
        set!(c, (λ, φ, z) -> z)
        average = Array(ZonalAverage(c, sections)())
        @test size(average) == (8, 3)
        @test all(average[:, k] ≈ fill(znodes(grid, Center())[k], 8) for k in 1:3)
    end

    @testset "LatitudeSections on a tripolar grid with land on $A" begin
        underlying_grid = TripolarGrid(arch; size = (60, 40, 3), z = (-1000, 0), halo = (4, 4, 4), fold_topology = FaceFolded)
        # A continent, an island and a shallow ridge
        bottom(λ, φ) = ifelse((abs(λ - 120) < 20) & (φ > -50), 0, ifelse(φ > 70, -500, -1000))
        grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom))
        model = test_model(grid)
        latitudes = -70:2.5:85
        sections = LatitudeSections(grid; latitudes)
        transport = Array(OverturningTransport(model, sections)(model))

        # The transport across each section equals the net inflow into the cells north of it,
        # summed cell by cell, where the faces inside the region cancel.
        U, V = volume_fluxes_on_cpu(model)
        band = Array(sections.band)
        mask = Array(sections.mask)
        Nx, Ny, Nz = size(grid)
        largest = maximum(abs, transport)
        for n in eachindex(latitudes), k in 1:Nz
            inflow = 0.0
            for j in 1:Ny, i in 1:Nx
                (band[i, j] >= n && mask[i, j]) || continue
                inflow += U[i, j, k] - U[i + 1, j, k] + V[i, j, k]
                # The fold joins the top row to itself: flow through it stays inside the region
                j < Ny && (inflow -= V[i, j + 1, k])
            end
            @test isapprox(transport[n, k], inflow; atol = 1e-10 * largest)
        end

        # Sorting by density moves the transport between bins without changing its total
        density_transport = OverturningTransport(model, sections; coordinate = PotentialDensityCoordinate())
        by_density = Array(density_transport(model))
        @test size(by_density, 2) == length(PotentialDensityCoordinate().bin_edges) + 1
        @test vec(sum(by_density, dims = 2)) ≈ vec(sum(transport, dims = 2)) atol = 1e-10 * largest

        # An output writer can average the transports in time
        simulation = Simulation(model; Δt = 10minutes, stop_iteration = 4)
        filename = tempname() * ".jld2"
        simulation.output_writers[:transport] = JLD2Writer(model, (; transport = OverturningTransport(model, sections));
                                                           filename, schedule = AveragedTimeInterval(20minutes))
        run!(simulation)
        written = jldopen(file -> [file["timeseries/transport/$k"] for k in keys(file["timeseries/transport"]) if k != "serialized"], filename)
        @test all(size(w) == (length(latitudes), Nz) for w in written)
    end
end
