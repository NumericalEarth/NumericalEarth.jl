include("runtests_setup.jl")

using Breeze
using Breeze.Microphysics: DCMIP2016KesslerMicrophysics
using Breeze.Thermodynamics: TetensFormula
using Breeze.TerrainFollowingDiscretization: TerrainFollowingVerticalDiscretization, LinearDecay, materialize_terrain!
using NumericalEarth
using NumericalEarth.EarthSystemModels: surface_state
using NumericalEarth.NestedModels: NestedModel
using Oceananigans
using Oceananigans.Units
using Oceananigans.TimeSteppers: time_step!, update_state!
using Test

NumericalEarthBreezeExt = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
@test !isnothing(NumericalEarthBreezeExt)

# The surfaces lie on the atmosphere's grid, so the exchange grid is the atmosphere's and every field compares cell by
# cell at the surface level.
surface_level(field) = Array(interior(field))[:, :, 1]

function breeze_grid(arch; topology = (Periodic, Flat, Bounded))
    return RectilinearGrid(arch; topology,
                           size = (16, 16), halo = (5, 5),
                           x = (-10kilometers, 10kilometers),
                           z = (0, 10kilometers))
end

# Breeze over a slab ocean
function build_test_model(arch; closure = nothing)
    grid = breeze_grid(arch)
    θ₀ = 285

    atmosphere = atmosphere_simulation(grid; potential_temperature=θ₀, closure)
    set!(atmosphere.model, θ=atmosphere.model.dynamics.reference_state.surface_potential_temperature, u=1)

    ocean = SlabOcean(grid, depth=50, density=1025, heat_capacity=4000)
    set!(ocean, T=θ₀)

    return EarthSystemModel((; atmosphere, ocean))
end

# Breeze over a slab land with a warm surface and a nonzero near-surface wind, so the similarity theory produces a
# nonzero surface stress.
function build_land_test_model(arch; land_grid = breeze_grid(arch))
    grid = breeze_grid(arch)
    θ₀ = 285

    atmosphere = atmosphere_simulation(grid; potential_temperature=θ₀)
    set!(atmosphere.model, θ=atmosphere.model.dynamics.reference_state.surface_potential_temperature, u=5)

    land = SlabLand(land_grid)
    set!(land; T=θ₀ + 5)

    return EarthSystemModel((; atmosphere, land))
end

# Breeze over a SlabLand and a PrescribedOcean on its grid; the land covers what the ocean leaves.
function build_partition_test_model(arch; ocean_fraction, ocean_times=nothing, sea_surface_temperatures=nothing,
                                    ocean_grid = breeze_grid(arch))
    grid = breeze_grid(arch)
    θ₀ = 285

    atmosphere = atmosphere_simulation(grid; potential_temperature=θ₀)
    set!(atmosphere.model, θ=atmosphere.model.dynamics.reference_state.surface_potential_temperature, u=5)

    land = SlabLand(grid)
    set!(land; T=θ₀ + 5)

    area_fraction = Field{Center, Center, Nothing}(ocean_grid)
    set!(area_fraction, ocean_fraction)

    if isnothing(ocean_times)
        ocean = PrescribedOcean(ocean_grid; area_fraction)
        set!(ocean, T=θ₀ - 5)
    else
        ocean = PrescribedOcean(ocean_grid, ocean_times; area_fraction)
        for (n, T) in enumerate(sea_surface_temperatures)
            interior(ocean.sea_surface_temperature[n]) .= T
        end
    end

    return EarthSystemModel((; atmosphere, land, ocean))
end

# A nested Breeze child (inert prescribed parent) inside a Simulation over a SlabLand.
function build_nested_land_test_model(arch;
                                      microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium()),
                                      thermodynamic_constants = ThermodynamicConstants())
    grid = breeze_grid(arch)
    θ₀ = 285

    child = atmosphere_model(grid; potential_temperature=θ₀, microphysics, thermodynamic_constants)
    set!(child, θ=child.dynamics.reference_state.surface_potential_temperature, u=5)

    parent_grid = RectilinearGrid(arch,
                                  size = (8, 8),
                                  x = (-10kilometers, 10kilometers),
                                  z = (0, 10kilometers),
                                  topology = (Periodic, Flat, Bounded))

    parent = PrescribedAtmosphere(parent_grid, [0.0, 1days])
    atmosphere = Simulation(NestedModel(parent, child); Δt=10)

    land = SlabLand(grid)
    set!(land; T=θ₀ + 5)

    return EarthSystemModel((; atmosphere, land))
end

@testset "Breeze over an ocean" begin
    for arch in test_architectures
        A = typeof(arch)

        @testset "atmosphere_simulation on $A" begin
            atmos = atmosphere_simulation(breeze_grid(arch))
            @test atmos isa Simulation
            @test atmos.model isa Breeze.AtmosphereModel
        end

        @testset "atmosphere_model forwards formulation on $A" begin
            grid = RectilinearGrid(arch,
                                   size = (8, 8), halo = (5, 5),
                                   x = (-10kilometers, 10kilometers),
                                   z = (0, 10kilometers),
                                   topology = (Periodic, Flat, Bounded))

            default = atmosphere_model(grid)
            chosen = atmosphere_model(grid; formulation = Breeze.LiquidIcePotentialTemperatureFormulation())
            @test chosen.formulation isa Breeze.LiquidIcePotentialTemperatureFormulation
            @test typeof(chosen.formulation) == typeof(default.formulation)
            @test_throws Exception atmosphere_model(grid; formulation = :NotAFormulation)
        end

        @testset "Construction on $A" begin
            model = build_test_model(arch)

            @test model.components.ocean isa SlabOcean
            @test model.components.atmosphere isa Simulation
            @test model.components.atmosphere.model isa Breeze.AtmosphereModel
            @test model.architecture isa typeof(arch)
        end

        @testset "Diffusion time scale forwards to the atmosphere on $A" begin
            model = build_test_model(arch; closure = SmagorinskyLilly())
            atmosphere = model.components.atmosphere.model
            @test Oceananigans.Diagnostics.cell_diffusion_timescale(model) ==
                  Oceananigans.Diagnostics.cell_diffusion_timescale(atmosphere)

            # The wizard calls `cell_diffusion_timescale(model)` once `diffusive_cfl` is finite
            simulation = Simulation(model, Δt=10, stop_iteration=1)
            conjure_time_step_wizard!(simulation; cfl=0.5, diffusive_cfl=0.5, max_Δt=10)
            run!(simulation)
            @test simulation.model.clock.iteration == 1
        end

        @testset "Time stepping on $A" begin
            model = build_test_model(arch)
            SST_before = Array(interior(model.components.ocean.temperature))
            run!(Simulation(model, Δt=1, stop_iteration=10))
            SST_after = Array(interior(model.components.ocean.temperature))
            @test model.clock.iteration == 10
            @test !any(isnan, SST_after)
            @test SST_after != SST_before
        end

        @testset "SST responds to fluxes on $A" begin
            model = build_test_model(arch)
            run!(Simulation(model, Δt=1, stop_iteration=50))
            sensible_heat = Array(interior(model.interfaces.atmosphere_ocean.state.sensible_heat))
            @test !any(isnan, sensible_heat)
            @test maximum(abs, sensible_heat) > 0
        end

        @testset "Bottom stress stays finite on a bounded grid on $A" begin
            # The face-centered bottom stress averages the halo column into the first interior face, so a halo NaN
            # would surface here at i = 1 (#754).
            grid = breeze_grid(arch; topology = (Bounded, Flat, Bounded))
            θ₀ = 285
            atmosphere = atmosphere_simulation(grid; potential_temperature=θ₀)
            set!(atmosphere.model, θ=atmosphere.model.dynamics.reference_state.surface_potential_temperature, u=1)

            ocean = PrescribedOcean(grid)
            set!(ocean, T=θ₀ + 1)
            model = EarthSystemModel((; atmosphere, ocean))

            for _ in 1:3
                time_step!(model, 1)
            end

            ρu_bottom = model.components.atmosphere.model.momentum.ρu.boundary_conditions.bottom.condition
            @test all(isfinite, Array(interior(ρu_bottom)))
        end
    end
end

@testset "Breeze over a land: surface stress feedback" begin
    for arch in test_architectures
        A = typeof(arch)

        @testset "Similarity-theory stress reaches the atmosphere bottom BC on $A" begin
            model = build_land_test_model(arch)
            update_state!(model)

            atmos = model.components.atmosphere.model
            fluxes = model.interfaces.atmosphere_land.state

            ρu_bc = atmos.momentum.ρu.boundary_conditions.bottom.condition

            # The bottom-flux BC fields receive the land surface stress, interpolated onto the face-located ρu, so
            # each interior face equals the mean of its two adjacent centers.
            τx = surface_level(fluxes.x_wind_stress)
            @test surface_level(ρu_bc)[2:end, :] ≈ (τx[1:end-1, :] .+ τx[2:end, :]) ./ 2
            @test maximum(abs, interior(ρu_bc)) > 0
        end

        @testset "Cloud condensate is excluded from the interface specific humidity on $A" begin
            model = build_land_test_model(arch)
            atmosphere = model.components.atmosphere.model

            # At 280 K, qᵗ = 0.02 produces cloud liquid under the default warm-phase saturation adjustment. The
            # surface solver must receive vapor only.
            set!(atmosphere; T = 280, qᵗ = 0.02)
            update_state!(model)

            qᵛ = surface_level(specific_humidity(atmosphere))
            qˡ = surface_level(atmosphere.microphysical_fields.qˡ)
            q_interface = surface_level(model.exchanger.values.atmosphere.specific_humidity)

            @test minimum(qˡ) > 0
            @test q_interface ≈ qᵛ
        end

        @testset "A land on its own grid of the atmosphere's columns couples as on the atmosphere's grid on $A" begin
            columns = RectilinearGrid(arch; size = 16, halo = 5, x = (-10kilometers, 10kilometers),
                                      topology = (Periodic, Flat, Flat))
            on_its_own_grid        = build_land_test_model(arch; land_grid = columns)
            on_the_atmosphere_grid = build_land_test_model(arch)
            for _ in 1:3
                time_step!(on_its_own_grid, 1)
                time_step!(on_the_atmosphere_grid, 1)
            end

            @test surface_level(on_its_own_grid.components.land.temperature) ==
                  surface_level(on_the_atmosphere_grid.components.land.temperature)
            @test interior(on_its_own_grid.components.atmosphere.model.temperature) ==
                  interior(on_the_atmosphere_grid.components.atmosphere.model.temperature)
        end
    end
end

@testset "Surface partition blends land and ocean" begin
    for arch in test_architectures
        A = typeof(arch)

        @testset "Atmosphere fluxes are the sums of the area-weighted surface fluxes on $A" begin
            ## West half land, east half ocean, with a fractional strip across the middle.
            ℵᵒᶜ(x) = clamp(1/2 + x / 10kilometers, 0, 1)
            model = build_partition_test_model(arch; ocean_fraction=ℵᵒᶜ)
            update_state!(model)

            fractions = surface_level(model.exchanger.values.ocean.area_fraction)
            @test minimum(fractions) == 0 && maximum(fractions) == 1
            @test any(f -> 0 < f < 1, fractions)

            al = model.interfaces.atmosphere_land.state
            ao = model.interfaces.atmosphere_ocean.state
            breeze = model.components.atmosphere.model

            Jᴱ  = Breeze.AtmosphereModels.thermodynamic_density(breeze.formulation).boundary_conditions.bottom.condition.condition
            Jᵛ  = breeze.moisture_density.boundary_conditions.bottom.condition
            ρτˣ = breeze.momentum.ρu.boundary_conditions.bottom.condition

            ## The interfaces' fluxes are per unit area of the cell: each weighted by the share its surface covers.
            @test surface_level(Jᴱ) ≈ surface_level(ao.sensible_heat) .+ surface_level(al.sensible_heat)
            @test surface_level(Jᵛ) ≈ surface_level(ao.water_vapor) .+ surface_level(al.water_vapor)
            @test all(surface_level(ao.sensible_heat)[fractions .== 0] .== 0)
            @test all(surface_level(al.sensible_heat)[fractions .== 1] .== 0)

            ## Stresses are summed at centers, then interpolated to the face-located ρu.
            τ = surface_level(ao.x_wind_stress) .+ surface_level(al.x_wind_stress)
            ρu = surface_level(ρτˣ)
            @test ρu[2:end, :] ≈ (τ[1:end-1, :] .+ τ[2:end, :]) ./ 2
            @test maximum(abs, ρu) > 0
        end

        @testset "An ocean on its own grid of the atmosphere's columns partitions as on the atmosphere's grid on $A" begin
            ℵᵒᶜ(x, z...) = clamp(1/2 + x / 10kilometers, 0, 1)
            columns = RectilinearGrid(arch; size = 16, halo = 5, x = (-10kilometers, 10kilometers),
                                      topology = (Periodic, Flat, Flat))
            on_its_own_grid        = build_partition_test_model(arch; ocean_fraction = ℵᵒᶜ, ocean_grid = columns)
            on_the_atmosphere_grid = build_partition_test_model(arch; ocean_fraction = ℵᵒᶜ)
            for _ in 1:3
                time_step!(on_its_own_grid, 1)
                time_step!(on_the_atmosphere_grid, 1)
            end

            @test surface_level(on_its_own_grid.components.land.temperature) ==
                  surface_level(on_the_atmosphere_grid.components.land.temperature)
            @test interior(on_its_own_grid.components.atmosphere.model.temperature) ==
                  interior(on_the_atmosphere_grid.components.atmosphere.model.temperature)
        end

        @testset "A prescribed ocean follows its time series on $A" begin
            ## Two snapshots 100 s apart; the presented temperature tracks the ocean clock linearly between them.
            model = build_partition_test_model(arch; ocean_fraction=1,
                                               ocean_times = [0, 100],
                                               sea_surface_temperatures = (280, 290))
            ocean = model.components.ocean

            for (t, Tₑ) in ((0, 280), (25, 282.5), (50, 285), (100, 290))
                ocean.clock.time = t
                update_state!(model)
                T = Field(model.exchanger.values.ocean.temperature)
                compute!(T)
                @test all(≈(Tₑ), Array(interior(T)))
            end

            ## A single-time series is the degenerate case of the same path: bracketing indices coincide, so the one
            ## snapshot holds for every clock value.
            constant = build_partition_test_model(arch; ocean_fraction=1)
            for t in (0, 50, 1000)
                constant.components.ocean.clock.time = t
                update_state!(constant)
                T = Field(constant.exchanger.values.ocean.temperature)
                compute!(T)
                @test all(≈(280), Array(interior(T)))
            end
        end
    end
end

@testset "Breeze over a land with a nested atmosphere" begin
    for arch in test_architectures
        A = typeof(arch)

        @testset "Simulation(NestedModel) couples like its child on $A" begin
            model = build_nested_land_test_model(arch)

            @test model isa EarthSystemModel
            @test model.components.atmosphere isa Simulation
            @test model.components.atmosphere.model isa NestedModel

            update_state!(model)

            child = model.components.atmosphere.model.child
            ρu_bc = child.momentum.ρu.boundary_conditions.bottom.condition

            # The land surface stress reaches the nested child's bottom BC, interpolated onto the face-located ρu.
            τx = surface_level(model.interfaces.atmosphere_land.state.x_wind_stress)
            @test surface_level(ρu_bc)[2:end, :] ≈ (τx[1:end-1, :] .+ τx[2:end, :]) ./ 2
            @test maximum(abs, interior(ρu_bc)) > 0
        end

        @testset "Coupled step keeps parent and child clocks synchronized on $A" begin
            model = build_nested_land_test_model(arch)
            time_step!(model, 1)

            nest = model.components.atmosphere.model
            @test nest.child.clock.time ≈ 1
            @test nest.parent.clock.time ≈ nest.child.clock.time
            @test model.components.land.clock.time ≈ nest.child.clock.time
        end

        @testset "Child rain reaches the land bucket on $A" begin
            # Kessler requires Tetens saturation constants (Breeze.jl#858).
            model = build_nested_land_test_model(arch;
                microphysics = DCMIP2016KesslerMicrophysics(),
                thermodynamic_constants = ThermodynamicConstants(saturation_vapor_pressure = TetensFormula(liquid_temperature_offset = 36)))
            child = model.components.atmosphere.model.child
            land  = model.components.land
            set!(child.microphysical_fields.ρqʳ, 1e-3)
            time_step!(model, 1)

            # The land's next step applies the precipitation and evaporation of the coupling point after this one.
            rain = surface_level(model.exchanger.values.atmosphere.rainfall)
            @test maximum(rain) > 0
            precipitation = surface_level(land.fluxes.precipitation)
            evaporation   = surface_level(land.fluxes.evaporation)
            @test all(precipitation .>= rain)
            water_before = surface_level(land.water_storage)
            time_step!(model, 1)
            @test surface_level(land.water_storage) ≈ water_before .+ precipitation .- evaporation

            dry = build_nested_land_test_model(arch)
            update_state!(dry)
            @test all(iszero, surface_level(dry.exchanger.values.atmosphere.rainfall))
        end
    end
end

#####
##### Surface-layer reference height: per-column and GPU-safe (issue #379)
#####

@testset "state2dindex accessor" begin
    IC = NumericalEarth.EarthSystemModels.InterfaceComputations
    @test IC.state2dindex(3.0, 1, 1) === 3.0            # scalar broadcasts to every column
    @test IC.state2dindex(600, 5, 2) === 600            # Int (boundary-layer-height fallback)
    f = CenterField(RectilinearGrid(CPU(), size = (3, 3, 1), extent = (1, 1, 1)))
    set!(f, (x, y, z) -> 10x + y)
    @test IC.state2dindex(f, 2, 3) == f[2, 3, 1]        # field read at column (i, j)
end

@testset "surface_layer_height on a stretched vertical grid (issue #379)" begin
    for arch in test_architectures
        A = typeof(arch)

        @testset "builds + steps without host scalar indexing on $A" begin
            Nz = 24
            zfaces(k) = 10000 * (1 - cos(π/2 * (k - 1) / Nz))   # near-surface refinement
            grid = RectilinearGrid(arch, size = (8, 8, Nz), halo = (5, 5, 5),
                                   x = (-10kilometers, 10kilometers),
                                   y = (-10kilometers, 10kilometers),
                                   z = zfaces, topology = (Periodic, Periodic, Bounded))

            θ₀ = 285
            atmosphere = atmosphere_simulation(grid; potential_temperature = θ₀)
            set!(atmosphere.model, θ = θ₀, u = 5)   # uniform background θ; the u = 5 shear drives a nonzero surface stress

            land = SlabLand(grid)
            set!(land; T = θ₀ + 5)

            model = EarthSystemModel((; atmosphere, land))

            # The reference height is ½·Δz(1) in every column.
            slh = Field(surface_state(atmosphere).surface_layer_height)
            compute!(slh)
            z1 = @allowscalar Oceananigans.zspacing(1, 1, 1, grid, Center(), Center(), Center()) / 2
            @test all(≈(z1), Array(interior(slh)))

            update_state!(model)
            fluxes = model.interfaces.atmosphere_land.state
            @test !any(isnan, Array(interior(fluxes.friction_velocity)))
            @test maximum(abs, interior(fluxes.x_wind_stress)) > 0
        end
    end
end

@testset "surface_layer_height on a terrain-following grid" begin
    for arch in test_architectures
        A = typeof(arch)

        @testset "per-column reference height varies over terrain on $A" begin
            Nx, Nz = 24, 16
            Lx, Lz = 40kilometers, 5000.0
            zfaces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length = Nz + 1));
                                                            formulation = LinearDecay())
            grid = RectilinearGrid(arch; size = (Nx, Nz), halo = (5, 5),
                                   x = (-Lx/2, Lx/2), z = zfaces,
                                   topology = (Periodic, Flat, Bounded))
            h₀, a = 800.0, 4000.0
            materialize_terrain!(grid, x -> h₀ * exp(-x^2 / a^2))

            θ₀ = 285
            atmosphere = atmosphere_simulation(grid; potential_temperature = θ₀)
            set!(atmosphere.model, θ = θ₀, u = 5)   # uniform background θ; the u = 5 shear drives a nonzero surface stress

            land = SlabLand(grid)
            set!(land; T = θ₀ + 5)

            model = EarthSystemModel((; atmosphere, land))

            # Terrain makes the first-cell height vary per column, each column equal to ½·Δz(i, 1).
            slh = Field(surface_state(atmosphere).surface_layer_height)
            compute!(slh)
            slh_h = Array(interior(slh))[:]
            z_expected = @allowscalar [Oceananigans.zspacing(i, 1, 1, grid, Center(), Center(), Center()) / 2 for i in 1:Nx]
            @test slh_h ≈ z_expected
            @test maximum(slh_h) - minimum(slh_h) > 0     # genuinely varies over the hill

            update_state!(model)
            @test !any(isnan, Array(interior(model.interfaces.atmosphere_land.state.friction_velocity)))
        end
    end
end

@testset "Interface stresses at periodic u/v faces (3D Breeze + PrescribedOcean)" begin
    for arch in test_architectures
        A = typeof(arch)
        @testset "net stress equals periodic face average on $A" begin
            Nx, Ny, L = 8, 6, 800
            grid = RectilinearGrid(arch; size = (Nx, Ny, 10), halo = (5, 5, 5), x = (0, L), y = (0, L), z = (0, 1000),
                                   topology = (Periodic, Periodic, Bounded))
            atmosphere = atmosphere_simulation(grid; dynamics = AnelasticDynamics(ReferenceState(grid)))
            # Non-divergent winds that the anelastic projection keeps, over an SST varying in x and y
            set!(atmosphere.model; θ = 290, u = (x, y, z) -> 8 + 2cos(2π * y / L), v = (x, y, z) -> 3sin(2π * x / L))
            ocean = PrescribedOcean(grid)
            set!(ocean, T = (x, y, z) -> 292 + cos(2π * x / L) + sin(2π * y / L))
            model = EarthSystemModel((; atmosphere, ocean))

            # The coupled model's first coupling point wrote the atmosphere's bottom stresses.
            fluxes = model.interfaces.atmosphere_ocean.state
            ρτˣ = surface_level(atmosphere.model.momentum.ρu.boundary_conditions.bottom.condition)
            ρτʸ = surface_level(atmosphere.model.momentum.ρv.boundary_conditions.bottom.condition)
            τˣ = surface_level(fluxes.x_wind_stress)
            τʸ = surface_level(fluxes.y_wind_stress)

            # Stresses averaged onto the u/v faces west and south of each cell, wrapping periodically
            @test ρτˣ ≈ (circshift(τˣ, (1, 0)) .+ τˣ) ./ 2
            @test ρτʸ ≈ (circshift(τʸ, (0, 1)) .+ τʸ) ./ 2

            # And a few coupled steps stay finite
            time_step!(model, 0.5)
            time_step!(model, 0.5)
            @test all(isfinite, atmosphere.model.momentum.ρu)
        end
    end
end

# `base_pressure` is the datum at z = 0, which `reference_state` reduces to each column's surface.
@testset "Cold start agrees with its own reference on a raised domain" begin
    for arch in test_architectures
        A = typeof(arch)

        @testset "on $A" begin
            p₀ = 101325
            grid = RectilinearGrid(arch; size = (8, 20), halo = (5, 5),
                                   x = (0, 10kilometers), z = (2kilometers, 6kilometers),
                                   topology = (Periodic, Flat, Bounded))

            model = atmosphere_model(grid; base_pressure = p₀)

            p  = Array(interior(model.dynamics.pressure))
            pᵣ = Array(interior(model.dynamics.reference_state.pressure))

            @test all(p .≈ pᵣ)

            # Both anchored at the datum would also agree, so pin that the reference really is reduced to the domain
            # bottom: 2 km of hydrostatic descent is ~22 kPa.
            @test maximum(p[:, :, 1]) < 0.9 * p₀
        end
    end
end
