include("runtests_setup.jl")

using NCDatasets: NCDataset, defDim, defVar
using NumericalEarth.TPXO: TPXO10Atlas
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.BoundaryConditions: getbc, equilibrium_tide, tidal_ramp
using Oceananigans.Models.HydrostaticFreeSurfaceModels: SplitExplicitFreeSurface
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Grids: peripheral_node
using Oceananigans.Operators: ∂xᶠᶜᶜ, ∂yᶜᶠᶜ, ∂xᵣᶠᶜᶠ, ∂yᵣᶜᶠᶠ
using Oceananigans.Units: days

# A TPXO-like atlas, in its own layout and units, of uniform depth `H` with a uniform elevation `η̂`, eastward transport
# `Û` in phase with it, and northward transport `V̂` a quarter period ahead, for every constituent of `harmonics`.
function write_uniform_atlas(dir, harmonics; H = 500, η̂ = 0.3, Û = 20, V̂ = 10, longitude = (5, 20), latitude = (25, 35))
    λᶠ = collect(longitude[1]:0.25:(longitude[2] - 0.25))
    φᶠ = collect(latitude[1]:0.25:(latitude[2] - 0.25))

    function write_atlas(path, values)
        NCDataset(path, "c") do atlas
            defDim(atlas, "nx", length(λᶠ))
            defDim(atlas, "ny", length(φᶠ))
            for (name, value) in pairs(values)
                defVar(atlas, string(name), Int32, ("ny", "nx"))[:, :] .= round(Int32, value)
            end
        end
    end

    NCDataset(joinpath(dir, "grid_tpxo10atlas_v2.nc"), "c") do atlas
        defDim(atlas, "nx", length(λᶠ))
        defDim(atlas, "ny", length(φᶠ))
        defVar(atlas, "lon_u", Float64, ("nx",))[:] = λᶠ
        defVar(atlas, "lat_v", Float64, ("ny",))[:] = φᶠ
        defVar(atlas, "hz", Float32, ("ny", "nx"))[:, :] .= H
    end

    for constituent in lowercase.(string.(harmonics.constituents))
        write_atlas(joinpath(dir, "h_$(constituent)_tpxo10_atlas_30_v2.nc"), (hRe = 1e3η̂, hIm = 0))
        write_atlas(joinpath(dir, "u_$(constituent)_tpxo10_atlas_30_v2.nc"), (uRe = 1e4Û, uIm = 0, vRe = 0, vIm = 1e4V̂))
    end

    return dir
end

function tides_test_parent(arch)
    grid = LatitudeLongitudeGrid(arch; size = (12, 12, 6),
                                 longitude = (10, 14), latitude = (28, 32), z = (-1000, 0),
                                 topology = (Bounded, Bounded, Bounded))

    parent_ocean = PrescribedOcean(grid, [0.0, 10days])
    set!(parent_ocean; T = 15, S = 35, u = 0.1, v = 0.05, η = 0.2)

    return parent_ocean
end

tides_test_child_grid(arch) = LatitudeLongitudeGrid(arch; size = (20, 20, 6), halo = (7, 7, 7),
                                                    longitude = (11, 13), latitude = (29, 31), z = (-1000, 0),
                                                    topology = (Bounded, Bounded, Bounded))

@testset "Boundary tides add to the parent's Flather exterior on $(arch)" for arch in test_architectures
    harmonics = earth_tidal_harmonics(DateTime(2019, 4, 1); constituents = (:M2, :K1))
    H, η̂, Û, V̂ = 500, 0.3, 20, 10
    dir = write_uniform_atlas(mktempdir(), harmonics; H, η̂, Û, V̂)

    nested(tides) = nested_ocean_model(tides_test_parent(arch), tides_test_child_grid(arch); tides,
                                       parent_includes_inverse_barometer = true)

    tidal = nested(BoundaryTides(harmonics, TPXO10Atlas(); dir))
    unscaled = nested(BoundaryTides(harmonics, TPXO10Atlas(); scale_transport_to_depth = false, dir))
    tideless = nested(nothing)

    grid = on_architecture(CPU(), tidal.child.model.grid)
    Nx, Ny, Nz = size(grid)
    depth_ratio = grid.Lz / H
    t = 5000.0

    arguments = @. harmonics.frequencies * t + harmonics.phases
    in_phase = sum(@. harmonics.nodal_factors * cos(arguments))
    quadrature = -sum(@. harmonics.nodal_factors * sin(arguments))

    exterior(model, U, side, s) = getbc(on_architecture(CPU(), getproperty(getproperty(model.child.model.free_surface.barotropic_velocities, U).boundary_conditions, side).condition),
                                        s, 1, grid, (; time = t))

    normal_velocity(model, u, side, s, k) = getbc(on_architecture(CPU(), getproperty(getproperty(model.child.model.velocities, u).boundary_conditions, side).condition),
                                                  s, k, grid, (; time = t))

    for (U, u, side, N, transport) in ((:U, :u, :west, Ny, Û * in_phase), (:U, :u, :east, Ny, Û * in_phase),
                                       (:V, :v, :south, Nx, V̂ * quadrature), (:V, :v, :north, Nx, V̂ * quadrature))
        with_tide = [exterior(tidal, U, side, s) for s in 1:N]
        without_scaling = [exterior(unscaled, U, side, s) for s in 1:N]
        without_tide = [exterior(tideless, U, side, s) for s in 1:N]
        @test all(@. isapprox(first(with_tide) - first(without_tide), depth_ratio * transport; rtol = 1e-6))
        @test all(@. isapprox(first(without_scaling) - first(without_tide), transport; rtol = 1e-6))
        @test all(@. isapprox(last(with_tide) - last(without_tide), η̂ * in_phase; rtol = 1e-6))

        for k in (1, Nz)
            tidal_velocity = [normal_velocity(tidal, u, side, s, k) - normal_velocity(tideless, u, side, s, k) for s in 1:N]
            @test all(@. isapprox(tidal_velocity, transport / H; rtol = 1e-6))
        end
    end

    for _ in 1:3
        time_step!(tidal, 600)
    end

    @test all(isfinite, Array(interior(tidal.child.model.free_surface.displacement)))
end

@inline forcing_difference(i, j, k, grid, F, Fᵒ, clock, fields, fieldsᵒ) =
    F(i, j, k, grid, clock, fields) - Fᵒ(i, j, k, grid, clock, fieldsᵒ)

@inline x_equilibrium_pull(i, j, k, grid, clock, harmonics, g) =
    g * ∂xᶠᶜᶜ(i, j, k, grid, equilibrium_tide, clock, harmonics) * tidal_ramp(harmonics, clock.time)

@inline y_equilibrium_pull(i, j, k, grid, clock, harmonics, g) =
    g * ∂yᶜᶠᶜ(i, j, k, grid, equilibrium_tide, clock, harmonics) * tidal_ramp(harmonics, clock.time)

@testset "Boundary tides force the child with the equilibrium tide on $(arch)" for arch in test_architectures
    harmonics = earth_tidal_harmonics(DateTime(2019, 4, 1); constituents = (:M2, :K1))
    dir = write_uniform_atlas(mktempdir(), harmonics)
    g = 9.7

    function nested(tides)
        model = nested_ocean_model(tides_test_parent(arch), tides_test_child_grid(arch); tides,
                                   parent_includes_inverse_barometer = true,
                                   free_surface = SplitExplicitFreeSurface(; substeps = 10, gravitational_acceleration = g))
        model.child.model.clock.time = 5000
        return model.child.model
    end

    tidal = nested(BoundaryTides(harmonics, TPXO10Atlas(); dir))
    boundary_only = nested(BoundaryTides(harmonics, TPXO10Atlas(); equilibrium = false, dir))
    grid = tidal.grid

    for (name, loc, pull) in ((:u, (Face, Center, Center), x_equilibrium_pull),
                              (:v, (Center, Face, Center), y_equilibrium_pull))
        F, Fᵒ = getproperty(tidal.forcing, name), getproperty(boundary_only.forcing, name)
        added = Field(KernelFunctionOperation{loc...}(forcing_difference, grid, F, Fᵒ, tidal.clock,
                                                      Oceananigans.fields(tidal), Oceananigans.fields(boundary_only)))
        expected = Field(KernelFunctionOperation{loc...}(pull, grid, tidal.clock, harmonics, g))
        added, expected = Array(interior(added)), Array(interior(expected))
        @test maximum(abs, expected) > 0
        @test isapprox(added, expected; rtol = 1e-10)
    end
end

@inline x_self_attraction_pull(i, j, k, grid, fields, βg) =
    ifelse(peripheral_node(i, j, k, grid, Face(), Center(), Center()), 0, βg * ∂xᵣᶠᶜᶠ(i, j, grid.Nz + 1, grid, fields.η))

@inline y_self_attraction_pull(i, j, k, grid, fields, βg) =
    ifelse(peripheral_node(i, j, k, grid, Center(), Face(), Center()), 0, βg * ∂yᵣᶜᶠᶠ(i, j, grid.Nz + 1, grid, fields.η))

@testset "Boundary tides with self-attraction and loading weaken the free-surface pull on $(arch)" for arch in test_architectures
    harmonics = earth_tidal_harmonics(DateTime(2019, 4, 1); constituents = (:M2, :K1))
    dir = write_uniform_atlas(mktempdir(), harmonics)
    g, β = 9.7, 0.1

    function nested(tides)
        model = nested_ocean_model(tides_test_parent(arch), tides_test_child_grid(arch); tides,
                                   parent_includes_inverse_barometer = true,
                                   free_surface = SplitExplicitFreeSurface(; substeps = 60, gravitational_acceleration = g))
        η = model.child.model.free_surface.displacement
        set!(η, (λ, φ, z) -> 0.2 * sind(40λ) * cosd(30φ))
        fill_halo_regions!(η, model.child.model.clock, Oceananigans.fields(model.child.model))
        return model
    end

    loaded = nested(BoundaryTides(harmonics, TPXO10Atlas(); self_attraction_and_loading = β, dir))
    unloaded = nested(BoundaryTides(harmonics, TPXO10Atlas(); dir))
    child, childᵒ = loaded.child.model, unloaded.child.model
    grid, η = child.grid, child.free_surface.displacement

    for (name, loc, pull) in ((:u, (Face, Center, Center), x_self_attraction_pull),
                              (:v, (Center, Face, Center), y_self_attraction_pull))
        F, Fᵒ = getproperty(child.forcing, name), getproperty(childᵒ.forcing, name)
        added = Field(KernelFunctionOperation{loc...}(forcing_difference, grid, F, Fᵒ, child.clock,
                                                      Oceananigans.fields(child), Oceananigans.fields(childᵒ)))
        expected = Field(KernelFunctionOperation{loc...}(pull, grid, (; η), β * g))
        added, expected = Array(interior(added)), Array(interior(expected))
        @test maximum(abs, expected) > 0
        @test isapprox(added, expected; rtol = 1e-10)
    end

    for _ in 1:3
        time_step!(loaded, 600)
    end

    @test all(isfinite, Array(interior(child.free_surface.displacement)))
end
