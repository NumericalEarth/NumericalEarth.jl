include("runtests_setup.jl")

using Oceananigans.MultiRegion: ConformalCubedSphereGrid
using Oceananigans.Utils: getregion
using NumericalEarth.EarthSystemModels: EarthSystemModel, ocean_surface_temperature, ocean_surface_salinity,
                                        allocate_interface_fluxes!, interpolate_state!, update_net_fluxes!, adopt_clock
using NumericalEarth.EarthSystemModels.InterfaceComputations: ComponentExchanger, SimilarityTheoryFluxes,
                                                              AtmosphereSurfaceFluxes, fill_momentum_flux_halos!,
                                                              interface_kernel_parameters, validate_zero_plane_displacement,
                                                              kernel_radiation_properties, net_fluxes
using NumericalEarth.Oceans: ocean_simulation, Frazil
using NumericalEarth.SeaIces: fill_sea_ice_halos!
using NumericalEarth.Radiations: InterfaceRadiationFlux, SurfaceRadiationProperties,
                                 ocean_interface_radiation_flux, land_interface_radiation_flux,
                                 default_stefan_boltzmann_constant

mutable struct TestCustomRadiation{FT, S}
    surface_properties :: S
    stefan_boltzmann_constant :: FT
    interface_fluxes
end

@inline NumericalEarth.EarthSystemModels.InterfaceComputations.kernel_radiation_properties(r::TestCustomRadiation, exchanger = nothing) =
    (σ = r.stefan_boltzmann_constant, surface_properties = r.surface_properties)

function NumericalEarth.EarthSystemModels.InterfaceComputations.ComponentExchanger(::TestCustomRadiation, grid)
    state = (; ℐꜜˢʷ = Field{Center, Center, Nothing}(grid),
               ℐꜜˡʷ = Field{Center, Center, Nothing}(grid))
    return ComponentExchanger(state, nothing, nothing)
end

function NumericalEarth.EarthSystemModels.allocate_interface_fluxes!(r::TestCustomRadiation, exchange_grid, surfaces)
    r.interface_fluxes = NamedTuple(s => InterfaceRadiationFlux(exchange_grid) for s in surfaces)
    return nothing
end

NumericalEarth.EarthSystemModels.interpolate_state!(exchanger, grid, ::TestCustomRadiation, coupled_model) = nothing
NumericalEarth.EarthSystemModels.update_net_fluxes!(coupled_model, ::TestCustomRadiation) = nothing
NumericalEarth.EarthSystemModels.adopt_clock(r::TestCustomRadiation, clock) = r
Oceananigans.initialize!(::ComponentExchanger, grid, ::TestCustomRadiation) = nothing
Oceananigans.TimeSteppers.time_step!(::TestCustomRadiation, Δt) = nothing
Oceananigans.TimeSteppers.update_state!(::TestCustomRadiation) = nothing
Oceananigans.Simulations.reset_clock!(::TestCustomRadiation) = nothing

@testset "ConformalCubedSphereGrid ocean and custom radiation" begin
    for arch in test_architectures
        underlying = ConformalCubedSphereGrid(arch, Float64;
                                              panel_size = (8, 8, 6), z = (-1000, 0),
                                              horizontal_direction_halo = 7, z_halo = 5,
                                              non_uniform_conformal_mapping = true)
        grid = ImmersedBoundaryGrid(underlying, GridFittedBottom((λ, φ) -> φ < -75 ? 10.0 : -1000.0))

        # interface_kernel_parameters avoids unfilled cubed-sphere corner halos
        kp = interface_kernel_parameters(grid)
        @test kp == Oceananigans.Utils.KernelParameters(1:8, 1:8)

        # Panel 1 has a quarter turn on the west edge and an aligned east edge.
        stresses = AtmosphereSurfaceFluxes(grid)
        for r in 1:6
            @test getregion(stresses, r).x_momentum.data === getregion(stresses.x_momentum, r).data
        end
        set!(stresses.x_momentum, 2)
        set!(stresses.y_momentum, 3)
        fill_momentum_flux_halos!(grid, stresses)
        ρτˣ = on_architecture(CPU(), getregion(stresses.x_momentum, 1).data)
        ρτʸ = on_architecture(CPU(), getregion(stresses.y_momentum, 1).data)
        Nx = size(grid, 1)
        @test (ρτˣ[0, 1, 1], ρτʸ[0, 1, 1]) == (3, -2)
        @test (ρτˣ[Nx+1, 1, 1], ρτʸ[Nx+1, 1, 1]) == (2, 3)

        @testset "Ice scalars and velocity across a rotated seam" begin
            ℵ = Field{Center, Center, Nothing}(grid)
            h = Field{Center, Center, Nothing}(grid)
            u = Field{Face, Center, Nothing}(grid)
            v = Field{Center, Face, Nothing}(grid)
            set!(ℵ, 0.8)
            set!(h, 1.5)
            set!(u, 0.1)
            set!(v, 0.2)

            fill_sea_ice_halos!((; ℵ, h, u, v), Oceananigans.TimeSteppers.Clock(grid))
            west = map((ℵ, h, u, v)) do field
                data = on_architecture(CPU(), getregion(field, 1).data)
                data[0, 2, 1]
            end
            @test west == (0.8, 1.5, 0.2, -0.1)
        end

        # validate_zero_plane_displacement handles MultiRegionField
        z1 = Field{Center, Center, Nothing}(grid)
        set!(z1, 10.0)
        fluxes = SimilarityTheoryFluxes(Float64)
        @test validate_zero_plane_displacement(fluxes, z1) === nothing

        displacement = similar(z1)
        set!(displacement, 1.0)
        fluxes = SimilarityTheoryFluxes(Float64; zero_plane_displacement = displacement)
        @test validate_zero_plane_displacement(fluxes, z1) === nothing
        set!(getregion(displacement, 6), 11.0)
        @test_throws ArgumentError validate_zero_plane_displacement(fluxes, z1)

        if NumericalEarth.Oceans.regional_imex_fluxes
            # ocean_simulation with default cubed-sphere SplitExplicitFreeSurface (extend_halos=false) and Frazil
            ocean = ocean_simulation(grid; Δt = 60.0, frazil = Frazil(Float64), warn = false)
            set!(ocean.model, T = (λ, φ, z) -> max(-1.5, 10 * cosd(φ)^2), S = 35.0)

            @test NumericalEarth.Oceans.default_free_surface(grid) isa SplitExplicitFreeSurface{false}
            @test Oceananigans.Grids.halo_size(ocean.model.free_surface.displacement.grid) == Oceananigans.Grids.halo_size(grid)
            @test length(ocean_surface_temperature(ocean)) == 6
            @test length(ocean_surface_salinity(ocean)) == 6

            nf = net_fluxes(ocean)
            @test nf.T isa Field
            @test nf.u isa Field
            @test nf.v isa Field

            # Step ocean + Frazil callback on cubed sphere
            time_step!(ocean)
            for r in 1:6
                @test all(isfinite, Array(interior(getregion(ocean.model.tracers.T, r))))
                @test all(isfinite, Array(interior(getregion(ocean.model.velocities.u, r))))
                @test all(isfinite, Array(interior(getregion(ocean.model.velocities.v, r))))
            end
        else
            @test_throws "regional IMEX boundary fluxes" ocean_simulation(grid; Δt = 60.0, warn = false)
        end

        # Custom radiation carrying interface_fluxes works for both ocean and land lookup
        surf_props = (; ocean = SurfaceRadiationProperties(0.06, 0.97),
                        land  = SurfaceRadiationProperties(0.2, 0.95))
        rad = TestCustomRadiation(surf_props, default_stefan_boltzmann_constant, nothing)
        @test ocean_interface_radiation_flux(rad) == InterfaceRadiationFlux(nothing, nothing, nothing)
        @test land_interface_radiation_flux(rad) == InterfaceRadiationFlux(nothing, nothing, nothing)

        allocate_interface_fluxes!(rad, grid, (:ocean, :land))
        @test ocean_interface_radiation_flux(rad) === rad.interface_fluxes.ocean
        @test land_interface_radiation_flux(rad) === rad.interface_fluxes.land
    end
end
