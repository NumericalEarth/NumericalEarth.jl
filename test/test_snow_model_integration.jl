include("runtests_setup.jl")

using ClimaSeaIce: SeaIceModel, ConductiveFlux
using ClimaSeaIce.SeaIceThermodynamics: IceSnowConductiveFlux
using Oceananigans.Fields: ZeroField
using Oceananigans.Units: hours, days
using NumericalEarth.EarthSystemModels: surface_state, boundaries
using NumericalEarth.EarthSystemModels.InterfaceComputations: SkinTemperature, conductive_flux_balance_temperature
using NumericalEarth.SeaIces: default_snow_thermodynamics, default_ice_temperature

#####
##### Unit tests
#####

@testset "Snow model unit tests" begin
    for arch in test_architectures
        A = typeof(arch)

        grid = RectilinearGrid(arch;
                               size = (4, 4, 1),
                               extent = (1, 1, 1),
                               topology = (Periodic, Periodic, Bounded))

        @testset "sea_ice_simulation with_snow=false [$A]" begin
            sea_ice = sea_ice_simulation(grid; dynamics=nothing, snow_thermodynamics=nothing)
            @test sea_ice isa Simulation
            @test sea_ice.model isa SeaIceModel
            @test sea_ice.model.snow_thermodynamics === nothing
            @test sea_ice.model.ice_thermodynamics.internal_heat_flux isa ConductiveFlux
        end

        @testset "sea_ice_simulation with_snow=true [$A]" begin
            sea_ice = sea_ice_simulation(grid; dynamics=nothing)
            @test sea_ice isa Simulation
            @test sea_ice.model.snow_thermodynamics !== nothing
            @test sea_ice.model.snow_thickness isa Field
        end

        @testset "PhaseTransitions API [$A]" begin
            sea_ice = sea_ice_simulation(grid; dynamics=nothing)
            pt = sea_ice.model.phase_transitions
            @test pt.heat_capacity == 2100
            @test pt.density == 900
        end

        @testset "The ice presents its snow thickness [$A]" begin
            # Without snow: the snow thickness is a ZeroField
            sea_ice = sea_ice_simulation(grid; dynamics=nothing, snow_thermodynamics=nothing)
            state = surface_state(sea_ice)
            @test haskey(state, :ice_thickness)
            @test state.snow_thickness isa ZeroField

            # With snow: a Field
            sea_ice_snow = sea_ice_simulation(grid; dynamics=nothing)
            @test surface_state(sea_ice_snow).snow_thickness isa Field
        end

        @testset "default_ice_temperature dispatches on snow [$A]" begin
            sea_ice = sea_ice_simulation(grid; dynamics=nothing, snow_thermodynamics=nothing)
            st = default_ice_temperature(sea_ice.model)
            @test st isa SkinTemperature
            @test st.internal_flux isa ConductiveFlux

            sea_ice_snow = sea_ice_simulation(grid; dynamics=nothing)
            st_snow = default_ice_temperature(sea_ice_snow.model)
            @test st_snow isa SkinTemperature
            @test st_snow.internal_flux isa IceSnowConductiveFlux
        end

        @testset "The ice receives snowfall [$A]" begin
            sea_ice = sea_ice_simulation(grid; dynamics=nothing)
            @test :snowfall in boundaries(sea_ice).atmosphere
        end

        @testset "Snow insulates: warmer surface temperature [$A]" begin
            # Snow adds thermal resistance, so the surface ends up warmer after one coupled step.
            # Radiation is disabled (ε=0) so the energy balance reduces to conductive + turbulent
            # fluxes; otherwise the Stefan-Boltzmann loss swamps the snow-insulation signal.
            ocean_grid = RectilinearGrid(arch;
                                         size = (1, 1, 2),
                                         extent = (1, 1, 1),
                                         topology = (Periodic, Periodic, Bounded))

            function build_coupled(; with_snow)
                ocean = ocean_simulation(ocean_grid;
                                         momentum_advection = nothing,
                                         tracer_advection = nothing,
                                         closure = nothing,
                                         coriolis = nothing)
                set!(ocean.model, T = -1.8, S = 34)

                snow_thermodynamics = with_snow ? default_snow_thermodynamics(ocean_grid) : nothing
                sea_ice = sea_ice_simulation(ocean_grid, ocean;
                                             dynamics = nothing,
                                             snow_thermodynamics)
                set!(sea_ice.model, h = 1.0, ℵ = 1.0)
                if with_snow
                    set!(sea_ice.model, hs = 0.2)
                end

                atmosphere = PrescribedAtmosphere(ocean_grid, [0.0])
                parent(atmosphere.velocities.u) .= 2.0
                return EarthSystemModel((; atmosphere, sea_ice, ocean))
            end

            bare  = build_coupled(with_snow = false)
            snowy = build_coupled(with_snow = true)

            time_step!(bare,  1)
            time_step!(snowy, 1)

            Ts_bare  = bare.interfaces.atmosphere_sea_ice.state.interface_temperature
            Ts_snowy = snowy.interfaces.atmosphere_sea_ice.state.interface_temperature

            @allowscalar begin
                # Snow insulation → warmer (or equal) surface temperature
                @test Ts_snowy[1, 1, 1] ≥ Ts_bare[1, 1, 1]
            end
        end
    end
end

#####
##### Integration tests
#####

@testset "Snow model integration tests" begin
    for arch in test_architectures
        A = typeof(arch)

        grid = RectilinearGrid(arch;
                               size = (4, 4, 2),
                               extent = (1, 1, 1),
                               topology = (Periodic, Periodic, Bounded))

        @testset "Coupled model with snow [$A]" begin
            ocean = ocean_simulation(grid;
                                     momentum_advection = nothing,
                                     tracer_advection = nothing,
                                     closure = nothing,
                                     coriolis = nothing)

            sea_ice = sea_ice_simulation(grid, ocean;
                                         dynamics = nothing)

            atmosphere = PrescribedAtmosphere(grid, [0.0])

            @test begin
                coupled = EarthSystemModel((; atmosphere, sea_ice, ocean))
                time_step!(coupled, 1)
                true
            end
        end

        @testset "Snowfall routing [$A]" begin
            ocean = ocean_simulation(grid;
                                     momentum_advection = nothing,
                                     tracer_advection = nothing,
                                     closure = nothing,
                                     coriolis = nothing)

            sea_ice = sea_ice_simulation(grid, ocean;
                                         dynamics = nothing,
                                         snow_thermodynamics = nothing)

            snow       = FieldTimeSeries{Center, Center, Nothing}(grid, [0.0])
            atmosphere = PrescribedAtmosphere(grid, [0.0]; precipitation_flux = NumericalEarth.Atmospheres.PrescribedPrecipitationFlux(; snow))

            coupled = EarthSystemModel((; atmosphere, sea_ice, ocean))

            # The atmosphere presents its snowfall, and the ice receives it
            @test haskey(coupled.exchanger.values.atmosphere, :snowfall)
            @test haskey(coupled.exchanger.boundaries.sea_ice.atmosphere, :snowfall)
        end

        @testset "Snow insulation effect [$A]" begin
            # With snow, the IceSnowConductiveFlux is used for the surface
            # temperature solve. Verify this dispatch is wired correctly.
            ocean = ocean_simulation(grid;
                                     momentum_advection = nothing,
                                     tracer_advection = nothing,
                                     closure = nothing,
                                     coriolis = nothing)

            sea_ice = sea_ice_simulation(grid, ocean;
                                         dynamics = nothing)

            ai_temp = default_ice_temperature(sea_ice.model)
            @test ai_temp.internal_flux isa IceSnowConductiveFlux
            @test ai_temp.internal_flux.ice.conductivity == 2.0
            @test ai_temp.internal_flux.snow.conductivity == 0.31
        end
    end
end
