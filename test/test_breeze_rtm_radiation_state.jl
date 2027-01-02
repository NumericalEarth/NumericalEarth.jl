include("runtests_setup.jl")

using Breeze
using NumericalEarth
using Oceananigans
using Oceananigans: UpdateStateCallsite
using Oceananigans.Units
using Oceananigans.OutputWriters: Checkpointer
using Oceananigans.TimeSteppers: time_step!
using RRTMGP   # activates Breeze's radiative-transfer extension (RadiativeTransferModel)
using Dates: DateTime
using Test

using NumericalEarth.Lands: BucketHydrology, SlabEnergy, SlabLand

const rtm_Nx = 8
const rtm_Hx = 5
const rtm_albedo = 0.2
const rtm_emissivity = 0.95

# `hour` is the solar epoch at longitude 0, so 12 is local noon and 0 local midnight.
function build_rtm_land_model(arch; hour = 12, optics = GrayOptics(),
                              albedos = (; surface_albedo = rtm_albedo), surface_temperature = nothing,
                              schedule = IterationInterval(1), atmosphere_kw...)
    FT = Float64

    grid = RectilinearGrid(arch, FT; size = (rtm_Nx, rtm_Nx), halo = (rtm_Hx, rtm_Hx),
                           x = (-1kilometer, 1kilometer), z = (0, 1kilometer),
                           topology = (Periodic, Flat, Bounded))

    constants = ThermodynamicConstants(FT)
    atmosphere = atmosphere_simulation(grid; thermodynamic_constants = constants,
                                      potential_temperature = 295, atmosphere_kw...)
    set!(atmosphere.model, θ = atmosphere.model.dynamics.reference_state.surface_potential_temperature, u = 2)

    land_grid = RectilinearGrid(arch, FT; size = grid.Nx, halo = grid.Hx,
                               x = (-1kilometer, 1kilometer),
                               topology = (Periodic, Flat, Flat))

    land = SlabLand(land_grid; hydrology = BucketHydrology(FT; maximum_water_storage = 150),
                    energy = SlabEnergy(FT))
    set!(land; T = 298)
    fill!(parent(land.water_storage), 45)

    radiation = RadiativeTransferModel(grid, optics, constants;
                                       solar_position = ApparentSolarPosition(coordinate = (0, 30),
                                                                             epoch = DateTime(2024, 3, 20, hour)),
                                       albedos...,
                                       surface_emissivity = rtm_emissivity,
                                       surface_temperature,
                                       schedule)

    return AtmosphereLandModel(atmosphere, land; radiation)
end

@testset "Breeze RadiativeTransferModel publishes its downwelling fluxes" begin
    for arch in test_architectures
        A = typeof(arch)

        @testset "Initial radiation and first land step via $advance on $A" for advance in (:time_step!, :run!)
            # The RTM radiates at the land's 298 K, not the configured 310 K.
            model = build_rtm_land_model(arch; surface_temperature = 310)
            radiation = model.interfaces.exchanger.radiation.state
            land = model.land
            initial_temperature = Array(interior(land.temperature))
            initial_energy_flux = Array(interior(land.fluxes.surface_energy_flux))

            @test all(Array(interior(radiation.ℐꜜˢʷ)) .< 0)
            @test all(Array(interior(radiation.ℐꜜˡʷ)) .< 0)
            @test all(initial_energy_flux .< 0)

            σ = NumericalEarth.Radiations.default_stefan_boltzmann_constant
            expected_longwave = rtm_emissivity .* σ .* initial_temperature .^ 4 .-
                                (1 - rtm_emissivity) .* Array(interior(radiation.ℐꜜˡʷ))
            @test Array(interior(model.radiation.upwelling_longwave_flux))[:, :, 1] ≈ expected_longwave

            Δt = 1.0
            if advance == :time_step!
                time_step!(model, Δt)
            else
                simulation = Simulation(model; Δt, stop_iteration = 1, verbose = false)
                run!(simulation)
            end

            temperature = Array(interior(land.temperature))
            water_storage = Array(interior(land.water_storage))
            heat_capacity = land.energy.dry_heat_capacity .+ land.energy.liquid_heat_capacity .* water_storage

            @test all(temperature .> initial_temperature)
            @test heat_capacity .* (temperature .- initial_temperature) ≈ -Δt .* initial_energy_flux rtol=1e-7
        end

        @testset "Interface radiation state and bulk surface energy budget on $A" begin
            model = build_rtm_land_model(arch)
            rtm = model.radiation
            exchanger = model.interfaces.exchanger.radiation
            interface = model.interfaces.atmosphere_land_interface

            # A step's land fluxes are computed from the radiation and interface state published before it.
            ℐꜜˡʷ = Array(interior(rtm.downwelling_longwave_flux))[:, :, 1]
            ℐꜜˢʷ = Array(interior(rtm.downwelling_shortwave_flux))[:, :, 1]
            Tⁱⁿ = Array(interior(interface.state.temperature))
            𝒬 = Array(interior(interface.fluxes.sensible_heat)) .+
                Array(interior(interface.fluxes.latent_heat))
            Jᴱs = Array(interior(model.land.fluxes.surface_energy_flux))
            time_step!(model, 1.0)

            @test Array(interior(exchanger.state.ℐꜜˢʷ)) ≈ Array(interior(rtm.downwelling_shortwave_flux))[:, :, 1]
            @test Array(interior(exchanger.state.ℐꜜˡʷ)) ≈ Array(interior(rtm.downwelling_longwave_flux))[:, :, 1]

            σ = NumericalEarth.Radiations.default_stefan_boltzmann_constant
            ℐꜛˡʷ = rtm_emissivity .* σ .* Tⁱⁿ .^ 4 .- (1 - rtm_emissivity) .* ℐꜜˡʷ

            # Positive upward: turbulent plus net upward radiative.
            @test Jᴱs ≈ 𝒬 .+ ℐꜛˡʷ .+ ℐꜜˡʷ .+ (1 - rtm_albedo) .* ℐꜜˢʷ
        end

        @testset "Two-stream surface shortwave with distinct direct and diffuse albedos on $A" begin
            model = build_rtm_land_model(arch; optics = ClearSkyOptics(),
                                         albedos = (direct_surface_albedo = 0.2, diffuse_surface_albedo = 0.6))
            rtm = model.radiation
            interface = model.interfaces.atmosphere_land_interface

            ℐꜜˡʷ = Array(interior(rtm.downwelling_longwave_flux))[:, :, 1]
            ℐꜜˢʷ = Array(interior(rtm.downwelling_shortwave_flux))[:, :, 1]
            ℐꜛˢʷ = Array(interior(rtm.upwelling_shortwave_flux))[:, :, 1]
            Tⁱⁿ = Array(interior(interface.state.temperature))
            𝒬 = Array(interior(interface.fluxes.sensible_heat)) .+
                Array(interior(interface.fluxes.latent_heat))
            Jᴱs = Array(interior(model.land.fluxes.surface_energy_flux))

            σ = NumericalEarth.Radiations.default_stefan_boltzmann_constant

            # The land absorbs the RTM's net surface shortwave.
            @test Jᴱs ≈ 𝒬 .+ rtm_emissivity .* σ .* Tⁱⁿ .^ 4 .+ rtm_emissivity .* ℐꜜˡʷ .+ ℐꜜˢʷ .+ ℐꜛˢʷ
        end

        @testset "No shortwave at night on $A" begin
            night = build_rtm_land_model(arch; hour = 0)
            time_step!(night, 1.0)

            @test all(Array(interior(night.interfaces.exchanger.radiation.state.ℐꜜˢʷ)) .== 0)
            @test all(Array(interior(night.interfaces.exchanger.radiation.state.ℐꜜˡʷ)) .< 0)
        end

        @testset "The fluxes follow the sun at every stage between solves on $A" begin
            dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = 295)
            model = build_rtm_land_model(arch; hour = 9, schedule = IterationInterval(100), dynamics)
            time_step!(model, 10.0)

            shortwave = Float64[]
            record(_) = push!(shortwave, -sum(Array(interior(model.radiation.downwelling_shortwave_flux))))
            time_step!(model.atmosphere.model, 10.0;
                       callbacks = [Callback(record, IterationInterval(1); callsite = UpdateStateCallsite())])

            # The morning sun climbs from stage to stage
            @test length(shortwave) == 3
            @test all(diff(shortwave) .> 0)
        end

        @testset "A coupled atmosphere without radiation on $A" begin
            atmosphere = build_rtm_land_model(arch).atmosphere.model
            skeleton = atmosphere_simulation(atmosphere.grid).model
            @test isnothing(Breeze.AtmosphereModels.update_radiation_between_solves!(skeleton.radiation, skeleton))
        end

        @testset "Checkpoint restores the coupled atmosphere and land on $A" begin
            mktempdir() do dir
                model = build_rtm_land_model(arch)
                simulation = Simulation(model; Δt = 1.0, stop_iteration = 2, verbose = false)
                simulation.output_writers[:checkpointer] = Checkpointer(model; schedule = IterationInterval(2), dir)
                run!(simulation)

                restored = build_rtm_land_model(arch)
                simulation = Simulation(restored; Δt = 1.0, verbose = false)
                set!(simulation; checkpoint = joinpath(dir, "checkpoint_iteration2.jld2"))

                @test restored.clock.iteration == 2
                restored_fields = Oceananigans.prognostic_fields(restored.atmosphere.model)
                for (name, field) in pairs(Oceananigans.prognostic_fields(model.atmosphere.model))
                    @test Array(interior(restored_fields[name])) == Array(interior(field))
                end
                @test Array(interior(restored.land.temperature)) == Array(interior(model.land.temperature))
                @test Array(interior(restored.land.fluxes.surface_energy_flux)) ≈ Array(interior(model.land.fluxes.surface_energy_flux))
            end
        end
    end
end

@testset "Breeze RadiativeTransferModel heats a slab ocean" begin
    for arch in test_architectures
        A = typeof(arch)

        @testset "Slab ocean surface energy budget on $A" begin
            FT = Float64
            grid = RectilinearGrid(arch, FT; size = (rtm_Nx, rtm_Nx), halo = (rtm_Hx, rtm_Hx),
                                   x = (-1kilometer, 1kilometer), z = (0, 1kilometer),
                                   topology = (Periodic, Flat, Bounded))

            constants = ThermodynamicConstants(FT)
            atmosphere = atmosphere_simulation(grid; thermodynamic_constants = constants,
                                              potential_temperature = 295)
            set!(atmosphere.model, θ = atmosphere.model.dynamics.reference_state.surface_potential_temperature, u = 2)

            ocean_grid = RectilinearGrid(arch, FT; size = grid.Nx, halo = grid.Hx,
                                         x = (-1kilometer, 1kilometer),
                                         topology = (Periodic, Flat, Flat))

            ocean = SlabOcean(ocean_grid, depth = 50, density = 1025, heat_capacity = 4000)
            set!(ocean, T = 298)

            radiation = RadiativeTransferModel(grid, GrayOptics(), constants;
                                               solar_position = ApparentSolarPosition(coordinate = (0, 30),
                                                                                     epoch = DateTime(2024, 3, 20, 12)),
                                               surface_albedo = rtm_albedo,
                                               surface_emissivity = rtm_emissivity,
                                               schedule = IterationInterval(1))

            model = AtmosphereOceanModel(atmosphere, ocean; radiation)
            interface = model.interfaces.atmosphere_ocean_interface

            ℐꜜˡʷ = Array(interior(model.radiation.downwelling_longwave_flux))[:, :, 1]
            ℐꜜˢʷ = Array(interior(model.radiation.downwelling_shortwave_flux))[:, :, 1]
            ℐꜛˡʷ = Array(interior(model.radiation.upwelling_longwave_flux))[:, :, 1]
            Tⁱⁿ = Array(interior(interface.state.temperature))
            𝒬 = Array(interior(interface.fluxes.sensible_heat)) .+
                Array(interior(interface.fluxes.latent_heat))
            Jᵀ = Array(interior(ocean.temperature_flux))

            @test all(ℐꜜˢʷ .< 0)

            # The RTM emits from the ocean's skin, and the ocean absorbs what the RTM's surface does not reflect.
            σ = NumericalEarth.Radiations.default_stefan_boltzmann_constant
            @test ℐꜛˡʷ ≈ rtm_emissivity .* σ .* Tⁱⁿ .^ 4 .- (1 - rtm_emissivity) .* ℐꜜˡʷ
            @test 1025 * 4000 .* Jᵀ ≈ 𝒬 .+ rtm_emissivity .* σ .* Tⁱⁿ .^ 4 .+
                                      rtm_emissivity .* ℐꜜˡʷ .+ (1 - rtm_albedo) .* ℐꜜˢʷ
        end
    end
end
