include("runtests_setup.jl")

using Breeze
using NumericalEarth
using Oceananigans
using Oceananigans.Units
using Oceananigans.OutputWriters: Checkpointer
using Oceananigans.TimeSteppers: time_step!
using RRTMGP   # activates Breeze's radiative-transfer extension (RadiativeTransferModel)
using Dates: DateTime
using Test

using NumericalEarth.Lands: BucketHydrology, SlabEnergy, SlabLand
using NumericalEarth.Radiations: SurfaceRadiationProperties

const rtm_Nx = 8
const rtm_Hx = 5
const rtm_albedo = 0.2
const rtm_emissivity = 0.95

# A Breeze atmosphere with a radiative transfer model over a SlabLand on its grid, whose albedo and emissivity are
# `rtm_albedo` and `rtm_emissivity`. `hour` is the solar epoch at longitude 0, so 12 is local noon and 0 local midnight.
function build_rtm_land_model(arch; hour = 12, optics = GrayOptics(),
                              albedos = (; surface_albedo = rtm_albedo), surface_temperature = nothing)
    FT = Float64

    grid = RectilinearGrid(arch, FT; size = (rtm_Nx, rtm_Nx), halo = (rtm_Hx, rtm_Hx),
                           x = (-1kilometer, 1kilometer), z = (0, 1kilometer),
                           topology = (Periodic, Flat, Bounded))

    constants = ThermodynamicConstants(FT)
    radiation = RadiativeTransferModel(grid, optics, constants;
                                       solar_position = ApparentSolarPosition(coordinate = (0, 30),
                                                                             epoch = DateTime(2024, 3, 20, hour)),
                                       albedos...,
                                       surface_emissivity = rtm_emissivity,
                                       surface_temperature,
                                       schedule = IterationInterval(1))

    atmosphere = atmosphere_simulation(grid; thermodynamic_constants = constants, potential_temperature = 295, radiation)
    set!(atmosphere.model, θ = atmosphere.model.dynamics.reference_state.surface_potential_temperature, u = 2)

    land = SlabLand(grid; hydrology = BucketHydrology(FT; maximum_water_storage = 150), energy = SlabEnergy(FT))
    set!(land; T = 298)
    fill!(parent(land.water_storage), 45)

    land_optics = SurfaceRadiationProperties(rtm_albedo, rtm_emissivity)
    return EarthSystemModel((; atmosphere, land); interfaces = (; atmosphere_land = (; radiative_properties = land_optics)))
end

surface_level(field) = Array(interior(on_architecture(CPU(), field)))[:, :, 1]

@testset "Breeze RadiativeTransferModel publishes its downwelling fluxes" begin
    for arch in test_architectures
        A = typeof(arch)

        @testset "Initial radiation and first land step via $advance on $A" for advance in (:time_step!, :run!)
            # The radiative transfer model's surface is the land's 298 K, not the configured 310 K.
            model = build_rtm_land_model(arch; surface_temperature = 310)
            rtm   = model.components.atmosphere.model.radiation
            land  = model.components.land
            initial_temperature = surface_level(land.temperature)
            initial_energy_flux = surface_level(land.fluxes.surface_energy_flux)

            @test all(surface_level(model.exchanger.values.atmosphere.downwelling_shortwave) .> 0)
            @test all(surface_level(model.exchanger.values.atmosphere.downwelling_longwave) .> 0)
            @test all(initial_energy_flux .< 0)
            @test surface_level(rtm.surface_radiation.surface_temperature) ≈ initial_temperature

            Δt = 1.0
            if advance == :time_step!
                time_step!(model, Δt)
            else
                simulation = Simulation(model; Δt, stop_iteration = 1, verbose = false)
                run!(simulation)
            end

            temperature = surface_level(land.temperature)
            water_storage = surface_level(land.water_storage)
            heat_capacity = land.energy.dry_heat_capacity .+ land.energy.liquid_heat_capacity .* water_storage

            @test all(temperature .> initial_temperature)
            @test heat_capacity .* (temperature .- initial_temperature) ≈ -Δt .* initial_energy_flux rtol=1e-7
        end

        @testset "Interface radiation state and bulk surface energy budget on $A" begin
            model   = build_rtm_land_model(arch)
            rtm     = model.components.atmosphere.model.radiation
            outputs = model.interfaces.atmosphere_land.state

            # The fluxes of a coupling point are computed from the radiation the atmosphere presents at it.
            time_step!(model, 1.0)
            ℐꜜˡʷ = surface_level(rtm.downwelling_longwave_flux)
            ℐꜜˢʷ = surface_level(rtm.downwelling_shortwave_flux)

            @test surface_level(model.exchanger.values.atmosphere.downwelling_shortwave) ≈ - ℐꜜˢʷ
            @test surface_level(model.exchanger.values.atmosphere.downwelling_longwave) ≈ - ℐꜜˡʷ

            σ = NumericalEarth.Radiations.default_stefan_boltzmann_constant
            Tⁱⁿ = surface_level(outputs.interface_temperature)
            ℐꜛˡʷ = rtm_emissivity .* σ .* Tⁱⁿ .^ 4 .- (1 - rtm_emissivity) .* ℐꜜˡʷ

            𝒬 = surface_level(outputs.sensible_heat) .+ surface_level(outputs.latent_heat)

            # Positive upward: turbulent plus net upward radiative.
            Jᴱs = surface_level(model.components.land.fluxes.surface_energy_flux)
            @test Jᴱs ≈ 𝒬 .+ ℐꜛˡʷ .+ ℐꜜˡʷ .+ (1 - rtm_albedo) .* ℐꜜˢʷ
        end

        @testset "Two-stream surface shortwave from configured direct and diffuse albedos on $A" begin
            model   = build_rtm_land_model(arch; optics = ClearSkyOptics(),
                                           albedos = (direct_surface_albedo = 0.2, diffuse_surface_albedo = 0.6))
            rtm     = model.components.atmosphere.model.radiation
            outputs = model.interfaces.atmosphere_land.state

            time_step!(model, 1.0)
            ℐꜜˡʷ = surface_level(rtm.downwelling_longwave_flux)
            ℐꜜˢʷ = surface_level(rtm.downwelling_shortwave_flux)
            ℐꜛˢʷ = surface_level(rtm.upwelling_shortwave_flux)

            σ = NumericalEarth.Radiations.default_stefan_boltzmann_constant
            Tⁱⁿ = surface_level(outputs.interface_temperature)
            𝒬 = surface_level(outputs.sensible_heat) .+ surface_level(outputs.latent_heat)

            # The lower boundary carries the land's albedo, so the land absorbs the radiative transfer model's net
            # surface shortwave.
            @test surface_level(rtm.surface_radiation.direct_surface_albedo) ≈ fill(rtm_albedo, rtm_Nx, 1)
            @test surface_level(rtm.surface_radiation.diffuse_surface_albedo) ≈ fill(rtm_albedo, rtm_Nx, 1)
            Jᴱs = surface_level(model.components.land.fluxes.surface_energy_flux)
            @test Jᴱs ≈ 𝒬 .+ rtm_emissivity .* σ .* Tⁱⁿ .^ 4 .+ rtm_emissivity .* ℐꜜˡʷ .+ ℐꜜˢʷ .+ ℐꜛˢʷ
        end

        @testset "No shortwave at night on $A" begin
            night = build_rtm_land_model(arch; hour = 0)
            time_step!(night, 1.0)

            @test all(surface_level(night.exchanger.values.atmosphere.downwelling_shortwave) .== 0)
            @test all(surface_level(night.exchanger.values.atmosphere.downwelling_longwave) .> 0)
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
                restored_fields = Oceananigans.prognostic_fields(restored.components.atmosphere.model)
                for (name, field) in pairs(Oceananigans.prognostic_fields(model.components.atmosphere.model))
                    @test Array(interior(restored_fields[name])) == Array(interior(field))
                end
                @test Array(interior(restored.components.land.temperature)) == Array(interior(model.components.land.temperature))
            end
        end
    end
end
