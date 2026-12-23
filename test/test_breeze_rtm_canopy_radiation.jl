include("runtests_setup.jl")

using Breeze
using Oceananigans.Units
using Oceananigans.TimeSteppers: time_step!
using RRTMGP   # activates Breeze's RadiativeTransferModel extension

using NumericalEarth.EarthSystemModels.InterfaceComputations:
    CanopyInterface, CanopyConductanceHumidity, CriticalSaturation, AbsorbedPhotosyntheticallyActiveRadiation,
    TiledLandInterface
using NumericalEarth.Lands: BucketHydrology, SlabEnergy, SlabLand
using NumericalEarth.Radiations: SurfaceRadiationProperties, default_stefan_boltzmann_constant

const rtm_albedo = 0.2
const rtm_emissivity = 0.95
const σ = default_stefan_boltzmann_constant
const surface_optics = SurfaceRadiationProperties(rtm_albedo, rtm_emissivity)

# Explicit acoustics on 125 m cells keep Δt under Δz / c ≈ 0.35 s.
const Δt = 0.25

surface_level(field) = vec(Array(interior(on_architecture(CPU(), field)))[:, :, 1])

# A Breeze atmosphere with a radiative transfer model, a SlabLand on its grid, and a canopy. `hour` is the solar epoch
# at longitude 0, so 12 is local noon and 0 local midnight.
function rtm_canopy_components(arch; hour = 12, canopy_air_depth = nothing, schedule = IterationInterval(1))
    grid = RectilinearGrid(arch; size = (8, 8), halo = (5, 5), x = (-1kilometer, 1kilometer), z = (0, 1kilometer),
                           topology = (Periodic, Flat, Bounded))
    constants = ThermodynamicConstants(Float64)

    solar_position = ApparentSolarPosition(coordinate = (0, 30), epoch = DateTime(2024, 3, 20, hour))
    radiation = RadiativeTransferModel(grid, GrayOptics(), constants; solar_position, surface_albedo = rtm_albedo,
                                       surface_emissivity = rtm_emissivity, schedule)

    atmosphere = atmosphere_simulation(grid; thermodynamic_constants = constants, potential_temperature = 295, radiation)
    set!(atmosphere.model, θ = atmosphere.model.dynamics.reference_state.surface_potential_temperature, u = 2)

    canopy = CanopyInterface(Float64; canopy_air_depth, soil_humidity = bare_soil_humidity(Float64),
        canopy_humidity = CanopyConductanceHumidity(Float64; leaf_area_index = 4, moisture_stress = CriticalSaturation(0.5),
                                                    absorbed_par = AbsorbedPhotosyntheticallyActiveRadiation(Float64)))

    land = SlabLand(grid; hydrology = BucketHydrology(Float64; maximum_water_storage = 150), energy = SlabEnergy(Float64))
    set!(land; T = 298, M = 45)

    return atmosphere, land, canopy
end

function rtm_canopy_model(arch; hour = 12, canopy_air_depth = nothing)
    atmosphere, land, canopy = rtm_canopy_components(arch; hour, canopy_air_depth)
    interfaces = (; atmosphere_land = (; interface_state = canopy, radiative_properties = surface_optics))
    return EarthSystemModel((; atmosphere, land); interfaces)
end

@testset "Breeze RadiativeTransferModel driving a CanopyInterface" begin
    for arch in test_architectures, canopy_air_depth in (nothing, 10)
        A = typeof(arch)

        @testset "Canopy radiation budget under an RTM with canopy air depth $canopy_air_depth on $A" begin
            model = rtm_canopy_model(arch; canopy_air_depth)
            time_step!(model, Δt)
            canopy = model.interfaces.atmosphere_land.state
            rtm    = model.components.atmosphere.model.radiation

            @test surface_level(model.components.land.fluxes.surface_energy_flux) ≈ -surface_level(canopy.ground_heat_flux)
            # The effective albedo blends the leaf (0.15) and ground (0.2) albedos
            @test all(0.15 .< surface_level(rtm.surface_radiation.direct_surface_albedo) .< 0.2)
            @test all(surface_level(canopy.canopy_temperature) .> surface_level(canopy.ground_temperature))
            @test all(surface_level(canopy.effective_temperature) .> surface_level(canopy.interface_temperature))
            @test surface_level(rtm.upwelling_longwave_flux) ≈ σ .* surface_level(canopy.effective_temperature) .^ 4 rtol = 1e-3

            night = rtm_canopy_model(arch; hour = 0, canopy_air_depth)
            time_step!(night, Δt)
            @test all(surface_level(canopy.canopy_temperature) .> surface_level(night.interfaces.atmosphere_land.state.canopy_temperature))
        end

        @testset "Tiled interface keeps the bare tile's configured optics on $A" begin
            f = 0.6
            atmosphere, land, canopy = rtm_canopy_components(arch)
            tiled = TiledLandInterface(Float64; vegetated = canopy, cover_fraction = f, radiative_properties = surface_optics)
            model = EarthSystemModel((; atmosphere, land); interfaces = (; atmosphere_land = tiled))

            # The vegetated tile alone, coupled to the same atmosphere and land.
            atmosphere, land, _ = rtm_canopy_components(arch)
            vegetated = EarthSystemModel((; atmosphere, land); interfaces = (; atmosphere_land = tiled.vegetated))

            mosaic = model.interfaces.atmosphere_land.state
            αᵛ = surface_level(vegetated.interfaces.atmosphere_land.state.effective_albedo)
            @test surface_level(mosaic.effective_albedo) ≈ @. f * αᵛ + (1 - f) * rtm_albedo

            Tᵛ = surface_level(vegetated.interfaces.atmosphere_land.state.effective_temperature)
            Tᵇ = surface_level(mosaic.bare_interface_temperature)
            ℐꜜˡʷ = surface_level(model.exchanger.values.atmosphere.downwelling_longwave)
            bare_longwave = @. rtm_emissivity * σ * Tᵇ^4 + (1 - rtm_emissivity) * ℐꜜˡʷ
            @test σ .* surface_level(mosaic.effective_temperature) .^ 4 ≈ @. f * σ * Tᵛ^4 + (1 - f) * bare_longwave
        end
    end
end

@testset "A set canopy-air node starts the first step under a Breeze RadiativeTransferModel" begin
    for arch in test_architectures
        model = rtm_canopy_model(arch; canopy_air_depth = 10)
        set!(model.interfaces.atmosphere_land; T = 310, q = 0.012)
        time_step!(model, Δt)
        node = surface_level(model.interfaces.atmosphere_land.state.canopy_air_temperature)
        @test all(isapprox.(node, 310; atol = 0.5))
    end
end

@testset "Breeze RadiativeTransferModel over a canopy partitioned with the ocean" begin
    for arch in test_architectures, schedule in (IterationInterval(1), IterationInterval(3))
        A = typeof(arch)

        @testset "Shared columns radiate the area mean of canopy and ocean with $schedule on $A" begin
            atmosphere, land, canopy = rtm_canopy_components(arch; schedule)
            grid = land.grid

            ## Land to the west, ocean to the east, shared across the middle; the land covers what the ocean leaves.
            ocean_fraction(x) = clamp(1/2 + x / 1kilometer, 0, 1)
            ℵ = Field{Center, Center, Nothing}(grid)
            set!(ℵ, ocean_fraction)

            Tᵒᶜ = 290
            ocean = PrescribedOcean(grid; area_fraction = ℵ)
            set!(ocean, T = Tᵒᶜ)

            interfaces = (atmosphere_land  = (; interface_state = canopy, radiative_properties = surface_optics),
                         atmosphere_ocean = (; radiative_properties = surface_optics))
            model = EarthSystemModel((; atmosphere, land, ocean); interfaces)

            ## The second step falls between the solves of `IterationInterval(3)`. Its radiation sees the surface of the
            ## coupling point that precedes it, after the first step.
            time_step!(model, Δt)
            canopy_state = model.interfaces.atmosphere_land.state
            Tʳᵃᵈ = surface_level(canopy_state.effective_temperature)
            αʳᵃᵈ = surface_level(canopy_state.effective_albedo)
            time_step!(model, Δt)

            ℵᵒᶜ = ocean_fraction.(xnodes(grid, Center()))

            ## Breeze's fluxes are positive upward, so the downwelling fluxes are negative.
            rtm  = model.components.atmosphere.model.radiation
            ℐꜜˡʷ = -surface_level(rtm.downwelling_longwave_flux)
            ℐꜜˢʷ = -surface_level(rtm.downwelling_shortwave_flux)
            ℐꜛˡʷ = surface_level(rtm.upwelling_longwave_flux)
            ℐꜛˢʷ = surface_level(rtm.upwelling_shortwave_flux)

            ocean_longwave = @. rtm_emissivity * σ * Tᵒᶜ^4 + (1 - rtm_emissivity) * ℐꜜˡʷ
            @test all(@. ℐꜛˡʷ ≈ (1 - ℵᵒᶜ) * σ * Tʳᵃᵈ^4 + ℵᵒᶜ * ocean_longwave)
            @test all(@. ℐꜛˢʷ ≈ ((1 - ℵᵒᶜ) * αʳᵃᵈ + ℵᵒᶜ * rtm_albedo) * ℐꜜˢʷ)
        end
    end
end
