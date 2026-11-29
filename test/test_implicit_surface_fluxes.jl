include("runtests_setup.jl")

using NumericalEarth.Atmospheres: PrescribedAtmosphere
using NumericalEarth.EarthSystemModels: OceanSeaIceModel, update_state!
using Oceananigans.TimeSteppers: time_step!
using NumericalEarth.EarthSystemModels.InterfaceComputations: InterfaceComputations, implicit_flux_factor
using NumericalEarth.Oceans: ocean_simulation
using Thermodynamics: Thermodynamics as AtmosphericThermodynamics

# The prescribed atmosphere takes its fluxes explicitly; here it is told to take them implicitly when `implicit[]`
const implicit = Ref(false)
InterfaceComputations.implicit_surface_fluxes(::PrescribedAtmosphere) = implicit[]

@testset "Implicit surface fluxes" begin
    @testset "Exact-relaxation factor" begin
        G, C = 0.05, 30.0   # ρ C_D ΔU (kg m⁻² s⁻¹) and ρ Δz (kg m⁻²)
        u = 10.0
        for Δt in (1.0, 720.0, 1440.0, 1e5, 1e9)
            a = Δt * G / C
            u⁺ = u - Δt * implicit_flux_factor(G, C, Δt) * G * u / C
            @test 0 ≤ u⁺ ≤ u                                  # monotone: no reversal for any Δt
            @test u⁺ ≈ u * exp(-a) rtol=1e-6 atol=1e-12       # the exact frozen-coefficient relaxation
        end
        for a in (1e-12, 1e-8, 1e-4, 1e-3, 0.5, 1.0, 2.0, 5.0, 50.0)
            @test implicit_flux_factor(a, 1.0, 1.0) ≈ -expm1(-a) / a rtol=1e-12
            @test 0 < implicit_flux_factor(a, 1.0, 1.0) ≤ 1
        end
        @test implicit_flux_factor(1e-6, 1.0, 1.0) ≈ 1 - 1e-6 / 2 + 1e-12 / 6 rtol=1e-14   # small a: no cancellation
        @test implicit_flux_factor(1.0, 1.0, 1.0) > 1 / 2   # keeps more of the flux than backward Euler at a = 1
        factors = [implicit_flux_factor(G, C, Δt) for Δt in (1.0, 1e-2, 1e-4)]
        @test 1 - factors[3] < 1 - factors[2] < 1 - factors[1]
        @test implicit_flux_factor(G, C, 0.0) == 1
        @test implicit_flux_factor(0.0, C, 720.0) == 1
        @test implicit_flux_factor(G, 0.0, 720.0) == 1      # no layer capacity: explicit, not NaN
        @test implicit_flux_factor(0.0, 0.0, 720.0) == 1
        @test implicit_flux_factor(G, NaN, 720.0) == 1
    end

    for arch in test_architectures
        @testset "The surface receives the realized flux [$(typeof(arch))]" begin
            grid = RectilinearGrid(arch; size=(4, 4, 4), halo=(4, 4, 4), x=(0, 1e4), y=(0, 1e4), z=(-40, 0),
                                   topology=(Periodic, Periodic, Bounded))
            ocean = ocean_simulation(grid; momentum_advection=nothing, closure=nothing,
                                     radiative_forcing=nothing, bottom_drag_coefficient=0, warn=false)
            set!(ocean.model, T=25, S=35)

            atmosphere_grid = RectilinearGrid(arch; size=(4, 4, 1), x=(0, 1e4), y=(0, 1e4), z=(-1, 0),
                                              topology=(Periodic, Periodic, Bounded))
            atmosphere = PrescribedAtmosphere(atmosphere_grid, [0.0])
            fill!(parent(atmosphere.velocities.u), 15)
            fill!(parent(atmosphere.velocities.v), -5)
            fill!(parent(atmosphere.temperature), 285)

            coupled_model = OceanSeaIceModel(ocean, nothing; atmosphere, radiation=nothing)
            fluxes = coupled_model.interfaces.atmosphere_ocean_interface.fluxes
            net = coupled_model.interfaces.net_fluxes.ocean
            surface(f) = Array(interior(f, :, :, 1))
            names = (:sensible_heat, :latent_heat, :water_vapor, :x_momentum, :y_momentum)

            implicit[] = false
            update_state!(coupled_model)
            explicit = map(n -> surface(getproperty(fluxes, n)), NamedTuple{names}(names))
            Jᵀ⁰, τ⁰ = surface(net.T), surface(net.u)

            # Before the first step the coupling step is unknown (last_Δt = Inf): the fluxes stay explicit
            implicit[] = true
            update_state!(coupled_model)
            @test surface(fluxes.sensible_heat) == explicit.sensible_heat

            Δt = 3600.0
            coupled_model.clock.last_Δt = Δt
            update_state!(coupled_model)
            realized = map(n -> surface(getproperty(fluxes, n)), NamedTuple{names}(names))
            Jᵀ, τ = surface(net.T), surface(net.u)
            implicit[] = false

            # The factors of the conductances of the solve and the lowest layer, 2 ρ z deep
            ℂ = coupled_model.atmosphere.thermodynamics_parameters
            z = coupled_model.interfaces.properties.surface_layer_height
            state = coupled_model.interfaces.exchanger.atmosphere.state
            T, p, q = surface(state.T), surface(state.p), surface(state.q)
            ρ = AtmosphericThermodynamics.air_density.(Ref(ℂ), T, p, q)
            cᵖᵐ = AtmosphericThermodynamics.cp_m.(Ref(ℂ), q)
            M = 2 .* ρ .* z
            rᵘ = implicit_flux_factor.(surface(fluxes.momentum_conductance), M, Δt)
            rᵀ = implicit_flux_factor.(surface(fluxes.heat_conductance), cᵖᵐ .* M, Δt)
            rᵛ = implicit_flux_factor.(surface(fluxes.vapor_conductance), M, Δt)

            @test all(0 .< rᵘ .< 1) && all(0 .< rᵀ .< 1) && all(0 .< rᵛ .< 1)
            @test realized.x_momentum ≈ rᵘ .* explicit.x_momentum
            @test realized.y_momentum ≈ rᵘ .* explicit.y_momentum
            @test realized.sensible_heat ≈ rᵀ .* explicit.sensible_heat
            @test realized.water_vapor ≈ rᵛ .* explicit.water_vapor
            @test realized.latent_heat ≈ rᵛ .* explicit.latent_heat

            # One step: what the atmosphere gains (it books the realized fluxes) plus what the ocean loses
            # (its assembled net flux) is zero to roundoff. Radiation is absent and nothing else changed.
            ρᵒᶜ = coupled_model.interfaces.ocean_properties.reference_density
            cᵒᶜ = coupled_model.interfaces.ocean_properties.heat_capacity
            atmosphere_gain = Δt .* (realized.sensible_heat .+ realized.latent_heat)
            ocean_loss_change = - Δt .* ρᵒᶜ .* cᵒᶜ .* (Jᵀ .- Jᵀ⁰)
            explicit_balance = Δt .* (explicit.sensible_heat .+ explicit.latent_heat)
            # ocean loss = ρc Δt Jᵀ = Δt Q (turbulent only), so gain - loss vanishes for both the explicit and implicit steps
            @test maximum(abs, atmosphere_gain .- explicit_balance .+ ocean_loss_change) ≤
                  1e-10 * maximum(abs, explicit_balance)
            @test τ ≈ rᵘ .* τ⁰   # the ocean takes the realized stress

            # Through time_step!: the first step realizes the fluxes it applies over its own Δt (the atmosphere's Δt is not used),
            # so the applied fluxes must differ from the explicit ones
            implicit[] = true
            coupled_model.clock.last_Δt = Inf
            update_state!(coupled_model)                     # as after construction: explicit
            pre = surface(fluxes.sensible_heat)
            @test pre == explicit.sensible_heat
            InterfaceComputations.realize_implicit_surface_fluxes!(coupled_model, nothing)   # no interface: a no-op
            time_step!(coupled_model, Δt)
            @test coupled_model.clock.last_Δt == Δt
            applied = surface(fluxes.sensible_heat)
            implicit[] = false
            update_state!(coupled_model)
            unapplied = surface(fluxes.sensible_heat)
            @test all(abs.(applied) .< abs.(unapplied))      # fails if the applied increment is the explicit one
            implicit[] = false
        end
    end
end

# The Yin-Yang Breeze adapters apply the surface fluxes as operator-split sources and must opt in; the step of the
# update is the coupling step, whatever Δt their Simulation carries (a coupled atmosphere's is Inf)
using Breeze
const NumericalEarthBreezeExt = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
for file in ("breeze_yin_yang_moist_hydrostatic_atmosphere.jl", "breeze_yin_yang_compressible_atmosphere.jl")
    Base.include(NumericalEarthBreezeExt, joinpath(pkgdir(NumericalEarth), "ext", "NumericalEarthBreezeExt", file))
end

@testset "Yin-Yang adapters opt in" begin
    for name in (:YinYangCompressibleAtmosphere, :MoistHydrostaticAtmosphere)
        A = getproperty(NumericalEarthBreezeExt, name)
        m = which(InterfaceComputations.implicit_surface_fluxes, Tuple{Oceananigans.Simulation{<:A}})
        @test m.module === NumericalEarthBreezeExt
        @test m.sig !== which(InterfaceComputations.implicit_surface_fluxes, Tuple{Any}).sig
    end
end
