include("runtests_setup.jl")

using Test
using NumericalEarth
using Oceananigans
using PythonCall, CondaPkg
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using ClimaSeaIce.SeaIceThermodynamics: melting_temperature

VerosModule = Base.get_extension(NumericalEarth, :NumericalEarthVerosExt)

# A Veros variable on the host: tracer cell `i` is Veros' Julia index `i + 2`, our west face `i` of `u` is `i + 1`
current(ocean, name) = VerosModule.host_array(getproperty(ocean.setup.state.variables, Symbol(name)))
tau(ocean) = pyconvert(Int, pyint(ocean.setup.state.variables.tau)) + 1

@testset "Veros ocean model interface on $architecture" for architecture in test_architectures
    @test !isnothing(VerosModule)

    VerosModule.install_veros()

    ocean = VerosModule.VerosOceanSimulation("global_4deg", :GlobalFourDegreeSetup; architecture)
    @test ocean.grid isa ImmersedBoundaryGrid
    Nx, Ny = size(ocean.grid, 1), size(ocean.grid, 2)
    ρᵒᶜ = NumericalEarth.Oceans.reference_density(ocean)

    # A wind that varies in longitude reaches Veros' stress on its faces, through the step
    atmosphere_grid = LatitudeLongitudeGrid(architecture; size = (Nx, Ny), longitude = (0, 360), latitude = (-80, 80),
                                            topology = (Periodic, Bounded, Flat))
    atmosphere = PrescribedAtmosphere(atmosphere_grid, [0.0, 1.0e8])
    set!(atmosphere.velocities.u, (λ, φ, t) -> 5 + 3 * sind(λ))
    set!(atmosphere.temperature, 290)
    set!(atmosphere.specific_humidity, 0.01)
    set!(atmosphere.pressure, 101325)

    model = EarthSystemModel((; atmosphere, ocean))
    time_step!(model, 60.0)

    τˣ  = current(ocean, "surface_taux")
    Jᵘ  = Array(interior(ocean.fluxes.u, :, :, 1))
    wet = Array(interior(ocean.area_fraction, :, :, 1)) .> 0
    @test maximum(abs, τˣ) > 0
    @test all(τˣ[i + 1, j + 2] ≈ - ρᵒᶜ * Jᵘ[i, j] for i in 1:Nx, j in 1:Ny if wet[i, j])

    # The presented surface is Veros' current time level
    time_step!(model, 60.0)
    @test Array(interior(ocean.surface.T, :, :, 1)) == current(ocean, "temp")[3:end-2, 3:end-2, end, tau(ocean)]

    # Water below its freezing point warms back to it, and the heat drawn is the frazil heat
    Δt = 60.0
    pyexec("""
    from veros.core.operators import update, at
    with state.variables.unlock():
        state.variables.temp = update(state.variables.temp, at[:, :, -1, :], -2.5)
    """, Main, (; state = ocean.setup.state))

    S  = current(ocean, "salt")[3:end-2, 3:end-2, end, tau(ocean)]
    z  = current(ocean, "zt")[end]
    Δz = current(ocean, "dzt")[end]
    Tₘ = melting_temperature.(Ref(ocean.frazil.liquidus), S, z)
    cᵒᶜ = NumericalEarth.Oceans.heat_capacity(ocean)

    VerosModule.warm_to_freezing!(ocean.frazil, ocean, Δt)
    T = current(ocean, "temp")[3:end-2, 3:end-2, end, tau(ocean)]
    𝒬ᶠʳᶻ = Array(interior(ocean.frazil.heat, :, :, 1))
    @test all(T[wet] .≈ Tₘ[wet])
    @test 𝒬ᶠʳᶻ[wet] ≈ - ρᵒᶜ * cᵒᶜ .* (Tₘ[wet] .+ 2.5) .* Δz ./ Δt

    # Where the ice grows under a cold, dry atmosphere, the salt it rejects goes into Veros
    sea_ice = sea_ice_simulation(ocean.grid, ocean; dynamics = nothing)
    coupled = EarthSystemModel((; atmosphere, sea_ice, ocean))
    set!(atmosphere.temperature, 250)
    set!(atmosphere.specific_humidity, 0)
    for _ in 1:3
        time_step!(coupled, 600.0)
    end
    growing = wet .& (Array(interior(coupled.interfaces.sea_ice_ocean.state.freshwater, :, :, 1)) .< 0)
    @test any(growing)
    @test all(current(ocean, "forc_salt_surface")[3:end-2, 3:end-2][growing] .≥ 0)

    VerosModule.remove_outputs(:global_4deg)
end
