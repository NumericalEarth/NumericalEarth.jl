include("runtests_setup.jl")

using Test
using NumericalEarth
using Oceananigans
using PythonCall, CondaPkg

@testset "Veros ocean model interface" begin
    VerosModule = Base.get_extension(NumericalEarth, :NumericalEarthVerosExt)
    @test !isnothing(VerosModule)

    VerosModule.install_veros()

    ocean = VerosModule.VerosOceanSimulation("global_4deg", :GlobalFourDegreeSetup)

    @test ocean.grid isa Oceananigans.Grids.LatitudeLongitudeGrid

    # The wind over the ocean reaches Veros as its surface stress.
    atmosphere = PrescribedAtmosphere(ocean.grid, [0.0, 1.0e8])
    set!(atmosphere.velocities.u, 5)
    set!(atmosphere.temperature, 290)
    set!(atmosphere.specific_humidity, 0.01)
    set!(atmosphere.pressure, 101325)

    model = EarthSystemModel((; atmosphere, ocean))
    time_step!(model, 60.0)
    @test maximum(abs, PyArray(ocean.setup.state.variables.surface_taux)) > 0

    VerosModule.remove_outputs(:global_4deg)
end
