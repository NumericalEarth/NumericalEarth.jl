using NumericalEarth.EarthSystemModels: DegreesCelsius, default_latent_heat_of_fusion, ocean_surface_temperature
using NumericalEarth.EarthSystemModels.InterfaceComputations: ComponentExchanger

# Veros' `temp` is the temperature the interfaces read.
NumericalEarth.EarthSystemModels.surface_state(ocean::VerosOceanSimulation) =
    (x_velocity               = ocean.surface.u,
     y_velocity               = ocean.surface.v,
     temperature              = ocean.surface.T,
     conservative_temperature = ocean.surface.T,
     salinity                 = ocean.surface.S,
     reference_density        = NumericalEarth.EarthSystemModels.reference_density(ocean),
     heat_capacity            = NumericalEarth.EarthSystemModels.heat_capacity(ocean),
     latent_heat_of_fusion    = default_latent_heat_of_fusion,
     temperature_units        = DegreesCelsius())

NumericalEarth.EarthSystemModels.boundaries(::VerosOceanSimulation) = NumericalEarth.Oceans.ocean_boundaries

NumericalEarth.EarthSystemModels.InterfaceComputations.ComponentExchanger(ocean::VerosOceanSimulation, grid) =
    ComponentExchanger(NumericalEarth.EarthSystemModels.surface_state(ocean), nothing)

NumericalEarth.EarthSystemModels.InterfaceComputations.net_fluxes(ocean::VerosOceanSimulation) = ocean.fluxes

NumericalEarth.Oceans.get_radiative_forcing(ocean::VerosOceanSimulation) = nothing

function NumericalEarth.EarthSystemModels.apply_boundaries!(ocean::VerosOceanSimulation, boundaries::NamedTuple)

    # Update the flux containers
    net_ocean_fluxes = ocean.fluxes
    NumericalEarth.Oceans.update_net_ocean_fluxes!(net_ocean_fluxes,
                                                   boundaries,
                                                   ocean.grid,
                                                   ocean_surface_temperature(ocean),
                                                   NumericalEarth.Oceans.ocean_properties(ocean, eltype(ocean.grid)))

    # Pass the flux values to the python ocean
    nx = pyconvert(Int, ocean.setup.state.settings.nx) + 4
    ny = pyconvert(Int, ocean.setup.state.settings.ny) + 4

    ρᵒᶜ = pyconvert(eltype(ocean), ocean.setup.state.settings.rho_0)
    taux = view(parent(net_ocean_fluxes.u), 1:nx, 1:ny, 1) .* ρᵒᶜ
    tauy = view(parent(net_ocean_fluxes.v), 1:nx, 1:ny, 1) .* ρᵒᶜ

    set!(ocean, "surface_taux", taux; path=:variables)
    set!(ocean, "surface_tauy", tauy; path=:variables)

    temp_flux = view(parent(net_ocean_fluxes.T), 1:nx, 1:ny, 1)
    salt_flux = view(parent(net_ocean_fluxes.S), 1:nx, 1:ny, 1)

    set!(ocean, "forc_temp_surface", temp_flux; path=:variables)
    set!(ocean, "forc_salt_surface", salt_flux; path=:variables)

    return nothing
end
