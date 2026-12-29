using NumericalEarth.EarthSystemModels: DegreesCelsius, default_latent_heat_of_fusion, ocean_surface_temperature
using NumericalEarth.EarthSystemModels.InterfaceComputations: ComponentExchanger

NumericalEarth.EarthSystemModels.surface_state(ocean::VerosOceanSimulation) =
    (reference_density     = NumericalEarth.EarthSystemModels.reference_density(ocean),
     heat_capacity         = NumericalEarth.EarthSystemModels.heat_capacity(ocean),
     latent_heat_of_fusion = default_latent_heat_of_fusion,
     temperature_units     = DegreesCelsius())

NumericalEarth.EarthSystemModels.boundaries(::VerosOceanSimulation) = NumericalEarth.Oceans.ocean_boundaries

# Veros' `temp` is the temperature the interfaces read.
function NumericalEarth.EarthSystemModels.InterfaceComputations.ComponentExchanger(ocean::VerosOceanSimulation, grid)
    T = Field{Center, Center, Nothing}(grid)

    state = (x_velocity               = Field{Face, Center, Nothing}(grid),
             y_velocity               = Field{Center, Face, Nothing}(grid),
             temperature              = T,
             conservative_temperature = T,
             salinity                 = Field{Center, Center, Nothing}(grid))

    return ComponentExchanger(state, nothing)
end

NumericalEarth.EarthSystemModels.exchange_grid(atmosphere, ocean::VerosOceanSimulation, sea_ice) = surface_grid(ocean)

@inline function NumericalEarth.EarthSystemModels.InterfaceComputations.net_fluxes(ocean::VerosOceanSimulation)
    grid = surface_grid(ocean)
    u = Field{Face,   Center, Nothing}(grid)
    v = Field{Center, Face,   Nothing}(grid)
    T = Field{Center, Center, Nothing}(grid)
    S = Field{Center, Center, Nothing}(grid)
    η = Field{Center, Center, Nothing}(grid)
    freshwater_heat_content = Field{Center, Center, Nothing}(grid)

    return (; u, v, T, S, η, freshwater_heat_content, u_coefficient=nothing, v_coefficient=nothing)
end

function NumericalEarth.EarthSystemModels.interpolate_state!(exchanger, exchange_grid, ocean::VerosOceanSimulation, coupled_model)
    u = exchanger.state.x_velocity
    v = exchanger.state.y_velocity
    T = exchanger.state.temperature
    S = exchanger.state.salinity

    set!(u, ocean.setup.state.variables.u)
    set!(v, ocean.setup.state.variables.v)
    set!(T, ocean.setup.state.variables.temp)
    set!(S, ocean.setup.state.variables.salt)

    return nothing
end

Oceananigans.initialize!(exchanger::ComponentExchanger, grid, ::VerosOceanSimulation) = nothing

NumericalEarth.Oceans.get_radiative_forcing(ocean::VerosOceanSimulation) = nothing

function NumericalEarth.EarthSystemModels.update_net_fluxes!(coupled_model, ocean::VerosOceanSimulation)

    # Update the flux containers
    net_ocean_fluxes = coupled_model.interfaces.net_fluxes.ocean
    NumericalEarth.Oceans.update_net_ocean_fluxes!(net_ocean_fluxes,
                                                   coupled_model.interfaces.boundaries.ocean,
                                                   coupled_model.interfaces.exchanger.grid,
                                                   ocean_surface_temperature(ocean),
                                                   coupled_model.interfaces.ocean_properties)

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
