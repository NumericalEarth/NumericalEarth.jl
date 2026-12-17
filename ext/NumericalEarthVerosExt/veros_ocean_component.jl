#####
##### A Veros ocean as a component of an Earth system model
#####

using NumericalEarth.EarthSystemModels: EarthSystemModels, DegreesCelsius
using NumericalEarth.Oceans: assemble_ocean_fluxes!, ocean_boundaries, ocean_constants, reference_density

EarthSystemModels.surface_state(ocean::VerosOceanSimulation) =
    merge((temperature = ocean.surface.T,
           salinity    = ocean.surface.S,
           x_velocity  = ocean.surface.u,
           y_velocity  = ocean.surface.v),
          ocean_constants(ocean),
          (temperature_units = DegreesCelsius(),
           area_fraction     = ocean.area_fraction))

EarthSystemModels.boundaries(::VerosOceanSimulation) = ocean_boundaries

"""
$(SIGNATURES)

Assemble the ocean's surface fluxes from its `boundaries` and hand them to Veros: the wind and ice stress, and the
temperature and salinity fluxes.
"""
function EarthSystemModels.apply_boundaries!(ocean::VerosOceanSimulation, boundaries)
    storage = (u                       = ocean.fluxes.u,
               v                       = ocean.fluxes.v,
               u_coefficient           = nothing,
               v_coefficient           = nothing,
               T                       = ocean.fluxes.T,
               S                       = ocean.fluxes.S,
               η                       = nothing,
               freshwater_heat_content = nothing)

    assemble_ocean_fluxes!(storage, boundaries, ocean.area_fraction, ocean.grid, ocean.surface.T, nothing, ocean_constants(ocean))

    # Veros' surface arrays include its two halos on each side.
    nx  = pyconvert(Int, ocean.setup.state.settings.nx) + 4
    ny  = pyconvert(Int, ocean.setup.state.settings.ny) + 4
    ρᵒᶜ = reference_density(ocean)

    # The fluxes are positive upward, out of the ocean, and Veros takes them positive downward.
    set!(ocean, "surface_taux",      - ρᵒᶜ .* view(parent(ocean.fluxes.u), 1:nx, 1:ny, 1))
    set!(ocean, "surface_tauy",      - ρᵒᶜ .* view(parent(ocean.fluxes.v), 1:nx, 1:ny, 1))
    set!(ocean, "forc_temp_surface", - view(parent(ocean.fluxes.T), 1:nx, 1:ny, 1))
    set!(ocean, "forc_salt_surface", - view(parent(ocean.fluxes.S), 1:nx, 1:ny, 1))

    return nothing
end
