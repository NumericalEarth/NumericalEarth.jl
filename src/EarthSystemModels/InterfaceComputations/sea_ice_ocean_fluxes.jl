using Oceananigans.Grids: znode, rnode
using Oceananigans.ImmersedBoundaries: ImmersedTopIBG, top_height
using ClimaSeaIce.SeaIceDynamics: implicit_τx_coefficient, implicit_τy_coefficient, update_external_stress!

using ..EarthSystemModels: ocean_temperature, ocean_salinity

#####
##### The temperature the ice meltwater carries into the ocean
#####

"""
    ZeroHeatContentMeltwater()

Ice meltwater joins the ocean carrying no heat content, that is, at Conservative Temperature 0.

This is the energy-conserving choice for `ClimaSeaIce`, which melts and grows ice with a constant
latent heat measured at 0 (`ℰ = ρⁱ reference_latent_heat`, since ClimaSeaIce.jl#186). The heat the
ocean gives the ice, `𝒬ⁱᵒ`, is exactly what turns the ice into water at 0, so the water must arrive
at 0 for the total heat of ocean plus ice to stay the same.
"""
struct ZeroHeatContentMeltwater end

"""
    InterfaceTemperatureMeltwater()

Ice meltwater joins the ocean at the interface temperature `Tᵦ`. This matches a sea-ice model whose
latent heat is evaluated at the interface temperature, so that basal melt produces liquid at `Tᵦ`
rather than at 0. The same holds when freezing: water leaving the ocean to form ice leaves at `Tᵦ`.

`ClimaSeaIce` now uses a constant latent heat measured at 0 (ClimaSeaIce.jl#186). With that model,
this option does not conserve energy: the ocean loses an extra `ρᵒᶜ cᵒᶜ |Tᵦ|` per unit volume of basal
melt, about 0.23 W m⁻² per m yr⁻¹. Use [`ZeroHeatContentMeltwater`](@ref) with `ClimaSeaIce`.

Only the ocean-driven basal melt rate `q` of the interface heat balance is affected. Top melt forms at
the surface melting temperature, near 0.
"""
struct InterfaceTemperatureMeltwater end

"""
$(TYPEDSIGNATURES)

The ocean-side heat-content flux carried by ice meltwater, given the interface temperature `Tᵦ` and the
ice-only volume flux `Jʷⁱ`. Enters `Jᴴ`, which the temperature boundary condition subtracts from the
ambient carry `Tᴺ Jʷ`, so returning `Tᵦ Jʷⁱ` delivers the ice water at `Tᵦ` and returning zero delivers
it at Conservative Temperature 0.
"""
@inline meltwater_heat_content(::ZeroHeatContentMeltwater, Tᵦ, Jʷⁱ) = zero(Jʷⁱ)
@inline meltwater_heat_content(::InterfaceTemperatureMeltwater, Tᵦ, Jʷⁱ) = Tᵦ * Jʷⁱ


"""
    compute_sea_ice_ocean_fluxes!(coupled_model)

Compute heat, salt, and momentum fluxes at the sea ice-ocean interface.

This function computes:
- Interface heat flux: heat flux from ocean to ice, computed using the specified formulation
- Salt flux: salt exchange due to ice growth/melt
- Momentum stresses: ice-ocean momentum transfer

The interface heat flux formulation is determined by `coupled_model.interfaces.sea_ice_ocean_interface.flux_formulation`.
"""
function compute_sea_ice_ocean_fluxes!(coupled_model)
    interface = coupled_model.interfaces.sea_ice_ocean_interface
    isnothing(interface) && return nothing

    ocean = coupled_model.ocean
    sea_ice = coupled_model.sea_ice
    ocean_properties = coupled_model.interfaces.ocean_properties

    compute_sea_ice_ocean_fluxes!(interface, ocean, sea_ice, ocean_properties)

    return nothing
end

function compute_sea_ice_ocean_fluxes!(interface, ocean, sea_ice, ocean_properties)
    Tᵒᶜ = ocean_temperature(ocean)
    Sᵒᶜ = ocean_salinity(ocean)
    Sˢⁱ = sea_ice.model.tracers.S
    ℵˢⁱ = sea_ice.model.ice_concentration
    hˢⁱ = sea_ice.model.ice_thickness
    hc = sea_ice.model.ice_consolidation_thickness

    phase_transitions = sea_ice.model.phase_transitions
    liquidus = phase_transitions.liquidus
    L = phase_transitions.reference_latent_heat

    grid = sea_ice.model.grid
    clock = sea_ice.model.clock
    arch = architecture(grid)

    uˢⁱ, vˢⁱ = sea_ice.model.velocities
    dynamics = sea_ice.model.dynamics

    # Get interface data
    fluxes = interface.fluxes
    flux_formulation = interface.flux_formulation
    Tⁱⁿ = interface.temperature
    Sⁱⁿ = interface.salinity

    # Mass the ice/snow exchanged with the ocean during the previous sea-ice step
    mass_fluxes = sea_ice.model.mass_fluxes.thermodynamics

    if !isnothing(dynamics)
        kernel_parameters = interface_kernel_parameters(grid)
        τₛ = dynamics.external_momentum_stresses.bottom
        update_external_stress!(τₛ, grid)
        @apply_regionally launch!(arch, grid, kernel_parameters, _compute_sea_ice_ocean_stress!,
                                  fluxes, grid, clock, hˢⁱ, ℵˢⁱ, uˢⁱ, vˢⁱ, τₛ)
    else
        τₛ = nothing
    end

    @apply_regionally launch!(arch, grid, :xy, _compute_sea_ice_ocean_fluxes!,
                              flux_formulation, fluxes, Tⁱⁿ, Sⁱⁿ, grid, clock,
                              hˢⁱ, hc, ℵˢⁱ, Sˢⁱ, Tᵒᶜ, Sᵒᶜ, uˢⁱ, vˢⁱ, τₛ,
                              liquidus, ocean_properties, L, mass_fluxes.ice, mass_fluxes.snow,
                              interface.meltwater_enthalpy)

    return nothing
end

@kernel function _compute_sea_ice_ocean_stress!(fluxes,
                                                grid,
                                                clock,
                                                ice_thickness,
                                                ice_concentration,
                                                sea_ice_u_velocity,
                                                sea_ice_v_velocity,
                                                sea_ice_ocean_stress)
    i, j = @index(Global, NTuple)

    τˣ = fluxes.x_momentum
    τʸ = fluxes.y_momentum
    λˣ = fluxes.x_momentum_coefficient
    λʸ = fluxes.y_momentum_coefficient
    Nz = size(grid, 3)

    uˢⁱ = sea_ice_u_velocity
    vˢⁱ = sea_ice_v_velocity
    hˢⁱ = ice_thickness
    ℵˢⁱ = ice_concentration
    sea_ice_fields = (; u = uˢⁱ, v = vˢⁱ, h = hˢⁱ, ℵ = ℵˢⁱ)
    τₛ = sea_ice_ocean_stress

    # The drag ρₑ Cᴰ |Δu| (uᵒ - uⁱ) split into the implicit coefficient λ = ρₑ Cᴰ |Δu| and the explicit remainder Fₑ = -λ uⁱ.
    @inbounds begin
        λˣ[i, j, 1] = implicit_τx_coefficient(i, j, Nz, grid, τₛ, clock, sea_ice_fields)
        λʸ[i, j, 1] = implicit_τy_coefficient(i, j, Nz, grid, τₛ, clock, sea_ice_fields)
        τˣ[i, j, 1] = - λˣ[i, j, 1] * uˢⁱ[i, j, Nz]
        τʸ[i, j, 1] = - λʸ[i, j, 1] * vˢⁱ[i, j, Nz]
    end
end

@kernel function _compute_sea_ice_ocean_fluxes!(flux_formulation,
                                                fluxes,
                                                interface_temperature,
                                                interface_salinity,
                                                grid,
                                                clock,
                                                ice_thickness,
                                                ice_consolidation_thickness,
                                                ice_concentration,
                                                ice_salinity,
                                                ocean_temperature,
                                                ocean_salinity,
                                                sea_ice_u_velocity,
                                                sea_ice_v_velocity,
                                                sea_ice_ocean_stresses,
                                                liquidus,
                                                ocean_properties,
                                                latent_heat,
                                                ice_ocean_mass_flux,
                                                snow_ocean_mass_flux,
                                                meltwater_enthalpy)

    i, j = @index(Global, NTuple)
    Nz   = size(grid, 3)

    sea_ice_fields = (; u = sea_ice_u_velocity, v = sea_ice_v_velocity, h = ice_thickness, ℵ = ice_concentration)

    @inbounds begin
        ice = (salinity                    = ice_salinity[i, j, 1],
               ice_thickness               = ice_thickness[i, j, 1],
               ice_consolidation_thickness = ice_consolidation_thickness[i, j, 1],
               area_fraction               = ice_concentration[i, j, 1],
               internal_temperature        = extract_internal_temperature(flux_formulation, i, j),
               liquidus                    = liquidus,
               reference_latent_heat       = latent_heat,
               ice_mass_flux               = ice_ocean_mass_flux[i, j, 1],
               snow_mass_flux              = snow_ocean_mass_flux[i, j, 1],
               ice_momentum_squared        = ice_momentum_squared(i, j, Nz, grid, sea_ice_ocean_stresses, clock, sea_ice_fields))

        ocean = merge(ocean_properties, (conservative_temperature = ocean_temperature[i, j, Nz],
                                         salinity                 = ocean_salinity[i, j, Nz]))
    end

    zᵈ      = znode(i, j, Nz + 1, grid, Center(), Center(), Face())
    outputs = interface_fluxes(flux_formulation, meltwater_enthalpy, (upper = ice, lower = ocean), zᵈ)

    @inbounds begin
        fluxes.interface_heat[i, j, 1]          = outputs.interface_heat
        fluxes.freshwater[i, j, 1]              = outputs.freshwater
        fluxes.salt[i, j, 1]                    = outputs.salt
        fluxes.freshwater_heat_content[i, j, 1] = outputs.freshwater_heat_content
    end

    store_interface_state!(flux_formulation,
                           interface_temperature,
                           interface_salinity,
                           i, j,
                           outputs.interface_temperature,
                           outputs.interface_salinity)
end

"""
$(SIGNATURES)

The fluxes between sea ice and the ocean below it at one point, by `heat_flux` (`IceBathHeatFlux` or
`ThreeEquationHeatFlux`) with the ice's liquidus at height `zᵈ`, from the ice's values `inputs.upper` and the ocean's
`inputs.lower`: the `interface_heat` per unit area of ice (W m⁻², positive from the ocean into the ice); the
`freshwater` the ice and snow give the ocean (m s⁻¹) and the `salt` the ice's mass flux carries; the
`freshwater_heat_content` of the bottom meltwater at the temperature of `meltwater_enthalpy`; the
`interface_temperature` (°C) and `interface_salinity`.
"""
@inline function interface_fluxes(heat_flux::Union{IceBathHeatFlux, ThreeEquationHeatFlux}, meltwater_enthalpy, inputs, zᵈ)
    ice   = inputs.upper
    ocean = inputs.lower
    ρᵒᶜ   = ocean.reference_density
    ℵˢⁱ   = ice.area_fraction
    Sˢⁱ   = ice.salinity
    u★    = friction_velocity(heat_flux.friction_velocity, ice, ρᵒᶜ)

    ice_state   = (S  = Sˢⁱ,
                   h  = ice.ice_thickness,
                   hc = ice.ice_consolidation_thickness,
                   ℵ  = ℵˢⁱ,
                   T  = ice.internal_temperature)
    ocean_state = (T = ocean.conservative_temperature,
                   S = ocean.salinity)

    𝒬ⁱᵒ, Tb, Sb, q = ice_ocean_interface_heat_flux(heat_flux,
                                                   ocean_state,
                                                   ice_state,
                                                   ice.liquidus,
                                                   zᵈ,
                                                   ocean,
                                                   ice.reference_latent_heat,
                                                   u★)

    Eᵢ = ice.ice_mass_flux
    Eₛ = ice.snow_mass_flux

    # q is per unit area of ice
    return (interface_heat          = 𝒬ⁱᵒ,
            freshwater              = - (Eᵢ + Eₛ) / ρᵒᶜ,
            salt                    = Eᵢ * Sˢⁱ / ρᵒᶜ,
            freshwater_heat_content = meltwater_heat_content(meltwater_enthalpy, Tb, ℵˢⁱ * q / ρᵒᶜ),
            interface_temperature   = Tb,
            interface_salinity      = Sb)
end

# TODO: move to Oceananigans
@inline immersed_top_height(i, j, grid) = rnode(i, j, grid.Nz+1, grid, Center(), Center(), Face())
@inline immersed_top_height(i, j, ibg::ImmersedTopIBG) = top_height(i, j, ibg)
