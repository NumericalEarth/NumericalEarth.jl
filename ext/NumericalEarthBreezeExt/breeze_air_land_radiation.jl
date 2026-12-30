#####
##### Surface coupling for the Breeze RRTMGP `RadiativeTransferModel`.
#####

using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Fields: ConstantField
using Oceananigans.Grids: Center
using NumericalEarth.DataWrangling: stateindex
using NumericalEarth.NestedModels: NestedModel
using NumericalEarth.EarthSystemModels: EarthSystemModel, component_model, surface_radiative_properties,
                                        materialize_earth_system_surface_properties, surface_temperature
using NumericalEarth.EarthSystemModels.InterfaceComputations: radiative_surface, radiative_properties,
                                                              initialize_land_interface!, initialize_ocean_interface!,
                                                              update_surface_temperature!, WaterSurface, LandSurface
using NumericalEarth.Radiations: SurfaceRadiationProperties, default_stefan_boltzmann_constant

const BreezeRTM = Breeze.RadiativeTransferModel
const GrayBreezeRTM = Breeze.RadiativeTransferModel{<:Number, <:Any, <:Any, Nothing}
const NestedBreezeAtmosphereSim = Simulation{<:NestedModel{<:Any, <:BreezeAtmosphereSim}}

radiative_transfer_model(atmosphere::BreezeAtmosphereSim) = atmosphere.model.radiation
radiative_transfer_model(atmosphere::NestedBreezeAtmosphereSim) = radiative_transfer_model(atmosphere.model.child)

# At iteration 0 the radiative transfer model solves again over the coupled surface, before the first fluxes.
function Oceananigans.initialize!(model::EarthSystemModel{<:Union{BreezeAtmosphereSim, NestedBreezeAtmosphereSim}})
    Oceananigans.initialize!(model.interfaces.exchanger, model)
    rtm = radiative_transfer_model(model.atmosphere)
    if model.clock.iteration == 0 && rtm isa BreezeRTM
        initialize_land_interface!(model)
        initialize_ocean_interface!(model)
        update_surface_temperature!(model)
        set_surface_temperature!(rtm, model.interfaces)
        update_state!(component_model(model.atmosphere); compute_tendencies=false)
    end
    return nothing
end

# The radiative transfer model radiates at the temperature of the coupled surface, written at each coupling point: the
# land's, blended with the ocean's through the land's optics where they share a column, or the ocean's.
set_surface_temperature!(radiation, interfaces) = nothing

set_surface_temperature!(rtm::BreezeRTM, interfaces) =
    set!(rtm.surface_radiation.surface_temperature, radiating_temperature(interfaces.atmosphere_land_interface, interfaces))

radiating_temperature(::Nothing, interfaces) = surface_temperature(interfaces)

function radiating_temperature(land, interfaces)
    optics = radiative_properties(land)
    return radiative_surface(interfaces, optics.albedo, optics.albedo, optics.emissivity).temperature
end

function NumericalEarth.EarthSystemModels.materialize_earth_system_surface_properties(atmosphere::BreezeAtmosphereSim, interfaces)
    radiation = materialize_earth_system_surface_properties(atmosphere.model.radiation, interfaces)
    radiation === atmosphere.model.radiation && return atmosphere
    return @set atmosphere.model.radiation = radiation
end

function NumericalEarth.EarthSystemModels.materialize_earth_system_surface_properties(atmosphere::NestedBreezeAtmosphereSim, interfaces)
    nest  = atmosphere.model
    child = materialize_earth_system_surface_properties(nest.child, interfaces)
    child === nest.child && return atmosphere
    return Simulation(NestedModel(nest.parent, child, nest.exchanger); Δt = atmosphere.Δt, verbose = atmosphere.verbose)
end

# A canopy column reflects αʳᵃᵈ with unit emissivity; any other land, and the ocean where it shares the column,
# radiates through the configured optics.
function NumericalEarth.EarthSystemModels.materialize_earth_system_surface_properties(rtm::BreezeRTM, interfaces)
    isnothing(interfaces.atmosphere_sea_ice_interface) ||
        throw(ArgumentError("a Breeze radiative transfer model cannot be coupled to sea ice"))

    isnothing(interfaces.atmosphere_land_interface) && return rtm

    surface = radiative_surface(interfaces, rtm.surface_radiation.direct_surface_albedo,
                                rtm.surface_radiation.diffuse_surface_albedo,
                                rtm.surface_radiation.surface_emissivity)
    emissivity = surface.emissivity isa Number ? ConstantField(surface.emissivity) : surface.emissivity
    return @set rtm.surface_radiation = Breeze.AtmosphereModels.SurfaceRadiation(
        rtm.surface_radiation.surface_temperature, emissivity, surface.direct_albedo, surface.diffuse_albedo)
end

# The land and the ocean take the configured optics of the radiative transfer model, read before the coupled model binds
# its surface.
NumericalEarth.EarthSystemModels.surface_radiative_properties(atmosphere::BreezeAtmosphere, surface) =
    surface_radiative_properties(atmosphere.radiation, surface)

NumericalEarth.EarthSystemModels.surface_radiative_properties(atmosphere::BreezeAtmosphereSim, surface) =
    surface_radiative_properties(component_model(atmosphere), surface)

NumericalEarth.EarthSystemModels.surface_radiative_properties(rtm::BreezeRTM, ::Union{WaterSurface, LandSurface}) =
    SurfaceRadiationProperties(blue_sky_albedo(rtm), rtm.surface_radiation.surface_emissivity)

# σ is NumericalEarth's default: Breeze's `stefan_bolzmann_constant` is not reachable from the
# model, so land emission pairs with atmospheric absorption only while Breeze keeps that default.
NumericalEarth.EarthSystemModels.surface_state(atmosphere::BreezeAtmosphere) =
    (; stefan_boltzmann_constant = convert(eltype(atmosphere.grid), default_stefan_boltzmann_constant))

NumericalEarth.EarthSystemModels.surface_state(atmosphere::BreezeAtmosphereSim) =
    NumericalEarth.EarthSystemModels.surface_state(component_model(atmosphere))

# Gray optics transmits the direct beam only.
blue_sky_albedo(rtm::GrayBreezeRTM) = rtm.surface_radiation.direct_surface_albedo

# Two-stream optics reflect the direct and diffuse beams with their own albedos;
# their blend is the ratio of upwelling to downwelling shortwave at the surface face k = 1.
blue_sky_albedo(rtm::BreezeRTM) =
    KernelFunctionOperation{Center, Center, Nothing}(reflected_shortwave_fraction,
                                                     rtm.downwelling_shortwave_flux.grid,
                                                     rtm.upwelling_shortwave_flux,
                                                     rtm.downwelling_shortwave_flux)

@inline reflected_shortwave_fraction(i, j, k, grid, ℐꜛˢʷ, ℐꜜˢʷ) =
    @inbounds ifelse(ℐꜜˢʷ[i, j, 1] < 0, - ℐꜛˢʷ[i, j, 1] / ℐꜜˢʷ[i, j, 1], zero(grid))
