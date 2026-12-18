#####
##### Surface coupling for the Breeze RRTMGP `RadiativeTransferModel`.
#####

using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Fields: ConstantField, Field
using Oceananigans.Grids: Center
using NumericalEarth.EarthSystemModels.InterfaceComputations: radiative_surface
using NumericalEarth.DataWrangling: stateindex
using NumericalEarth.Radiations: SurfaceRadiationProperties, default_stefan_boltzmann_constant

const BreezeRTM = Breeze.RadiativeTransferModel
const GrayBreezeRTM = Breeze.RadiativeTransferModel{<:Number, <:Any, <:Any, Nothing}

# A canopy column radiates σ (Tʳᵃᵈ)⁴ and reflects αʳᵃᵈ; any other land, and the ocean where it shares
# the column, radiates at its interface temperature through the configured optics. Without land,
# a configured temperature is kept.
function NumericalEarth.EarthSystemModels.materialize_earth_system_surface_properties(rtm::BreezeRTM, interfaces)
    land = interfaces.atmosphere_land_interface
    if !isnothing(land)
        surface = radiative_surface(interfaces, rtm.surface_radiation.direct_surface_albedo,
                                    rtm.surface_radiation.diffuse_surface_albedo,
                                    rtm.surface_radiation.surface_emissivity)
        emissivity = surface.emissivity isa Number ? ConstantField(surface.emissivity) : surface.emissivity
        return @set rtm.surface_radiation = Breeze.AtmosphereModels.SurfaceRadiation(
            surface.temperature, emissivity, surface.direct_albedo, surface.diffuse_albedo)
    end

    !isnothing(rtm.surface_radiation.surface_temperature) && return rtm
    Tˢ = NumericalEarth.EarthSystemModels.surface_temperature(interfaces)
    isnothing(Tˢ) && return rtm
    return @set rtm.surface_radiation.surface_temperature = Tˢ
end

# The RTM's configured surface optics, which the land kernels read as the ground's. The blue-sky
# albedo is captured here, before the land's radiating surface replaces the RTM's albedos.
function NumericalEarth.EarthSystemModels.InterfaceComputations.ComponentExchanger(rtm::BreezeRTM, exchange_grid; kw...)
    ϵ = rtm.surface_radiation.surface_emissivity
    α = Field{Center, Center, Nothing}(exchange_grid)
    state = (; ℐꜜˢʷ = Field{Center, Center, Nothing}(exchange_grid),
               ℐꜜˡʷ = Field{Center, Center, Nothing}(exchange_grid),
               surface_properties = (; land = SurfaceRadiationProperties(α, ϵ)),
               configured_albedo = blue_sky_albedo(rtm))

    return ComponentExchanger(state, nothing)
end

# Downwelling fluxes are negative in both Breeze and the interface state.
@kernel function _interpolate_breeze_radiation_state!(state, ℐꜜˢʷ, ℐꜜˡʷ, albedo)
    i, j = @index(Global, NTuple)
    @inbounds begin
        state.ℐꜜˢʷ[i, j, 1] = ℐꜜˢʷ[i, j, 1]
        state.ℐꜜˡʷ[i, j, 1] = ℐꜜˡʷ[i, j, 1]
        state.surface_properties.land.albedo[i, j, 1] = stateindex(albedo, i, j, 1)
    end
end

function NumericalEarth.EarthSystemModels.interpolate_state!(exchanger, exchange_grid, rtm::BreezeRTM, coupled_model)
    state = exchanger.state

    launch!(architecture(exchange_grid), exchange_grid, :xy,
            _interpolate_breeze_radiation_state!,
            state,
            rtm.downwelling_shortwave_flux,
            rtm.downwelling_longwave_flux,
            state.configured_albedo)

    return nothing
end

# σ is NumericalEarth's default: Breeze's `stefan_bolzmann_constant` is not reachable from the
# model, so land emission pairs with atmospheric absorption only while Breeze keeps that default.
function NumericalEarth.EarthSystemModels.InterfaceComputations.kernel_radiation_properties(rtm::BreezeRTM, exchanger)
    FT = eltype(rtm.downwelling_shortwave_flux)
    return (σ = convert(FT, default_stefan_boltzmann_constant),
            surface_properties = exchanger.state.surface_properties)
end

# Gray optics transmits the direct beam only.
blue_sky_albedo(rtm::GrayBreezeRTM) = rtm.surface_radiation.direct_surface_albedo

# Two-stream optics reflect the direct and diffuse beams with their own albedos; where they differ,
# their blend is the ratio of upwelling to downwelling shortwave at the surface face k = 1.
function blue_sky_albedo(rtm::BreezeRTM)
    surface = rtm.surface_radiation
    surface.direct_surface_albedo === surface.diffuse_surface_albedo && return surface.direct_surface_albedo
    return KernelFunctionOperation{Center, Center, Nothing}(reflected_shortwave_fraction,
                                                            rtm.downwelling_shortwave_flux.grid,
                                                            rtm.upwelling_shortwave_flux,
                                                            rtm.downwelling_shortwave_flux)
end

@inline reflected_shortwave_fraction(i, j, k, grid, ℐꜛˢʷ, ℐꜜˢʷ) =
    @inbounds ifelse(ℐꜜˢʷ[i, j, 1] < 0, - ℐꜛˢʷ[i, j, 1] / ℐꜜˢʷ[i, j, 1], zero(grid))

# The air–sea analog: dispatch peels off no-ocean and prescribed-SST (no net fluxes) cases.
# A responsive ocean under a Breeze RTM raises a MethodError until its radiative heating
# is implemented.
NumericalEarth.EarthSystemModels.apply_air_sea_radiative_fluxes!(
        coupled_model :: NumericalEarth.EarthSystemModels.EarthSystemModel{<:BreezeRTM}) =
    apply_breeze_air_sea_radiative_fluxes!(coupled_model, coupled_model.ocean)

apply_breeze_air_sea_radiative_fluxes!(coupled_model, ::Nothing) = nothing

apply_breeze_air_sea_radiative_fluxes!(coupled_model, ocean) =
    apply_breeze_air_sea_radiative_fluxes!(coupled_model, ocean,
        NumericalEarth.EarthSystemModels.InterfaceComputations.net_fluxes(ocean))

apply_breeze_air_sea_radiative_fluxes!(coupled_model, ocean, ::Nothing) = nothing
