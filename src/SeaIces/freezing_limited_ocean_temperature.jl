using ClimaSeaIce.SeaIceThermodynamics: LinearLiquidus

using ..EarthSystemModels: EarthSystemModels, EarthSystemModel, NoSeaIceInterface, ocean_frazil,
                          ocean_temperature, ocean_salinity, _above_freezing_ocean_temperature!
using ..Oceans: Frazil, add_frazil!
using ..EarthSystemModels.InterfaceComputations: InterfaceComputations

#####
##### A workaround when you don't have a sea ice model
#####

struct FreezingLimitedOceanTemperature{L, F}
    liquidus    :: L
    frazil_heat :: F
end

"""
$(SIGNATURES)

The minimal possible sea ice representation, clipping the temperature below to the freezing point.
Not really a "model" per se, however, it is the most simple way to make sure that temperature
does not dip below freezing.

The melting temperature is a function of salinity and depth and is controlled by the `liquidus`.
The clipping is the ocean's [`Frazil`](@ref); an ocean without one gets one with `liquidus`.
"""
FreezingLimitedOceanTemperature(FT::DataType=Oceananigans.defaults.FloatType; liquidus=LinearLiquidus(FT)) =
    FreezingLimitedOceanTemperature(liquidus, nothing)

const FreezingLimitedEarthSystemModel = EarthSystemModel{R, A, L, <:FreezingLimitedOceanTemperature, O, <:NoSeaIceInterface} where {R, A, L, O}

function EarthSystemModels.materialize_sea_ice!(sea_ice::FreezingLimitedOceanTemperature, ocean::Simulation)
    isnothing(ocean_frazil(ocean)) && add_frazil!(ocean, Frazil(sea_ice.liquidus, nothing))
    frazil = ocean_frazil(ocean)
    return FreezingLimitedOceanTemperature(frazil.liquidus, frazil.heat)
end

# An ocean without a three-dimensional temperature has nothing to clip
EarthSystemModels.materialize_sea_ice!(sea_ice::FreezingLimitedOceanTemperature, ocean) =
    FreezingLimitedOceanTemperature(sea_ice.liquidus, ZeroField())

EarthSystemModels.materialize_sea_ice!(sea_ice::FreezingLimitedOceanTemperature, ::Nothing) = sea_ice

# Extend interface methods to work with a `FreezingLimitedOceanTemperature`
EarthSystemModels.sea_ice_concentration(::FreezingLimitedOceanTemperature) = ZeroField()
EarthSystemModels.sea_ice_thickness(::FreezingLimitedOceanTemperature) = ZeroField()
EarthSystemModels.intercepted_snowfall(::FreezingLimitedOceanTemperature) = ZeroField()

# does not matter
EarthSystemModels.reference_density(::FreezingLimitedOceanTemperature) = 0
EarthSystemModels.heat_capacity(::FreezingLimitedOceanTemperature) = 0
Oceananigans.TimeSteppers.time_step!(::FreezingLimitedOceanTemperature, Δt) = nothing
Oceananigans.Simulations.reset_clock!(::FreezingLimitedOceanTemperature) = nothing

# The ocean's Frazil limits the temperature during time stepping; this clips the initial state
function EarthSystemModels.above_freezing_ocean_temperature!(ocean::Simulation, grid, sea_ice::FreezingLimitedOceanTemperature)
    Tᵒᶜ = ocean_temperature(ocean)
    Sᵒᶜ = ocean_salinity(ocean)
    launch!(architecture(grid), grid, :xy, _above_freezing_ocean_temperature!, Tᵒᶜ, grid, Sᵒᶜ, ZeroField(), sea_ice.liquidus)
    fill_halo_regions!(Tᵒᶜ, ocean.model.clock, Oceananigans.fields(ocean.model))
    return nothing
end

EarthSystemModels.above_freezing_ocean_temperature!(ocean, grid, ::FreezingLimitedOceanTemperature) = nothing

# No atmosphere-sea ice or sea ice-ocean interface for FreezingLimitedOceanTemperature
InterfaceComputations.default_ai_temperature(::FreezingLimitedOceanTemperature) = nothing
InterfaceComputations.ThreeEquationHeatFlux(::FreezingLimitedOceanTemperature) = nothing
InterfaceComputations.atmosphere_sea_ice_interface(grid, atmos, ::FreezingLimitedOceanTemperature, args...) = nothing
InterfaceComputations.atmosphere_sea_ice_interface(grid, ::Nothing, ::FreezingLimitedOceanTemperature, args...) = nothing
InterfaceComputations.sea_ice_ocean_interface(grid, ::FreezingLimitedOceanTemperature, ocean, flux_formulation; kwargs...) = nothing
InterfaceComputations.sea_ice_ocean_interface(grid, ::FreezingLimitedOceanTemperature, ::Nothing, flux_formulation; kwargs...) = nothing
InterfaceComputations.sea_ice_ocean_interface(grid, ::FreezingLimitedOceanTemperature, ocean, ::ThreeEquationHeatFlux; kwargs...) = nothing
InterfaceComputations.sea_ice_ocean_interface(grid, ::FreezingLimitedOceanTemperature, ::Nothing, ::ThreeEquationHeatFlux; kwargs...) = nothing

InterfaceComputations.net_fluxes(::FreezingLimitedOceanTemperature) = nothing

const OnlyOceanwithFreezingLimited      = EarthSystemModel{<:Any, <:Nothing, <:Any, <:FreezingLimitedOceanTemperature, <:Any}
const OnlyAtmospherewithFreezingLimited = EarthSystemModel{<:Any, <:Any,     <:Any, <:FreezingLimitedOceanTemperature, <:Nothing}
const SingleComponentPlusFreezingLimited = Union{OnlyAtmospherewithFreezingLimited, OnlyOceanwithFreezingLimited}

# Also for the ocean nothing really happens here
EarthSystemModels.update_net_fluxes!(::SingleComponentPlusFreezingLimited, ocean::Simulation{<:HydrostaticFreeSurfaceModel}) = nothing

# No need to compute fluxes for this "sea ice model"
InterfaceComputations.compute_atmosphere_sea_ice_fluxes!(cm::FreezingLimitedEarthSystemModel) = nothing

# The ocean's Frazil computes the frazil heat flux at the end of its step
InterfaceComputations.compute_sea_ice_ocean_fluxes!(cm::FreezingLimitedEarthSystemModel) = nothing

Base.summary(::FreezingLimitedOceanTemperature) = "FreezingLimitedOceanTemperature"

function Base.show(io::IO, sea_ice::FreezingLimitedOceanTemperature)
    print(io, summary(sea_ice), "\n")
    print(io, "├── liquidus: ", summary(sea_ice.liquidus), "\n")
    print(io, "└── frazil_heat: ", summary(sea_ice.frazil_heat))
end

#####
##### Checkpointing (not needed for FreezingLimitedOceanTemperature)
#####

Oceananigans.prognostic_state(::FreezingLimitedOceanTemperature) = nothing
Oceananigans.restore_prognostic_state!(flt::FreezingLimitedOceanTemperature, state) = flt
Oceananigans.restore_prognostic_state!(flt::FreezingLimitedOceanTemperature, ::Nothing) = flt
