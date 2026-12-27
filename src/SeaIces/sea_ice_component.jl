#####
##### A ClimaSeaIce sea ice as a component of an Earth system model
#####

using ClimaSeaIce.SeaIceDynamics: implicit_τx_coefficient, implicit_τy_coefficient, x_momentum_stress, y_momentum_stress
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Operators: ℑxᶠᵃᵃ, ℑyᵃᶠᵃ
using Thermodynamics: Thermodynamics as AtmosphericThermodynamics

using ..EarthSystemModels: AtmosphereSurfaceFluxes, IceSurface, SeaIceOceanFluxes, ThreeEquationHeatFlux, DegreesCelsius,
                           surface_radiative_properties, convert_from_kelvin, store!
using ..EarthSystemModels.InterfaceComputations: ImpureSaturationSpecificHumidity, RelativeVelocity, SkinTemperature,
                                                 atmosphere_sea_ice_similarity_theory
using ..Oceans: OceananigansModelSimulations

const SeaIceSimulation = Simulation{<:SeaIceModel}

function top_thermodynamics(model)
    if isnothing(model.snow_thermodynamics)
        return model.ice_thermodynamics
    else
        return model.snow_thermodynamics
    end
end

#####
##### What the ice presents
#####

# The ice's stress on the ocean per ice area, the explicit part `τ = −λ uⁱ` of its drag, and the implicit coefficient
# `λ = ρ Cᴰ |uᵒ − uⁱ|`, from the ocean velocity it used in its last step. The friction velocity under the ice reads the
# square of the whole stress `λ (uᵒ − uⁱ)`.
@inline x_ice_stress(i, j, k, grid, τ, clock, fields)         = - implicit_τx_coefficient(i, j, k, grid, τ, clock, fields) * @inbounds fields.u[i, j, k]
@inline y_ice_stress(i, j, k, grid, τ, clock, fields)         = - implicit_τy_coefficient(i, j, k, grid, τ, clock, fields) * @inbounds fields.v[i, j, k]
@inline x_ice_stress_squared(i, j, k, grid, τ, clock, fields) = x_momentum_stress(i, j, k, grid, τ, clock, fields)^2
@inline y_ice_stress_squared(i, j, k, grid, τ, clock, fields) = y_momentum_stress(i, j, k, grid, τ, clock, fields)^2

@inline ice_momentum_squared(i, j, k, grid, args...) = ℑxᶜᵃᵃ(i, j, k, grid, x_ice_stress_squared, args...) +
                                                       ℑyᵃᶜᵃ(i, j, k, grid, y_ice_stress_squared, args...)

# Per water area, the area the ice lies within: times its concentration at the face.
@inline per_water_area(i, j, k, grid, ℑ, ℵ, value, args...) = value(i, j, k, grid, args...) * ℑ(i, j, k, grid, ℵ)

ice_ocean_stress(::Nothing, model) = NamedTuple()

function ice_ocean_stress(dynamics, model)
    τ      = dynamics.external_momentum_stresses.bottom
    grid   = model.grid
    ℵ      = model.ice_concentration
    fields = (u = model.velocities.u,
              v = model.velocities.v,
              h = model.ice_thickness,
              ℵ = ℵ)
    args   = (τ, model.clock, fields)

    # Fields, computed at the coupling point before the ice receives the next ocean velocity. Their halos are not filled:
    # the ocean reads them at its interior faces.
    return (x_ice_stress             = Field(KernelFunctionOperation{Face, Center, Nothing}(per_water_area, grid, ℑxᶠᵃᵃ, ℵ, x_ice_stress,            args...); boundary_conditions = nothing),
            y_ice_stress             = Field(KernelFunctionOperation{Center, Face, Nothing}(per_water_area, grid, ℑyᵃᶠᵃ, ℵ, y_ice_stress,            args...); boundary_conditions = nothing),
            x_ice_stress_coefficient = Field(KernelFunctionOperation{Face, Center, Nothing}(per_water_area, grid, ℑxᶠᵃᵃ, ℵ, implicit_τx_coefficient, args...); boundary_conditions = nothing),
            y_ice_stress_coefficient = Field(KernelFunctionOperation{Center, Face, Nothing}(per_water_area, grid, ℑyᵃᶠᵃ, ℵ, implicit_τy_coefficient, args...); boundary_conditions = nothing),
            ice_momentum_squared     = KernelFunctionOperation{Center, Center, Nothing}(ice_momentum_squared, grid, args...))
end

function EarthSystemModels.surface_state(sea_ice::SeaIceSimulation)
    model  = sea_ice.model
    phases = model.phase_transitions

    if isnothing(model.snow_thickness)
        snow_thickness = ZeroField(eltype(model.grid))
    else
        snow_thickness = model.snow_thickness
    end

    state  = (temperature                 = top_thermodynamics(model).top_surface_temperature,
              internal_temperature        = model.ice_thermodynamics.top_surface_temperature,
              salinity                    = model.tracers.S,
              ice_thickness               = model.ice_thickness,
              ice_consolidation_thickness = model.ice_consolidation_thickness,
              snow_thickness              = snow_thickness,
              liquidus                    = phases.liquidus,
              reference_latent_heat       = phases.reference_latent_heat,
              reference_density           = phases.density,
              heat_capacity               = phases.heat_capacity,
              temperature_units           = DegreesCelsius(),
              ice_mass_flux               = model.mass_fluxes.thermodynamics.ice,
              snow_mass_flux              = model.mass_fluxes.thermodynamics.snow,
              intercepted_snowfall        = model.mass_fluxes.intercepted_snowfall)

    return merge(state, ice_ocean_stress(model.dynamics, model), (; area_fraction = model.ice_concentration))
end

#####
##### What the ice receives
#####

# The ocean surface the ice dynamics read during their step: its velocity, for the drag, and its height, for the tilt.
ocean_surface(::Nothing) = ()
ocean_surface(dynamics)  = (:surface_layer_x_velocity, :surface_layer_y_velocity, :sea_surface_height)

EarthSystemModels.boundaries(sea_ice::SeaIceSimulation) =
    (atmosphere_sea_ice = (:sensible_heat,
                           :latent_heat,
                           :water_vapor,
                           :upwelling_longwave,
                           :absorbed_longwave,
                           :transmitted_shortwave,
                           :interface_temperature,
                           :x_wind_stress,
                           :y_wind_stress),
     sea_ice_ocean      = (:bottom_heat,),
     atmosphere         = (:snowfall,),
     ocean              = (:salinity, ocean_surface(sea_ice.model.dynamics)...))

top_stress(::Nothing) = (u = nothing, v = nothing)
top_stress(dynamics)  = dynamics.external_momentum_stresses.top

"""
$(SIGNATURES)

Assemble the ice's surface fluxes from its `boundaries`. The ice lies on an Oceananigans ocean, which covers each cell it
is active on, so the couplings' fluxes, per unit area of the cell, are per unit area of the water.
"""
function EarthSystemModels.apply_boundaries!(sea_ice::SeaIceSimulation, boundaries)
    model   = sea_ice.model
    grid    = model.grid
    storage = (top_heat    = model.external_heat_fluxes.top,
               bottom_heat = model.external_heat_fluxes.bottom,
               snowfall    = model.snowfall,
               sublimation = model.sublimation,
               temperature = top_thermodynamics(model).top_surface_temperature,
               stress      = top_stress(model.dynamics))

    launch!(architecture(grid), grid, :xy, _assemble_sea_ice_fluxes!, storage, boundaries, model.ice_concentration, grid)
    set_ocean_surface!(model.dynamics, boundaries.ocean)
    set_ocean_salinity!(model.ice_thermodynamics.heat_boundary_conditions.bottom, boundaries.ocean)

    return nothing
end

set_ocean_surface!(::Nothing, ocean) = nothing

function set_ocean_surface!(dynamics, ocean)
    τₒ = dynamics.external_momentum_stresses.bottom
    set!(τₒ.uₑ₀, ocean.surface_layer_x_velocity)
    set!(τₒ.vₑ₀, ocean.surface_layer_y_velocity)

    # An ice without a surface tilt holds a `ZeroField` for the ocean's surface height.
    if !(dynamics.free_surface.η₀ isa ZeroField)
        set!(dynamics.free_surface.η₀, ocean.sea_surface_height)
    end

    return nothing
end

set_ocean_salinity!(bottom_heat_boundary_condition, ocean) = nothing
set_ocean_salinity!(condition::IceWaterThermalEquilibrium{<:Field}, ocean) = set!(condition.salinity, ocean.salinity)

# The top stress arrives as a cell mean; the ice takes it per ice area.
@inline per_ice_area(τ̄, ℵ) = ifelse(ℵ > 0, τ̄ / ℵ, zero(τ̄))

# Without an atmosphere above, nothing sets the ice's surface temperature.
@inline set_temperature!(T, i, j, ::ZeroField, inactive) = nothing
@inline set_temperature!(T, i, j, Tⁱⁿ,        inactive) =
    @inbounds T[i, j, 1] = ifelse(inactive, zero(eltype(T)), convert_from_kelvin(DegreesCelsius(), Tⁱⁿ[i, j, 1]))

@kernel function _assemble_sea_ice_fluxes!(storage, received, ℵ, grid)
    i, j     = @index(Global, NTuple)
    inactive = inactive_node(i, j, size(grid, 3), grid, Center(), Center(), Center())

    atmosphere_sea_ice = received.atmosphere_sea_ice

    @inbounds begin
        𝒬                            = atmosphere_sea_ice.sensible_heat[i, j, 1] + atmosphere_sea_ice.latent_heat[i, j, 1] +
                                       atmosphere_sea_ice.upwelling_longwave[i, j, 1] +
                                       atmosphere_sea_ice.absorbed_longwave[i, j, 1] +
                                       atmosphere_sea_ice.transmitted_shortwave[i, j, 1]
        storage.top_heat[i, j, 1]    = ifelse(inactive, zero(grid), 𝒬)
        storage.snowfall[i, j, 1]    = ifelse(inactive, zero(grid), received.atmosphere.snowfall[i, j, 1])
        storage.sublimation[i, j, 1] = ifelse(inactive, zero(grid), per_ice_area(atmosphere_sea_ice.water_vapor[i, j, 1], ℵ[i, j, 1]))
        storage.bottom_heat[i, j, 1] = ifelse(inactive, zero(grid), received.sea_ice_ocean.bottom_heat[i, j, 1])
    end

    τˣ = per_ice_area(ℑxᶠᵃᵃ(i, j, 1, grid, atmosphere_sea_ice.x_wind_stress), ℑxᶠᵃᵃ(i, j, 1, grid, ℵ))
    τʸ = per_ice_area(ℑyᵃᶠᵃ(i, j, 1, grid, atmosphere_sea_ice.y_wind_stress), ℑyᵃᶠᵃ(i, j, 1, grid, ℵ))

    store!(storage.stress.u, i, j, ifelse(inactive, zero(grid), τˣ))
    store!(storage.stress.v, i, j, ifelse(inactive, zero(grid), τʸ))
    set_temperature!(storage.temperature, i, j, atmosphere_sea_ice.interface_temperature, inactive)
end

#####
##### The ice's couplings
#####

function default_ice_temperature(model)
    ice_flux = model.ice_thermodynamics.internal_heat_flux
    snow     = model.snow_thermodynamics
    if isnothing(snow)
        internal_flux = ice_flux
    else
        internal_flux = IceSnowConductiveFlux(snow.internal_heat_flux, ice_flux)
    end
    return SkinTemperature(internal_flux)
end

function EarthSystemModels.default_formulation(::Val{:atmosphere_sea_ice}, atmosphere, sea_ice::SeaIceSimulation)
    FT                   = eltype(sea_ice.model.grid)
    radiative_properties = surface_radiative_properties(atmosphere, IceSurface())
    interface_state      = (temperature       = default_ice_temperature(sea_ice.model),
                            specific_humidity = ImpureSaturationSpecificHumidity(AtmosphericThermodynamics.Ice()))

    return AtmosphereSurfaceFluxes(IceSurface(), atmosphere_sea_ice_similarity_theory(FT), interface_state,
                                   RelativeVelocity(), radiative_properties)
end

function EarthSystemModels.ThreeEquationHeatFlux(sea_ice::SeaIceSimulation, FT::DataType = eltype(sea_ice.model.grid);
                                                 heat_transfer_coefficient = 0.0095,
                                                 salt_transfer_coefficient = heat_transfer_coefficient / 35,
                                                 friction_velocity = convert(FT, 0.002))

    conductive_flux = sea_ice.model.ice_thermodynamics.internal_heat_flux

    return ThreeEquationHeatFlux(conductive_flux,
                                 convert(FT, heat_transfer_coefficient),
                                 convert(FT, salt_transfer_coefficient),
                                 friction_velocity)
end

EarthSystemModels.default_formulation(::Val{:sea_ice_ocean}, sea_ice::SeaIceSimulation, ocean::OceananigansModelSimulations) =
    SeaIceOceanFluxes(ThreeEquationHeatFlux(sea_ice))
