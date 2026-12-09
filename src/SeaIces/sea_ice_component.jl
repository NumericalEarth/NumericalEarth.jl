#####
##### A ClimaSeaIce sea ice as a component of an Earth system model
#####

using ClimaSeaIce.SeaIceDynamics: implicit_τx_coefficient, implicit_τy_coefficient
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Operators: ℑxᶠᵃᵃ, ℑyᵃᶠᵃ
using Thermodynamics: Thermodynamics as AtmosphericThermodynamics

using ..EarthSystemModels: AtmosphereSurfaceFluxes, IceSurface, SeaIceOceanFluxes, ThreeEquationHeatFlux, DegreesCelsius,
                           includes_atmosphere, spanning_radiative_properties, convert_from_kelvin, store!
using ..EarthSystemModels.InterfaceComputations: ImpureSaturationSpecificHumidity, RelativeVelocity, SkinTemperature,
                                                 atmosphere_sea_ice_similarity_theory
using ..Oceans: OceananigansModelSimulations

const SeaIceSimulation = Simulation{<:SeaIceModel}

top_thermodynamics(model) = isnothing(model.snow_thermodynamics) ? model.ice_thermodynamics : model.snow_thermodynamics

#####
##### What the ice presents
#####

# The ice's stress on the ocean per ice area, the explicit part `τ = −λ uⁱ` of its drag, and the implicit coefficient
# `λ = ρ Cᴰ |uᵒ − uⁱ|`, from the ocean velocity it receives at this coupling point.
@inline x_ice_stress(i, j, k, grid, τ, clock, fields)         = - implicit_τx_coefficient(i, j, k, grid, τ, clock, fields) * @inbounds fields.u[i, j, k]
@inline y_ice_stress(i, j, k, grid, τ, clock, fields)         = - implicit_τy_coefficient(i, j, k, grid, τ, clock, fields) * @inbounds fields.v[i, j, k]
@inline x_ice_stress_squared(i, j, k, grid, τ, clock, fields) = x_ice_stress(i, j, k, grid, τ, clock, fields)^2
@inline y_ice_stress_squared(i, j, k, grid, τ, clock, fields) = y_ice_stress(i, j, k, grid, τ, clock, fields)^2

@inline ice_momentum_squared(i, j, k, grid, args...) = ℑxᶜᵃᵃ(i, j, k, grid, x_ice_stress_squared, args...) +
                                                       ℑyᵃᶜᵃ(i, j, k, grid, y_ice_stress_squared, args...)

# Per water area, the area the ice lies within: times its concentration at the face.
@inline per_water_area(i, j, k, grid, ℑ, ℵ, value, args...) = value(i, j, k, grid, args...) * ℑ(i, j, k, grid, ℵ)

ice_ocean_stress(::Nothing, model) = NamedTuple()

function ice_ocean_stress(dynamics, model)
    τₒ     = dynamics.external_momentum_stresses.bottom
    τ      = SemiImplicitStress(τₒ.uₑ₀, τₒ.vₑ₀, τₒ.uₑ₀, τₒ.vₑ₀, τₒ.ρₑ, τₒ.Cᴰ)
    grid   = model.grid
    ℵ      = model.ice_concentration
    fields = (u = model.velocities.u,
              v = model.velocities.v,
              h = model.ice_thickness,
              ℵ = ℵ)
    args   = (τ, model.clock, fields)

    return (x_momentum             = KernelFunctionOperation{Face, Center, Nothing}(per_water_area, grid, ℑxᶠᵃᵃ, ℵ, x_ice_stress,            args...),
            y_momentum             = KernelFunctionOperation{Center, Face, Nothing}(per_water_area, grid, ℑyᵃᶠᵃ, ℵ, y_ice_stress,            args...),
            x_momentum_coefficient = KernelFunctionOperation{Face, Center, Nothing}(per_water_area, grid, ℑxᶠᵃᵃ, ℵ, implicit_τx_coefficient, args...),
            y_momentum_coefficient = KernelFunctionOperation{Center, Face, Nothing}(per_water_area, grid, ℑyᵃᶠᵃ, ℵ, implicit_τy_coefficient, args...),
            ice_momentum_squared   = KernelFunctionOperation{Center, Center, Nothing}(ice_momentum_squared, grid, args...))
end

function EarthSystemModels.surface_state(sea_ice::SeaIceSimulation)
    model  = sea_ice.model
    phases = model.phase_transitions
    state  = (temperature                 = top_thermodynamics(model).top_surface_temperature,
              internal_temperature        = model.ice_thermodynamics.top_surface_temperature,
              salinity                    = model.tracers.S,
              ice_thickness               = model.ice_thickness,
              ice_consolidation_thickness = model.ice_consolidation_thickness,
              snow_thickness              = something(model.snow_thickness, ZeroField(eltype(model.grid))),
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

# The ocean the dynamics read, filled into their source fields; without the ocean's surface tilt, no surface height.
ocean_below(::Nothing) = ()

function ocean_below(dynamics)
    τₒ = dynamics.external_momentum_stresses.bottom
    return (:surface_layer_x_velocity => τₒ.uₑ₀,
            :surface_layer_y_velocity => τₒ.vₑ₀,
            surface_height_source(dynamics.free_surface.η₀)...)
end

surface_height_source(::ZeroField) = ()
surface_height_source(η₀)          = (:surface_height => η₀,)

# The ocean salinity the ice's bottom reads, when the ice reads it from a field.
ocean_salinity(bottom_heat_boundary_condition)              = ()
ocean_salinity(bottom::IceWaterThermalEquilibrium{<:Field}) = (:salinity => bottom.salinity,)

# Its top fluxes are applied at once; what it reads of the ocean during its step is filled at the coupling point.
function EarthSystemModels.boundaries(sea_ice::SeaIceSimulation)
    model = sea_ice.model

    top = (:sensible_heat,
           :latent_heat,
           :upwelling_longwave,
           :absorbed_longwave,
           :transmitted_shortwave,
           :interface_temperature,
           :snowfall,
           :x_momentum => (Face(), Center(), nothing),
           :y_momentum => (Center(), Face(), nothing))

    bottom = (:bottom_heat,
              ocean_salinity(model.ice_thermodynamics.heat_boundary_conditions.bottom)...,
              ocean_below(model.dynamics)...)

    return (; top, bottom)
end

top_stress(::Nothing) = (u = nothing, v = nothing)
top_stress(dynamics)  = dynamics.external_momentum_stresses.top

function EarthSystemModels.apply_boundaries!(sea_ice::SeaIceSimulation, boundaries)
    model   = sea_ice.model
    grid    = model.grid
    storage = (top_heat    = model.external_heat_fluxes.top,
               bottom_heat = model.external_heat_fluxes.bottom,
               snowfall    = model.snowfall,
               temperature = top_thermodynamics(model).top_surface_temperature,
               stress      = top_stress(model.dynamics))

    launch!(architecture(grid), grid, :xy, _assemble_sea_ice_fluxes!, storage, boundaries.top, boundaries.bottom, model.ice_concentration, grid)

    return nothing
end

# The top stress arrives as a cell mean; the ice takes it per ice area.
@inline per_ice_area(τ̄, ℵ) = ifelse(ℵ > 0, τ̄ / ℵ, zero(τ̄))

# Without an atmosphere above, nothing sets the ice's surface temperature.
@inline set_temperature!(T, i, j, ::ZeroField, inactive) = nothing
@inline set_temperature!(T, i, j, Tⁱⁿ,        inactive) =
    @inbounds T[i, j, 1] = ifelse(inactive, zero(eltype(T)), convert_from_kelvin(DegreesCelsius(), Tⁱⁿ[i, j, 1]))

@kernel function _assemble_sea_ice_fluxes!(storage, top, bottom, ℵ, grid)
    i, j     = @index(Global, NTuple)
    inactive = inactive_node(i, j, size(grid, 3), grid, Center(), Center(), Center())

    @inbounds begin
        ΣQt = (top.sensible_heat[i, j, 1]      + top.latent_heat[i, j, 1]) +
              (top.upwelling_longwave[i, j, 1] + top.absorbed_longwave[i, j, 1] + top.transmitted_shortwave[i, j, 1])

        storage.top_heat[i, j, 1]    = ifelse(inactive, zero(grid), ΣQt)
        storage.snowfall[i, j, 1]    = ifelse(inactive, zero(grid), top.snowfall[i, j, 1])
        storage.bottom_heat[i, j, 1] = ifelse(inactive, zero(grid), bottom.bottom_heat[i, j, 1])
    end

    τˣ = per_ice_area(@inbounds(top.x_momentum[i, j, 1]), ℑxᶠᵃᵃ(i, j, 1, grid, ℵ))
    τʸ = per_ice_area(@inbounds(top.y_momentum[i, j, 1]), ℑyᵃᶠᵃ(i, j, 1, grid, ℵ))

    store!(storage.stress.u, i, j, ifelse(inactive, zero(grid), τˣ))
    store!(storage.stress.v, i, j, ifelse(inactive, zero(grid), τʸ))
    set_temperature!(storage.temperature, i, j, top.interface_temperature, inactive)
end

#####
##### The ice's couplings
#####

function default_ice_temperature(model)
    ice_flux      = model.ice_thermodynamics.internal_heat_flux
    snow          = model.snow_thermodynamics
    internal_flux = isnothing(snow) ? ice_flux : IceSnowConductiveFlux(snow.internal_heat_flux, ice_flux)
    return SkinTemperature(internal_flux)
end

function EarthSystemModels.default_formulation(spanning::NamedTuple, sea_ice::SeaIceSimulation)
    includes_atmosphere(spanning) || return nothing

    FT                   = eltype(sea_ice.model.grid)
    radiative_properties = spanning_radiative_properties(spanning, IceSurface())
    interface_state      = (temperature       = default_ice_temperature(sea_ice.model),
                            specific_humidity = ImpureSaturationSpecificHumidity(AtmosphericThermodynamics.Ice()))

    return AtmosphereSurfaceFluxes(IceSurface(), atmosphere_sea_ice_similarity_theory(FT), interface_state,
                                   RelativeVelocity(), radiative_properties)
end

function EarthSystemModels.default_formulation(sea_ice::SeaIceSimulation, ocean::OceananigansModelSimulations)
    FT              = eltype(sea_ice.model.grid)
    conductive_flux = sea_ice.model.ice_thermodynamics.internal_heat_flux
    heat_flux       = ThreeEquationHeatFlux(conductive_flux,
                                            convert(FT, 0.0095),
                                            convert(FT, 0.0095 / 35),
                                            convert(FT, 0.002))
    return SeaIceOceanFluxes(heat_flux)
end
