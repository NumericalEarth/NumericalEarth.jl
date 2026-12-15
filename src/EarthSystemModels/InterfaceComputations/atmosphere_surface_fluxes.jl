#####
##### Fluxes between an atmosphere and the surface below it, at one point
#####

"""
    WaterSurface()

Open water, the surface of an ocean.
"""
struct WaterSurface end

"""
    IceSurface()

The top of sea ice.
"""
struct IceSurface end

"""
    LandSurface()

Bare or vegetated land.
"""
struct LandSurface end

"""
    AtmosphereSurfaceFluxes(surface, turbulent_fluxes, interface_state, velocity_difference, radiative_properties;
                            altitude_correction = nothing)

The fluxes between an atmosphere and `surface` at one point: the turbulent fluxes of `turbulent_fluxes` (e.g.
`SimilarityTheoryFluxes`) for the interface temperature and specific humidity of `interface_state` (a `NamedTuple` of
`temperature` and `specific_humidity` formulations, or a `CanopyInterface`) and the atmosphere–surface
`velocity_difference`, and the radiative balance of a surface of `radiative_properties` (its `albedo` and
`emissivity` models, or `nothing` where the surface does not radiate). An `AltitudeCorrection` lifts the
atmosphere state the surface sees. The atmosphere's and the surface's properties are inputs.
"""
struct AtmosphereSurfaceFluxes{S, F, I, V, R, A}
    surface              :: S
    turbulent_fluxes     :: F
    interface_state      :: I
    velocity_difference  :: V
    radiative_properties :: R
    altitude_correction  :: A
end

AtmosphereSurfaceFluxes(surface, turbulent_fluxes, interface_state, velocity_difference, radiative_properties;
                        altitude_correction = nothing) =
    AtmosphereSurfaceFluxes(surface, turbulent_fluxes, interface_state, velocity_difference, radiative_properties,
                            altitude_correction)

Adapt.@adapt_structure AtmosphereSurfaceFluxes

Base.summary(f::AtmosphereSurfaceFluxes) = string("AtmosphereSurfaceFluxes over ", nameof(typeof(f.surface)))

@inline local_interface_formulation(f::AtmosphereSurfaceFluxes, i, j, grid, time) =
    AtmosphereSurfaceFluxes(f.surface,
                            local_flux_formulation(f.turbulent_fluxes, i, j),
                            local_interface_formulation(f.interface_state, i, j, grid, time),
                            f.velocity_difference,
                            local_interface_formulation(f.radiative_properties, i, j, grid, time),
                            local_interface_formulation(f.altitude_correction, i, j, grid, time))

function validate_formulation(f::AtmosphereSurfaceFluxes, roles, grid)
    validate_flux_formulation(f.turbulent_fluxes, grid)
    validate_zero_plane_displacement(f.turbulent_fluxes, roles.upper.surface_layer_height)
    validate_massless_skin(temperature_formulation(f.interface_state), f.turbulent_fluxes)
    return nothing
end

#####
##### Input / Output naming, depending on the type of surface the atmosphere sees
#####

const upper_inputs = (:thermodynamics_parameters,
                      :surface_layer_height,
                      :boundary_layer_height,
                      :x_velocity,
                      :y_velocity,
                      :temperature,
                      :pressure,
                      :specific_humidity,
                      :gravitational_acceleration,
                      :stefan_boltzmann_constant,
                      :downwelling_shortwave,
                      :downwelling_longwave)

interface_inputs(::AtmosphereSurfaceFluxes{<:WaterSurface}) =
    (upper = upper_inputs,
     lower = (:temperature,
              :temperature_units,
              :salinity,
              :x_velocity,
              :y_velocity,
              :heat_capacity,
              :reference_density,
              :vertical_diffusivity))

interface_inputs(::AtmosphereSurfaceFluxes{<:IceSurface}) =
    (upper = upper_inputs,
     lower = (:temperature,
              :temperature_units,
              :area_fraction,
              :liquidus,
              :ice_thickness,
              :snow_thickness,
              :ice_consolidation_thickness,
              :heat_capacity,
              :reference_density),
     base  = (:temperature,
              :temperature_units,
              :salinity))

radiates(f::AtmosphereSurfaceFluxes) = !isnothing(f.radiative_properties)

interface_outputs(f::AtmosphereSurfaceFluxes) =
    (:sensible_heat, 
     :latent_heat, 
     :water_vapor, 
     :x_wind_stress, 
     :y_wind_stress,
     :friction_velocity, 
     :temperature_scale, 
     :water_vapor_scale, 
     :interface_temperature, 
     :interface_specific_humidity,
     :upwelling_longwave, 
     :absorbed_longwave, 
     :transmitted_shortwave, 
     :reflected_shortwave,
     surface_output_names(f.surface, f.interface_state)...)

interface_flux_names(f::AtmosphereSurfaceFluxes) =
    (:sensible_heat, 
     :latent_heat, 
     :water_vapor, 
     :x_wind_stress, 
     :y_wind_stress,
     :upwelling_longwave, 
     :absorbed_longwave, 
     :transmitted_shortwave, 
     :reflected_shortwave,
     surface_flux_names(f.surface, f.interface_state)...)


# A land surface adds more fluxes and outputs depending on its formulation
surface_flux_names(surface, interface_state)       = ()
surface_flux_names(::LandSurface, interface_state) = land_flux_names(temperature_formulation(interface_state))

surface_output_names(surface, interface_state)       = ()
surface_output_names(::LandSurface, interface_state) = land_output_names(temperature_formulation(interface_state))

@inline surface_outputs(surface, interface_state, solution, fluxes) = NamedTuple()
@inline surface_outputs(::LandSurface, interface_state, solution, fluxes) = land_outputs(temperature_formulation(interface_state), solution, fluxes)

"""
    surface_albedo(albedo, point, T, inputs)

The albedo of the model `albedo` at `point` (`λ, φ, t`) for a surface at temperature `T` (K), given the `inputs` of the
coupling there.
"""
@inline surface_albedo(α::Number, point, T, inputs) = α

"""
    surface_emissivity(emissivity, point, inputs)

The emissivity of the model `emissivity` at `point`, given the `inputs` of the coupling there.
"""
@inline surface_emissivity(ϵ::Number, point, inputs) = ϵ

@inline radiation_state(::Nothing, T, point, inputs) = (σ = zero(T), α = zero(T), ϵ = zero(T), ℐꜜˢʷ = zero(T), ℐꜜˡʷ = zero(T))

# Downwelling radiation is positive downward in the components; the interface state takes it positive upward.
@inline function radiation_state(properties, T, point, inputs)
    upper = inputs.upper
    return (σ    = upper.stefan_boltzmann_constant,
            α    = surface_albedo(properties.albedo, point, T, inputs),
            ϵ    = surface_emissivity(properties.emissivity, point, inputs),
            ℐꜜˢʷ = - upper.downwelling_shortwave,
            ℐꜜˡʷ = - upper.downwelling_longwave)
end

@inline latent_heat(::WaterSurface, ℂᵃᵗ, Tᵃᵗ) = AtmosphericThermodynamics.latent_heat_vapor(ℂᵃᵗ, Tᵃᵗ)
@inline latent_heat(::LandSurface,  ℂᵃᵗ, Tᵃᵗ) = AtmosphericThermodynamics.latent_heat_vapor(ℂᵃᵗ, Tᵃᵗ)
@inline latent_heat(::IceSurface,   ℂᵃᵗ, Tᵃᵗ) = AtmosphericThermodynamics.latent_heat_sublim(ℂᵃᵗ, Tᵃᵗ)

# The temperature, albedo and emissivity a surface radiates with: the interface's, or a canopy's effective ones.
@inline radiating_surface(interface_state, solution, T, Ψᵣ) = (T, Ψᵣ.α, Ψᵣ.ϵ)

# The radiative balance of a surface at temperature `T` of albedo `α` and emissivity `ϵ`, positive upward.
@inline radiative_outputs(Ψᵣ, T, α, ϵ) = (upwelling_longwave    = Ψᵣ.σ * ϵ * T^4,
                                         absorbed_longwave     = ϵ * Ψᵣ.ℐꜜˡʷ,
                                         transmitted_shortwave = (1 - α) * Ψᵣ.ℐꜜˢʷ,
                                         reflected_shortwave   = - α * Ψᵣ.ℐꜜˢʷ)

@inline function interface_fluxes(f::AtmosphereSurfaceFluxes, inputs, previous, point, Δt)
    Ψₐ = surface_atmosphere_state(f, inputs)
    return surface_fluxes(f, Ψₐ, inputs, point, interface_state(f.surface, f, Ψₐ, inputs, previous, point, Δt)...)
end

# Stepped over `Δt`: the land is the surface with interface state to step.
@inline function step_interface_fluxes(f::AtmosphereSurfaceFluxes{<:LandSurface}, inputs, previous, point, Δt)
    Ψₐ = surface_atmosphere_state(f, inputs)
    return surface_fluxes(f, Ψₐ, inputs, point, step_interface_state(f.surface, f, Ψₐ, inputs, previous, point, Δt)...)
end

# The atmosphere state at the surface layer, lifted by the formulation's altitude correction.
@inline function surface_atmosphere_state(f::AtmosphereSurfaceFluxes, inputs)
    ℙₐ = inputs.upper
    Ψₐ = (z    = ℙₐ.surface_layer_height,
          u    = ℙₐ.x_velocity,
          v    = ℙₐ.y_velocity,
          T    = ℙₐ.temperature,
          p    = ℙₐ.pressure,
          q    = ℙₐ.specific_humidity,
          h_bℓ = ℙₐ.boundary_layer_height)
    return lifted_atmosphere_state(f.altitude_correction, Ψₐ, ℙₐ)
end

# The fluxes and outputs of the solved interface state `Ψⁱⁿ`, the radiative ones at its temperature.
@inline function surface_fluxes(f::AtmosphereSurfaceFluxes, Ψₐ, inputs, point, Ψⁱⁿ, solution)
    ℂᵃᵗ = inputs.upper.thermodynamics_parameters
    Tⁱⁿ = Ψⁱⁿ.temperature
    Ψᵣ  = radiation_state(f.radiative_properties, Tⁱⁿ, point, inputs)

    u★ = Ψⁱⁿ.fluxes.u★
    θ★ = Ψⁱⁿ.fluxes.θ★
    q★ = Ψⁱⁿ.fluxes.q★

    Δu, Δv = velocity_difference(f.velocity_difference, Ψₐ, Ψⁱⁿ)
    ΔU     = sqrt(Δu^2 + Δv^2)
    τˣ     = ifelse(ΔU == 0, zero(ΔU), - u★^2 * Δu / ΔU)
    τʸ     = ifelse(ΔU == 0, zero(ΔU), - u★^2 * Δv / ΔU)

    ρᵃᵗ        = AtmosphericThermodynamics.air_density(ℂᵃᵗ, Ψₐ.T, Ψₐ.p, Ψₐ.q)
    cᵖᵐ        = AtmosphericThermodynamics.cp_m(ℂᵃᵗ, Ψₐ.q)
    ℒ          = latent_heat(f.surface, ℂᵃᵗ, Ψₐ.T)
    Tʳ, αʳ, ϵʳ = radiating_surface(f.interface_state, solution, Tⁱⁿ, Ψᵣ)

    fluxes = (sensible_heat               = - ρᵃᵗ * cᵖᵐ * u★ * θ★,
              latent_heat                 = - ρᵃᵗ * ℒ * u★ * q★,
              water_vapor                 = - ρᵃᵗ * u★ * q★,
              x_wind_stress               = + ρᵃᵗ * τˣ,
              y_wind_stress               = + ρᵃᵗ * τʸ,
              friction_velocity           = u★,
              temperature_scale           = θ★,
              water_vapor_scale           = q★,
              interface_temperature       = Tⁱⁿ,
              interface_specific_humidity = Ψⁱⁿ.specific_humidity)

    fluxes = merge(fluxes, radiative_outputs(Ψᵣ, Tʳ, αʳ, ϵʳ))

    return merge(fluxes, surface_outputs(f.surface, f.interface_state, solution, fluxes))
end

#####
##### The interface state of each surface
#####

@inline function interface_state(::WaterSurface, f, Ψₐ, inputs, previous, point, Δt)
    ℙₐ    = inputs.upper
    ocean = inputs.lower
    T     = convert_to_kelvin(ocean.temperature_units, ocean.temperature)
    S     = ocean.salinity
    FT    = typeof(T)

    u★ = convert(FT, 1e-4)
    q  = surface_specific_humidity(specific_humidity_formulation(f.interface_state), ℙₐ.thermodynamics_parameters, Ψₐ.p, T, S)
    Ψ₀ = AirSeaInterfaceState(u★, u★, u★, ocean.x_velocity, ocean.y_velocity, T, S, q)
    Ψᵢ = merge(ocean, (; T, S))
    Ψᵣ = radiation_state(f.radiative_properties, T, point, inputs)

    return compute_interface_state(f, Ψ₀, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ocean), nothing
end

# The ice starts from its stored surface temperature; where there is no ice the interface is at rest at the freezing
# point of the ocean below.
@inline function interface_state(::IceSurface, f, Ψₐ, inputs, previous, point, Δt)
    ℙₐ    = inputs.upper
    ice   = inputs.lower
    ocean = inputs.base
    Tⁱⁿ   = convert_to_kelvin(ice.temperature_units, ice.temperature)
    Tᵒᶜ   = convert_to_kelvin(ocean.temperature_units, ocean.temperature)
    Sᵒᶜ   = ocean.salinity
    FT    = typeof(Tⁱⁿ)

    u★ = convert(FT, 1f-4)
    q  = surface_specific_humidity(specific_humidity_formulation(f.interface_state), ℙₐ.thermodynamics_parameters, Ψₐ.p, Tⁱⁿ, Sᵒᶜ)
    Ψ₀ = AirIceInterfaceState(u★, u★, u★, zero(FT), zero(FT), Tⁱⁿ, convert(FT, q))
    Ψᵢ = (u  = zero(FT),
          v  = zero(FT),
          T  = Tᵒᶜ,
          S  = Sᵒᶜ,
          hi = ice.ice_thickness,
          hs = ice.snow_thickness,
          hc = ice.ice_consolidation_thickness)
    Ψᵣ  = radiation_state(f.radiative_properties, Tⁱⁿ, point, inputs)
    Ψⁱⁿ = compute_interface_state(f, Ψ₀, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ, ice)
    
    if ice.area_fraction == 0
        Tᶠ  = convert_to_kelvin(ice.temperature_units, melting_temperature(ice.liquidus, Sᵒᶜ))
        Ψⁱⁿ = AirIceInterfaceState(zero(FT), zero(FT), zero(FT), zero(FT), zero(FT), Tᶠ, zero(FT))
    end

    return Ψⁱⁿ, nothing
end
