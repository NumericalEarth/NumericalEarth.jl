#####
##### Fluxes between sea ice and the ocean below it, at one point
#####

using ClimaSeaIce.SeaIceThermodynamics: melting_temperature

#####
##### The temperature the ice's bottom meltwater carries into the ocean
#####

"""
    ZeroHeatContentMeltwater()

The ice's bottom meltwater joins the ocean carrying no heat content, at Conservative Temperature 0. This conserves
energy with a sea ice whose latent heat is measured at 0, as `ClimaSeaIce`'s is: the heat the ocean gives the ice turns
the ice into water at 0.
"""
struct ZeroHeatContentMeltwater end

"""
    InterfaceTemperatureMeltwater()

The ice's bottom meltwater joins the ocean at the interface temperature `Tᵦ`, as from a sea ice whose latent heat is
evaluated at the interface temperature; water that freezes into the ice leaves the ocean at `Tᵦ`. Only the ocean-driven
melt rate of the interface heat balance carries it.
"""
struct InterfaceTemperatureMeltwater end

@inline meltwater_temperature(::ZeroHeatContentMeltwater, Tb)      = zero(Tb)
@inline meltwater_temperature(::InterfaceTemperatureMeltwater, Tb) = Tb

"""
    SeaIceOceanFluxes(heat_flux; drag_reference_depth = nothing, meltwater_enthalpy = ZeroHeatContentMeltwater())

The fluxes between sea ice and the ocean below it at one point: the interface heat flux of `heat_flux`
(`IceBathHeatFlux` or `ThreeEquationHeatFlux`); the ice's basal heat flux, the interface heat plus the ocean's frazil
heat; the salt the ice's mass flux carries out of the ocean (`salt`, a salinity flux) and the ice and snow mass it
loses to the ocean (`freshwater`, positive into the ocean); the heat of the bottom meltwater, at the temperature of
`meltwater_enthalpy` ([`ZeroHeatContentMeltwater`](@ref) or [`InterfaceTemperatureMeltwater`](@ref)); the interface
temperature and salinity. The ocean's `conservative_temperature`, `salinity`, `reference_density`, `heat_capacity` and
`frazil_heat` and the ice's `liquidus` and `reference_latent_heat` are inputs. The ocean velocity the ice's drag reads,
`surface_layer_x_velocity` and `surface_layer_y_velocity`, is the ocean's mean over the top `drag_reference_depth`
meters, or its top level when `drag_reference_depth` is `nothing`.
"""
struct SeaIceOceanFluxes{H, D, M}
    heat_flux            :: H
    drag_reference_depth :: D
    meltwater_enthalpy   :: M
end

SeaIceOceanFluxes(heat_flux; drag_reference_depth = nothing, meltwater_enthalpy = ZeroHeatContentMeltwater()) =
    SeaIceOceanFluxes(heat_flux, drag_reference_depth, meltwater_enthalpy)

Adapt.@adapt_structure SeaIceOceanFluxes

Base.summary(f::SeaIceOceanFluxes) = string("SeaIceOceanFluxes with ", summary(f.heat_flux))

interface_inputs(::SeaIceOceanFluxes) =
    (upper = (:salinity,
              :ice_thickness,
              :ice_consolidation_thickness,
              :area_fraction,
              :internal_temperature,
              :temperature_units,
              :liquidus,
              :reference_latent_heat,
              :ice_mass_flux,
              :snow_mass_flux,
              :ice_momentum_squared),
     lower = (:reference_density,
              :heat_capacity,
              :conservative_temperature,
              :temperature_units,
              :salinity,
              :frazil_heat,
              :liquidus))

interface_outputs(::SeaIceOceanFluxes) =
    (:interface_heat,
     :bottom_heat,
     :freshwater,
     :salt,
     :meltwater_heat,
     :interface_temperature,
     :interface_salinity)

interface_flux_names(::SeaIceOceanFluxes) = (:interface_heat, :bottom_heat, :freshwater, :salt, :meltwater_heat)

# The ocean's frazil freezes at the ice's liquidus.
function validate_formulation(::SeaIceOceanFluxes, roles, grid)
    haskey(roles.lower, :liquidus) && roles.lower.liquidus != roles.upper.liquidus &&
        throw(ArgumentError("the ocean's frazil liquidus $(roles.lower.liquidus) differs from the ice's $(roles.upper.liquidus)"))
    return nothing
end

# The interface formulations work in °C, as the liquidus does. `meltwater_heat` is the heat the bottom meltwater carries
# relative to 0 °C; `salt` the salt the ice's mass flux carries, in g m⁻² s⁻¹ (its salinity is in g kg⁻¹).
@inline function interface_fluxes(f::SeaIceOceanFluxes, inputs, previous, point, Δt)
    ice   = inputs.upper
    ocean = inputs.lower
    ρᵒᶜ   = ocean.reference_density
    cᵒᶜ   = ocean.heat_capacity

    u★ = friction_velocity(f.heat_flux.friction_velocity, ice, ρᵒᶜ)

    ice_state   = (S  = ice.salinity,
                   h  = ice.ice_thickness,
                   hc = ice.ice_consolidation_thickness,
                   ℵ  = ice.area_fraction,
                   T  = internal_temperature(f.heat_flux, ice))
    ocean_state = (T = convert_to_celsius(ocean.temperature_units, ocean.conservative_temperature),
                   S = ocean.salinity)
    𝒬ⁱⁿ, Tb, Sb, q = compute_interface_heat_flux(f.heat_flux, ocean_state, ice_state, ice.liquidus, ocean,
                                                 ice.reference_latent_heat, u★)

    Jⁱ  = ice.ice_mass_flux
    Jˢⁿ = ice.snow_mass_flux

    return (interface_heat        = 𝒬ⁱⁿ,
            bottom_heat           = ocean.frazil_heat + 𝒬ⁱⁿ,
            freshwater            = - (Jⁱ + Jˢⁿ),
            salt                  = Jⁱ * ice_state.S / ρᵒᶜ,
            meltwater_heat        = - cᵒᶜ * meltwater_temperature(f.meltwater_enthalpy, Tb) * q,
            interface_temperature = convert_to_kelvin(DegreesCelsius(), Tb),
            interface_salinity    = Sb)
end
