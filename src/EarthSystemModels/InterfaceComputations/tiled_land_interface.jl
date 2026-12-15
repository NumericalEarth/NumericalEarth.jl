#####
##### `TiledLandInterface`: a vegetated `CanopyInterface` tile and a bare-soil skin tile over one soil column, each
##### solved as a land surface, blended by the vegetated cover fraction f.
#####

"""
    TiledLandInterface(vegetated, bare, cover_fraction)

A vegetated tile and a bare-soil tile over one soil column, each an `AtmosphereSurfaceFluxes` over `LandSurface()`
with its own roughness, blended by the vegetated `cover_fraction` `f ∈ [0, 1]` (a `Number`, `Field` or
`FieldTimeSeries`). Fluxes and ground quantities are area-weighted; canopy quantities (`canopy_temperature`,
`canopy_latent_heat`, `canopy_sensible_heat`, `canopy_evaporation`, `wet_canopy_latent_heat`, `transpiration`) are
the vegetated tile's, per unit vegetated area. Each tile's similarity scales and interface state are kept as outputs
(`vegetated_friction_velocity`, `bare_friction_velocity`, ...) for its surface-layer profile, and a tile with a
capacity (a `canopy_air_depth`, a skin `heat_capacity`) steps its own stored state.
"""
struct TiledLandInterface{V, B, F}
    vegetated      :: V
    bare           :: B
    cover_fraction :: F
end

Adapt.@adapt_structure TiledLandInterface

"""
$(TYPEDSIGNATURES)

A tiled land of the `vegetated` canopy formulation and the vegetated `cover_fraction`. `bare` defaults to a soil skin
that shares the canopy's ground heat flux and soil humidity; `vegetated_fluxes` and `bare_fluxes` give each tile's
turbulent transport; `altitude_correction` lifts the atmosphere state both tiles see.
"""
function TiledLandInterface(FT = Oceananigans.defaults.FloatType;
                            vegetated,
                            cover_fraction,
                            bare                 = (temperature       = EnergyBalanceTemperature(vegetated.ground_heat_flux),
                                                    specific_humidity = vegetated.soil_humidity),
                            vegetated_fluxes     = default_atmosphere_land_fluxes(FT),
                            bare_fluxes          = default_atmosphere_land_fluxes(FT),
                            velocity_difference  = RelativeVelocity(),
                            radiative_properties = nothing,
                            altitude_correction  = nothing)

    ground_conductance(temperature_formulation(bare)) == ground_conductance(vegetated) ||
        throw(ArgumentError("the bare and vegetated tiles must share the ground conductance Λᵍʳⁿᵈ"))
    validate_massless_skin(temperature_formulation(bare), bare_fluxes)

    vegetated_tile = AtmosphereSurfaceFluxes(LandSurface(), vegetated_fluxes, vegetated, velocity_difference, radiative_properties;
                                             altitude_correction)
    bare_tile      = AtmosphereSurfaceFluxes(LandSurface(), bare_fluxes, bare, velocity_difference, radiative_properties;
                                             altitude_correction)

    return TiledLandInterface(vegetated_tile, bare_tile, cover_fraction)
end

Base.summary(::TiledLandInterface) = "TiledLandInterface"
Base.show(io::IO, interface::TiledLandInterface) =
    print(io, "TiledLandInterface(vegetated=", summary(temperature_formulation(interface.vegetated.interface_state)),
              ", bare=", summary(temperature_formulation(interface.bare.interface_state)), ")")

# The similarity scales and interface state of a surface-layer profile, kept for each tile.
const profile_state_names   = (:friction_velocity, 
                               :temperature_scale, 
                               :water_vapor_scale, 
                               :interface_temperature,
                               :interface_specific_humidity)
const vegetated_state_names = map(name -> Symbol(:vegetated_, name), profile_state_names)
const bare_state_names      = map(name -> Symbol(:bare_, name),      profile_state_names)

@inline tile_states(::Val{names}, outputs) where names = NamedTuple{names}(values(NamedTuple{profile_state_names}(outputs)))

interface_inputs(interface::TiledLandInterface)     = (upper = upper_inputs, lower = (land_inputs..., keys(land_state_accessors(interface))...))
interface_outputs(interface::TiledLandInterface)    = (interface_outputs(interface.vegetated)..., vegetated_state_names..., bare_state_names...)
interface_flux_names(interface::TiledLandInterface) = interface_flux_names(interface.vegetated)
radiates(interface::TiledLandInterface)             = radiates(interface.bare)

function validate_formulation(interface::TiledLandInterface, roles, grid)
    validate_formulation(interface.vegetated, roles, grid)
    validate_formulation(interface.bare,      roles, grid)
    return nothing
end

ground_conductance(interface::TiledLandInterface) = ground_conductance(interface.vegetated.interface_state)

# The tiles with prognostic interface state; the bare tile's is stored under its prefixed name.
function prognostic_state_names(interface::TiledLandInterface)
    vegetated = prognostic_state_names(interface.vegetated)
    bare      = map(name -> Symbol(:bare_, name), prognostic_state_names(interface.bare))
    tiles     = NamedTuple()
    isempty(vegetated) || (tiles = merge(tiles, (; vegetated)))
    isempty(bare)      || (tiles = merge(tiles, (; bare)))
    return tiles
end

massless(interface::TiledLandInterface) =
    TiledLandInterface(massless(interface.vegetated), massless(interface.bare), interface.cover_fraction)

# The land presents the state both tiles read.
land_state_accessors(interface::TiledLandInterface) = merge(land_state_accessors(interface.vegetated), land_state_accessors(interface.bare))

derived_state(interface::TiledLandInterface, land) = map(accessor -> accessor(land), land_state_accessors(interface))

@inline local_interface_formulation(interface::TiledLandInterface, i, j, grid, time) =
    TiledLandInterface(local_interface_formulation(interface.vegetated, i, j, grid, time),
                       local_interface_formulation(interface.bare, i, j, grid, time),
                       state2dindex(interface.cover_fraction, i, j, grid, time))

# The bare tile reads its own previous skin temperature.
@inline interface_fluxes(interface::TiledLandInterface, inputs, previous, point, Δt) =
    tiled_fluxes(interface,
                 interface_fluxes(interface.vegetated, inputs, previous, point, Δt),
                 interface_fluxes(interface.bare, inputs, merge(previous, (; interface_temperature = previous.bare_interface_temperature)), point, Δt),
                 inputs, point)

@inline step_interface_fluxes(interface::TiledLandInterface, inputs, previous, point, Δt) =
    tiled_fluxes(interface,
                 step_interface_fluxes(interface.vegetated, inputs, previous, point, Δt),
                 step_interface_fluxes(interface.bare, inputs, merge(previous, (; interface_temperature = previous.bare_interface_temperature)), point, Δt),
                 inputs, point)

# The tiles' fluxes blended by the vegetated cover fraction.
@inline function tiled_fluxes(interface::TiledLandInterface, vegetated, bare, inputs, point)
    f = clamp(interface.cover_fraction, 0, 1)

    # The bare tile's temperature is both its ground surface and its skin, and its turbulent fluxes are all ground fluxes.
    Tᵇ  = bare.interface_temperature
    Λ   = ground_conductance(temperature_formulation(interface.bare.interface_state))
    Tˡᵃ = convert_to_kelvin(inputs.lower.temperature_units, inputs.lower.temperature)
    Ψᵣ  = radiation_state(interface.bare.radiative_properties, Tᵇ, point, inputs)

    # The mosaic radiates as σT⁴ = f ℐꜛˡʷ(vegetated) / σ + (1 − f) ℐꜛˡʷ(bare) / σ, where the bare tile emits ϵσT⁴ at its
    # skin temperature and reflects (1 − ϵ) of the downwelling; both tiles see the same incident shortwave.
    ℐꜛˡʷ = Ψᵣ.ϵ * Ψᵣ.σ * Tᵇ^4 - (1 - Ψᵣ.ϵ) * Ψᵣ.ℐꜜˡʷ
    T⁴   = f * vegetated.effective_temperature^4 + (1 - f) * ifelse(Ψᵣ.σ > 0, ℐꜛˡʷ / Ψᵣ.σ, Tᵇ^4)
    Tʳ   = sqrt(sqrt(T⁴))
    αʳ   = f * vegetated.effective_albedo + (1 - f) * Ψᵣ.α

    ground_heat_flux = f * vegetated.ground_heat_flux + (1 - f) * Λ * (Tᵇ - Tˡᵃ)
    land_vapor       = f * vegetated.surface_vapor + (1 - f) * bare.water_vapor

    blended = (sensible_heat               = f * vegetated.sensible_heat               + (1 - f) * bare.sensible_heat,
               latent_heat                 = f * vegetated.latent_heat                 + (1 - f) * bare.latent_heat,
               water_vapor                 = f * vegetated.water_vapor                 + (1 - f) * bare.water_vapor,
               x_wind_stress               = f * vegetated.x_wind_stress               + (1 - f) * bare.x_wind_stress,
               y_wind_stress               = f * vegetated.y_wind_stress               + (1 - f) * bare.y_wind_stress,
               friction_velocity           = f * vegetated.friction_velocity           + (1 - f) * bare.friction_velocity,
               temperature_scale           = f * vegetated.temperature_scale           + (1 - f) * bare.temperature_scale,
               water_vapor_scale           = f * vegetated.water_vapor_scale           + (1 - f) * bare.water_vapor_scale,
               interface_temperature       = f * vegetated.interface_temperature       + (1 - f) * Tᵇ,
               interface_specific_humidity = f * vegetated.interface_specific_humidity + (1 - f) * bare.interface_specific_humidity)

    return merge(blended,
                 radiative_outputs(Ψᵣ, Tʳ, αʳ, one(Tʳ)),
                 (surface_energy               = - ground_heat_flux,
                  surface_vapor                = land_vapor,
                  canopy_evaporation           = vegetated.canopy_evaporation,
                  canopy_temperature           = vegetated.canopy_temperature,
                  ground_temperature           = f * vegetated.ground_temperature + (1 - f) * Tᵇ,
                  effective_temperature        = Tʳ,
                  effective_albedo             = αʳ,
                  ground_heat_flux             = ground_heat_flux,
                  canopy_latent_heat           = vegetated.canopy_latent_heat,
                  ground_latent_heat           = f * vegetated.ground_latent_heat + (1 - f) * bare.latent_heat,
                  canopy_sensible_heat         = vegetated.canopy_sensible_heat,
                  ground_sensible_heat         = f * vegetated.ground_sensible_heat + (1 - f) * bare.sensible_heat,
                  wet_canopy_latent_heat       = vegetated.wet_canopy_latent_heat,
                  transpiration                = vegetated.transpiration,
                  canopy_air_temperature       = vegetated.canopy_air_temperature,
                  canopy_air_specific_humidity = vegetated.canopy_air_specific_humidity),
                 tile_states(Val(vegetated_state_names), vegetated),
                 tile_states(Val(bare_state_names),      bare))
end
