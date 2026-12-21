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
the vegetated tile's, per unit vegetated area. The canopy water store `canopy_water_storage` is per unit cell area,
`f Mᶜⁿᵖʸ`, and `vegetated_canopy_water_storage` per unit vegetated area. Each tile's similarity scales, transfer
coefficients and interface state are kept as outputs (`vegetated_friction_velocity`, `bare_friction_velocity`, ...)
for its surface-layer profile and its step.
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

# The similarity scales, transfer coefficients and interface state of a tile, kept for its surface-layer profile and
# its step.
const profile_state_names   = (:friction_velocity,
                               :temperature_scale,
                               :water_vapor_scale,
                               :temperature_transfer_coefficient,
                               :water_vapor_transfer_coefficient,
                               :interface_temperature,
                               :interface_specific_humidity)
const vegetated_state_names = map(name -> Symbol(:vegetated_, name), profile_state_names)
const bare_state_names      = map(name -> Symbol(:bare_, name),      profile_state_names)

@inline tile_states(::Val{names}, outputs) where names = NamedTuple{names}(values(NamedTuple{profile_state_names}(outputs)))

# Each tile's own state under the names of a single surface, the vegetated tile's with its canopy water store per unit
# vegetated area: values at a cell, or the interface's fields.
@inline vegetated_state(state) = merge(state, tile_profile_states(Val(vegetated_state_names), state),
                                       (; canopy_water_storage = state.vegetated_canopy_water_storage))
@inline bare_state(state) = merge(state, tile_profile_states(Val(bare_state_names), state))

interface_inputs(interface::TiledLandInterface)     = (upper = (upper_inputs..., :rainfall), lower = (land_inputs..., keys(land_state_accessors(interface))...))
interface_outputs(interface::TiledLandInterface)    = (interface_outputs(interface.vegetated)..., vegetated_state_names...,
                                                       :vegetated_canopy_water_storage, bare_state_names...)
interface_flux_names(interface::TiledLandInterface) = interface_flux_names(interface.vegetated)
radiates(interface::TiledLandInterface)             = radiates(interface.bare)

function validate_formulation(interface::TiledLandInterface, roles, grid)
    validate_formulation(interface.vegetated, roles, grid)
    validate_formulation(interface.bare,      roles, grid)
    return nothing
end

ground_conductance(interface::TiledLandInterface) = ground_conductance(interface.vegetated.interface_state)

# The land presents the state both tiles read.
land_state_accessors(interface::TiledLandInterface) = merge(land_state_accessors(interface.vegetated), land_state_accessors(interface.bare))

derived_state(interface::TiledLandInterface, land) = map(accessor -> accessor(land), land_state_accessors(interface))

# The prognostic state of each tile that has one, under its tile's name.
function prognostic_fields(interface::TiledLandInterface, state)
    vegetated = prognostic_fields(interface.vegetated, vegetated_state(state))
    bare      = prognostic_fields(interface.bare,      bare_state(state))
    return merge(isempty(vegetated) ? (;) : (; vegetated), isempty(bare) ? (;) : (; bare))
end

massless(interface::TiledLandInterface) = TiledLandInterface(massless(interface.vegetated), massless(interface.bare), interface.cover_fraction)

# The vegetated cover at the start and at the end of a step; without a step, both are the cover at `time`.
@inline function local_interface_formulation(interface::TiledLandInterface, i, j, grid, time)
    f = state2dindex(interface.cover_fraction, i, j, grid, time)
    return TiledLandInterface(local_interface_formulation(interface.vegetated, i, j, grid, time),
                              local_interface_formulation(interface.bare, i, j, grid, time), (f, f))
end

@inline local_interface_formulation(interface::TiledLandInterface, i, j, grid, time, next_time) =
    TiledLandInterface(local_interface_formulation(interface.vegetated, i, j, grid, time),
                       local_interface_formulation(interface.bare, i, j, grid, time),
                       (state2dindex(interface.cover_fraction, i, j, grid, time),
                        state2dindex(interface.cover_fraction, i, j, grid, next_time)))

# The canopy water store, stepped under the cover at the start of the step, takes the cover at its end: removed leaves
# shed their water, `Jᶜᵒᵛ`, and new leaves start dry.
@inline vegetated_cover_change(Mᶜⁿᵖʸ, f, fⁿ⁺¹, ::Nothing) = (Mᶜⁿᵖʸ, f * Mᶜⁿᵖʸ, zero(Mᶜⁿᵖʸ))

@inline function vegetated_cover_change(Mᶜⁿᵖʸ, f, fⁿ⁺¹, Δt)
    f⁺             = clamp(fⁿ⁺¹, 0, 1)
    Mᶜⁿᵖʸⁿ⁺¹, Jᶜᵒᵛ = cover_change_update(f * Mᶜⁿᵖʸ, Mᶜⁿᵖʸ, f⁺, Δt)
    return Mᶜⁿᵖʸⁿ⁺¹, f⁺ * Mᶜⁿᵖʸⁿ⁺¹, Jᶜᵒᵛ
end

@inline function interface_fluxes(interface::TiledLandInterface, inputs, previous, point, Δt)
    fⁿ, fⁿ⁺¹           = interface.cover_fraction
    f                  = clamp(fⁿ, 0, 1)
    vegetated_previous = vegetated_state(previous)
    bare_previous      = bare_state(previous)

    # Over a step, a tile without prognostic state keeps its diagnosed fluxes; whether it has one is known from its type.
    vegetated_prognostic = prognostic_fields(interface.vegetated, vegetated_previous)
    vegetated_Δt         = isempty(vegetated_prognostic) ? nothing : Δt
    bare_Δt              = isempty(prognostic_fields(interface.bare, bare_previous)) ? nothing : Δt
    store_Δt             = haskey(vegetated_prognostic, :Mᶜⁿᵖʸ) ? Δt : nothing

    vegetated = interface_fluxes(interface.vegetated, inputs, vegetated_previous, point, vegetated_Δt)
    bare      = interface_fluxes(interface.bare,      inputs, bare_previous,      point, bare_Δt)

    # The bare tile's temperature is both its ground surface and its skin, and its turbulent fluxes are all ground fluxes.
    Tᵇ  = bare.interface_temperature
    Λ   = ground_conductance(temperature_formulation(interface.bare.interface_state))
    Tˡᵃ = convert_to_kelvin(inputs.lower.temperature_units, inputs.lower.temperature)
    Ψᵣ  = radiation_state(interface.bare.radiative_properties, Tᵇ, point, inputs)
    Pˡ  = convert(typeof(Tᵇ), get(inputs.upper, :rainfall, zero(Tᵇ)))

    # The mosaic radiates as σT⁴ = f ℐꜛˡʷ(vegetated) / σ + (1 − f) ℐꜛˡʷ(bare) / σ, where the bare tile emits ϵσT⁴ at its
    # skin temperature and reflects (1 − ϵ) of the downwelling; both tiles see the same incident shortwave.
    ℐꜛˡʷ = Ψᵣ.ϵ * Ψᵣ.σ * Tᵇ^4 - (1 - Ψᵣ.ϵ) * Ψᵣ.ℐꜜˡʷ
    T⁴   = f * vegetated.effective_temperature^4 + (1 - f) * ifelse(Ψᵣ.σ > 0, ℐꜛˡʷ / Ψᵣ.σ, Tᵇ^4)
    Tʳ   = sqrt(sqrt(T⁴))
    αʳ   = f * vegetated.effective_albedo + (1 - f) * Ψᵣ.α

    ground_heat_flux = f * vegetated.ground_heat_flux + (1 - f) * Λ * (Tᵇ - Tˡᵃ)
    land_vapor       = f * vegetated.surface_vapor + (1 - f) * bare.water_vapor

    Mᶜⁿᵖʸ, cell_canopy_water_storage, Jᶜᵒᵛ = vegetated_cover_change(vegetated.canopy_water_storage, f, fⁿ⁺¹, store_Δt)

    blended = (sensible_heat                    = f * vegetated.sensible_heat                    + (1 - f) * bare.sensible_heat,
               latent_heat                      = f * vegetated.latent_heat                      + (1 - f) * bare.latent_heat,
               water_vapor                      = f * vegetated.water_vapor                      + (1 - f) * bare.water_vapor,
               x_wind_stress                    = f * vegetated.x_wind_stress                    + (1 - f) * bare.x_wind_stress,
               y_wind_stress                    = f * vegetated.y_wind_stress                    + (1 - f) * bare.y_wind_stress,
               friction_velocity                = f * vegetated.friction_velocity                + (1 - f) * bare.friction_velocity,
               temperature_scale                = f * vegetated.temperature_scale                + (1 - f) * bare.temperature_scale,
               water_vapor_scale                = f * vegetated.water_vapor_scale                + (1 - f) * bare.water_vapor_scale,
               interface_temperature            = f * vegetated.interface_temperature            + (1 - f) * Tᵇ,
               interface_specific_humidity      = f * vegetated.interface_specific_humidity      + (1 - f) * bare.interface_specific_humidity,
               temperature_transfer_coefficient = f * vegetated.temperature_transfer_coefficient + (1 - f) * bare.temperature_transfer_coefficient,
               water_vapor_transfer_coefficient = f * vegetated.water_vapor_transfer_coefficient + (1 - f) * bare.water_vapor_transfer_coefficient)

    return merge(blended,
                 radiative_outputs(Ψᵣ, Tʳ, αʳ, one(Tʳ)),
                 (surface_energy               = - ground_heat_flux,
                  surface_vapor                = land_vapor,
                  throughfall                  = Pˡ - f * (Pˡ - vegetated.throughfall) + Jᶜᵒᵛ, # (1 − f) Pˡ + f Pᵗʰʳᵘ, Pˡ where Pᵗʰʳᵘ = Pˡ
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
                  canopy_air_specific_humidity = vegetated.canopy_air_specific_humidity,
                  canopy_water_storage         = cell_canopy_water_storage),
                 tile_states(Val(vegetated_state_names), vegetated),
                 (; vegetated_canopy_water_storage = Mᶜⁿᵖʸ),
                 tile_states(Val(bare_state_names),      bare))
end
