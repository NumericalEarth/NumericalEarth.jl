#####
##### `TiledLandInterface` — a mosaic of a vegetated `CanopyInterface` tile and a bare-soil
##### skin tile over one soil column; each tile runs the single-tile interface solve and
##### the vegetated and bare fluxes are area-weighted by the vegetated cover fraction f.
#####

"""
    struct TiledLandInterface

A forested tile and a bare-soil tile over a shared soil column, each a full
[`atmosphere_land_interface`](@ref) with its own roughness, with the area-weighted fluxes
and temperatures the atmosphere and slab read. Build it with
[`TiledLandInterface(grid, atmosphere, land; …)`](@ref) and pass it as
`atmosphere_land_interface = …` to `AtmosphereLandModel` / `ComponentInterfaces`.

Fields:
- `vegetated`      : the forested tile, an `AtmosphereInterface` with a [`CanopyInterface`](@ref).
- `bare`           : the bare-soil tile, an `AtmosphereInterface` with an [`EnergyBalanceTemperature`](@ref).
- `cover_fraction` : the vegetated cover fraction `f ∈ [0, 1]` — a `Number`, `Field`, or `FieldTimeSeries`.
- `fluxes`         : the blended [`AtmosphereSurfaceFluxes`](@ref).
- `state`          : the blended [`CanopyState`](@ref). Canopy quantities (`canopy`,
                     `canopy_latent_heat`, `canopy_sensible_heat`, `canopy_evaporation`,
                     `wet_canopy_latent_heat`, `transpiration`) are those of the vegetated tile, per unit
                     vegetated area; the others are per unit cell area, so that `canopy_water_storage`
                     is `f Mᶜⁿᵖʸ`.
"""
struct TiledLandInterface{V, B, F, FL, T}
    vegetated      :: V
    bare           :: B
    cover_fraction :: F
    fluxes         :: FL
    state          :: T
end

"""
$(TYPEDSIGNATURES)

Build a tiled atmosphere–land interface from the `vegetated` canopy formulation and the
vegetated `cover_fraction`. `bare` defaults to a soil skin that shares the canopy's ground heat
flux and soil humidity. `vegetated_fluxes` and `bare_fluxes` specify the turbulent transport for each tile.
"""
function TiledLandInterface(grid, atmosphere, land;
                            vegetated,
                            cover_fraction,
                            bare                = (temperature       = EnergyBalanceTemperature(vegetated.ground_heat_flux),
                                                   specific_humidity = vegetated.soil_humidity),
                            vegetated_fluxes    = default_atmosphere_land_fluxes(land, eltype(grid)),
                            bare_fluxes         = default_atmosphere_land_fluxes(land, eltype(grid)),
                            velocity_difference = RelativeVelocity())

    ground_conductance(temperature_formulation(bare)) == ground_conductance(vegetated) ||
        throw(ArgumentError("the bare and vegetated tiles must share the ground conductance Λᵍʳⁿᵈ"))
    vegetated_interface = build_atmosphere_land_interface(grid, vegetated_fluxes, vegetated, velocity_difference)
    bare_interface      = build_atmosphere_land_interface(grid, bare_fluxes, bare, velocity_difference)

    return TiledLandInterface(vegetated_interface, bare_interface, convert_if_number(eltype(grid), cover_fraction),
                              AtmosphereSurfaceFluxes(grid), CanopyState(grid))
end

Base.summary(::TiledLandInterface) = "TiledLandInterface"
Base.show(io::IO, interface::TiledLandInterface) =
    print(io, "TiledLandInterface(vegetated=", summary(temperature_formulation(interface.vegetated.formulation.state)),
              ", bare=", summary(temperature_formulation(interface.bare.formulation.state)), ")")

@inline computed_fluxes(interface::TiledLandInterface) = interface.fluxes

ground_conductance(interface::TiledLandInterface) = ground_conductance(interface.vegetated)

# The land publishes the state both tiles read.
land_state_accessors(interface::TiledLandInterface) =
    merge(land_state_accessors(interface.vegetated), land_state_accessors(interface.bare))

validate_zero_plane_displacement(interface::TiledLandInterface, zᵃᵗ) =
    foreach(tile -> validate_zero_plane_displacement(tile, zᵃᵗ), (interface.vegetated, interface.bare))

EarthSystemModels.surface_temperature(interface::TiledLandInterface) = interface.state.temperature
EarthSystemModels.surface_temperature(interface::TiledLandInterface, ocean_interface) =
    EarthSystemModels.surface_temperature(interface)

function compute_atmosphere_land_fluxes!(coupled_model, interface::TiledLandInterface;
                                         surface = land_surface_inputs(coupled_model))
    compute_atmosphere_land_fluxes!(coupled_model, interface.vegetated; surface)
    compute_atmosphere_land_fluxes!(coupled_model, interface.bare; surface)
    blend_tiles!(coupled_model, interface, surface)
    return nothing
end

# A tile without prognostic state keeps its diagnosed fluxes.
function step_atmosphere_land_interface!(coupled_model, interface::TiledLandInterface, Δt;
                                         surface = land_surface_inputs(coupled_model))
    has_prognostic_state(interface.vegetated) && step_atmosphere_land_interface!(coupled_model, interface.vegetated, Δt; surface)
    has_prognostic_state(interface.bare)      && step_atmosphere_land_interface!(coupled_model, interface.bare, Δt; surface)
    blend_tiles!(coupled_model, interface, surface)
    haskey(prognostic_fields(interface.vegetated), :Mᶜⁿᵖʸ) && change_vegetated_cover!(coupled_model, interface, Δt)
    return nothing
end

# The canopy water store, stepped under the cover at the start of the step, takes the cover at its end.
function change_vegetated_cover!(coupled_model, interface, Δt)
    grid = coupled_model.interfaces.exchanger.grid
    arch = architecture(grid)
    cover_fraction, time_interpolator = kernel_surface_field(interface.cover_fraction, arch, coupled_model.clock.time + Δt)
    launch!(arch, grid, interface_kernel_parameters(grid), _change_vegetated_cover!, interface.state, interface.vegetated.state,
            cover_fraction, time_interpolator, Δt)
    return nothing
end

@kernel function _change_vegetated_cover!(blended_state, vegetated_state, cover_fraction, time_interpolator, Δt)
    i, j = @index(Global, NTuple)
    fⁿ⁺¹ = clamp(stateindex(cover_fraction, i, j, 1, time_interpolator), 0, 1)
    @inbounds begin
        Mᶜⁿᵖʸ, Jᶜᵒᵛ = cover_change_update(blended_state.canopy_water_storage[i, j, 1],
                                          vegetated_state.canopy_water_storage[i, j, 1], fⁿ⁺¹, convert(typeof(fⁿ⁺¹), Δt))
        vegetated_state.canopy_water_storage[i, j, 1] = Mᶜⁿᵖʸ
        blended_state.canopy_water_storage[i, j, 1] = fⁿ⁺¹ * Mᶜⁿᵖʸ
        blended_state.throughfall[i, j, 1] += Jᶜᵒᵛ
    end
end

function initialize_atmosphere_land_state!(coupled_model, interface::TiledLandInterface;
                                           surface = land_surface_inputs(coupled_model))
    initialize_atmosphere_land_state!(coupled_model, interface.vegetated; surface)
    initialize_atmosphere_land_state!(coupled_model, interface.bare; surface)
    return nothing
end

function initialize_land_interface!(coupled_model, interface::TiledLandInterface)
    initialize_land_interface!(coupled_model, interface.vegetated)
    initialize_land_interface!(coupled_model, interface.bare)
    blend_tiles!(coupled_model, interface)
    return nothing
end

function blend_tiles!(coupled_model, interface, surface = land_surface_inputs(coupled_model))
    exchanger = coupled_model.interfaces.exchanger
    grid  = exchanger.grid
    arch  = architecture(grid)
    clock = coupled_model.clock

    cover_fraction, cover_fraction_time_interpolator = kernel_surface_field(interface.cover_fraction, arch, clock.time)
    radiation_state = isnothing(exchanger.radiation) ? nothing : exchanger.radiation.state

    launch!(arch, grid, interface_kernel_parameters(grid), _blend_tiled_land_fluxes!,
            interface.fluxes, interface.state,
            interface.vegetated.fluxes, interface.vegetated.state,
            interface.bare.fluxes, interface.bare.state, ground_conductance(interface.bare),
            absorbs_radiation(interface.bare), surface.land_state.T,
            surface.liquid_precipitation, cover_fraction, cover_fraction_time_interpolator, grid, Time(clock.time),
            surface.radiation_properties, radiation_state)

    return nothing
end

@kernel function _blend_tiled_land_fluxes!(blended_fluxes, blended_state,
                                           vegetated_fluxes, vegetated_state,
                                           bare_fluxes, bare_state, Λ, bare_absorbs_radiation, T, Pˡ,
                                           cover_fraction, cover_fraction_time_interpolator, grid, time,
                                           radiation_properties, radiation_state)
    i, j = @index(Global, NTuple)
    f = clamp(stateindex(cover_fraction, i, j, 1, cover_fraction_time_interpolator), 0, 1)
    bare_radiation = air_land_interface_radiation_state(radiation_properties, radiation_state,
                                                       i, j, size(grid, 3), grid, time)

    @inbounds begin
        blended_fluxes.latent_heat[i, j, 1]       = f * vegetated_fluxes.latent_heat[i, j, 1]       + (1 - f) * bare_fluxes.latent_heat[i, j, 1]
        blended_fluxes.sensible_heat[i, j, 1]     = f * vegetated_fluxes.sensible_heat[i, j, 1]     + (1 - f) * bare_fluxes.sensible_heat[i, j, 1]
        blended_fluxes.water_vapor[i, j, 1]       = f * vegetated_fluxes.water_vapor[i, j, 1]       + (1 - f) * bare_fluxes.water_vapor[i, j, 1]
        blended_fluxes.x_momentum[i, j, 1]        = f * vegetated_fluxes.x_momentum[i, j, 1]        + (1 - f) * bare_fluxes.x_momentum[i, j, 1]
        blended_fluxes.y_momentum[i, j, 1]        = f * vegetated_fluxes.y_momentum[i, j, 1]        + (1 - f) * bare_fluxes.y_momentum[i, j, 1]
        blended_fluxes.friction_velocity[i, j, 1] = f * vegetated_fluxes.friction_velocity[i, j, 1] + (1 - f) * bare_fluxes.friction_velocity[i, j, 1]
        blended_fluxes.temperature_scale[i, j, 1] = f * vegetated_fluxes.temperature_scale[i, j, 1] + (1 - f) * bare_fluxes.temperature_scale[i, j, 1]
        blended_fluxes.water_vapor_scale[i, j, 1] = f * vegetated_fluxes.water_vapor_scale[i, j, 1] + (1 - f) * bare_fluxes.water_vapor_scale[i, j, 1]

        # The bare tile is a single skin: its temperature is both its ground surface and
        # its skin, and its turbulent fluxes are all ground fluxes. Canopy quantities are
        # per unit vegetated area, so they are not area-weighted.
        bare_skin_temperature = bare_state.temperature[i, j, 1]
        blended_state.temperature[i, j, 1]           = f * vegetated_state.temperature[i, j, 1] + (1 - f) * bare_skin_temperature
        blended_state.specific_humidity[i, j, 1]     = f * vegetated_state.specific_humidity[i, j, 1] + (1 - f) * bare_state.specific_humidity[i, j, 1]
        blended_state.canopy[i, j, 1]                = vegetated_state.canopy[i, j, 1]
        blended_state.ground[i, j, 1]                = f * vegetated_state.ground[i, j, 1] + (1 - f) * bare_skin_temperature
        blended_state.canopy_latent_heat[i, j, 1]    = vegetated_state.canopy_latent_heat[i, j, 1]
        blended_state.ground_latent_heat[i, j, 1]    = f * vegetated_state.ground_latent_heat[i, j, 1] + (1 - f) * bare_fluxes.latent_heat[i, j, 1]
        blended_state.canopy_sensible_heat[i, j, 1]  = vegetated_state.canopy_sensible_heat[i, j, 1]
        blended_state.ground_sensible_heat[i, j, 1]  = f * vegetated_state.ground_sensible_heat[i, j, 1] + (1 - f) * bare_fluxes.sensible_heat[i, j, 1]
        blended_state.canopy_evaporation[i, j, 1]    = vegetated_state.canopy_evaporation[i, j, 1]
        blended_state.wet_canopy_latent_heat[i, j, 1] = vegetated_state.wet_canopy_latent_heat[i, j, 1]
        blended_state.land_vapor_flux[i, j, 1]       = f * vegetated_state.land_vapor_flux[i, j, 1] + (1 - f) * bare_fluxes.water_vapor[i, j, 1]
        blended_state.transpiration[i, j, 1]         = vegetated_state.transpiration[i, j, 1]
        blended_state.ground_vapor_flux[i, j, 1]     = f * vegetated_state.ground_vapor_flux[i, j, 1] + (1 - f) * bare_fluxes.water_vapor[i, j, 1]
        blended_state.canopy_water_storage[i, j, 1]  = f * vegetated_state.canopy_water_storage[i, j, 1]

        # (1 − f) Pˡ + f Pᵗʰʳᵘ, written to return Pˡ exactly when Pᵗʰʳᵘ = Pˡ.
        blended_state.throughfall[i, j, 1] = Pˡ[i, j, 1] - f * (Pˡ[i, j, 1] - vegetated_state.throughfall[i, j, 1])

        # Skin (effective radiating) temperature of the mosaic: σ T⁴ = f · ℐꜛˡʷ(vegetated) +
        # (1 − f) · ℐꜛˡʷ(bare), where the bare tile emits ϵ σ T⁴ at its skin temperature and
        # reflects (1 − ϵ) of the downwelling.
        σ, ϵ = bare_radiation.σ, bare_radiation.ϵ
        vegetated_effective_temperature = vegetated_state.effective[i, j, 1]
        ℐꜛˡʷ = ϵ * σ * bare_skin_temperature^4 - (1 - ϵ) * bare_radiation.ℐꜜˡʷ
        T⁴   = f * vegetated_effective_temperature^4 + (1 - f) * ifelse(σ > 0, ℐꜛˡʷ / σ, bare_skin_temperature^4)
        blended_state.effective[i, j, 1] = sqrt(sqrt(T⁴))

        # The ground loses heat by conduction to a bare skin, or its turbulent fluxes and net radiation ΣQ when it is its own surface.
        ΣQ = ifelse(bare_absorbs_radiation, zero(ℐꜛˡʷ), ℐꜛˡʷ + bare_radiation.ℐꜜˡʷ + (1 - bare_radiation.α) * bare_radiation.ℐꜜˢʷ)
        bare_energy_loss = surface_energy_loss(i, j, grid, bare_state.temperature, bare_fluxes, T, Λ) + ΣQ
        blended_state.ground_heat_flux[i, j, 1] = f * vegetated_state.ground_heat_flux[i, j, 1] - (1 - f) * bare_energy_loss

        # Both tiles see the same incident shortwave, so the mosaic albedo is their area weight.
        blended_state.effective_albedo[i, j, 1] =
            f * vegetated_state.effective_albedo[i, j, 1] + (1 - f) * bare_radiation.α
    end
end

land_surface_fluxes(interface::TiledLandInterface, bulk_temperature) =
    land_surface_fluxes(interface.state, interface, bulk_temperature)
radiative_surface(interface::TiledLandInterface, direct_albedo, diffuse_albedo, emissivity) =
    radiative_surface(interface.state, direct_albedo, diffuse_albedo, emissivity)

has_prognostic_state(interface::TiledLandInterface) =
    has_prognostic_state(interface.vegetated) || has_prognostic_state(interface.bare)

function set_interface_state!(interface::TiledLandInterface; vegetated = (;), bare = (;))
    set_interface_state!(interface.vegetated; vegetated...)
    set_interface_state!(interface.bare; bare...)
    return nothing
end
