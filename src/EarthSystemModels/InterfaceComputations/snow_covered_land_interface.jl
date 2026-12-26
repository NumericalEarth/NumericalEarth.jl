#####
##### `SnowCoveredLandInterface` — a mosaic of a land interface over snow-free ground and the same
##### interface over a snow layer; each tile runs its own interface solve and the two are
##### area-weighted by the snow cover fraction fˢⁿ. The interface owns the snow layer.
#####

"""
    struct SnowCoveredLandState

The state of a [`SnowCoveredLandInterface`](@ref): the snow layer, the precipitation split into
rain and snowfall, the blended temperatures and albedo, and the fluxes the land and the snow layer
lose, per unit cell area and positive upward.
"""
struct SnowCoveredLandState{F}
    snow_water_storage       :: F   # snow mass Mˢⁿ (kg m⁻²)
    snow_temperature         :: F   # snow temperature Tˢⁿ (K)
    snow_cover_fraction      :: F   # fˢⁿ, the area weight of the snow tile
    rain                     :: F   # liquid precipitation (kg m⁻² s⁻¹, down)
    snowfall                 :: F   # Pˢⁿ (kg m⁻² s⁻¹, down)
    temperature              :: F   # blended interface temperature
    effective                :: F   # blackbody temperature that emits the blended upwelling longwave
    effective_albedo         :: F   # blended albedo
    soil_energy_flux         :: F   # energy the land loses at its surface, with the net radiation of its tile
    soil_vapor_flux          :: F   # vapor drawn from the land water store
    throughfall              :: F   # liquid water reaching the land (kg m⁻² s⁻¹, down)
    snow_energy_flux         :: F   # energy the snow loses 𝒬ˢⁿ, with the net radiation of its tile
    snow_vapor_flux          :: F   # ground vapor flux of the snow tile Jᵛˢⁿ
    snow_throughfall         :: F   # liquid water reaching the snow Pʳⁿ (kg m⁻² s⁻¹, down)
    snow_surface_conductance :: F   # slope Σgˢⁿ of 𝒬ˢⁿ in the snow temperature (W m⁻² K⁻¹)
end

SnowCoveredLandState(grid) =
    SnowCoveredLandState(ntuple(_ -> Field{Center, Center, Nothing}(grid), Val(fieldcount(SnowCoveredLandState)))...)

Adapt.@adapt_structure SnowCoveredLandState

"""
    struct SnowCoveredLandInterface

A land interface over snow-free ground and its copy over a snow layer, with the area-weighted
fluxes and temperatures the atmosphere reads and the fluxes the land reads. The snow tile exchanges
with the snow temperature `Tˢⁿ` through a surface saturated over ice, with the snow albedo. Build it
with [`SnowCoveredLandInterface(grid, atmosphere, land; …)`](@ref) and pass it as
`atmosphere_land_interface = …` to `AtmosphereLandModel` / `ComponentInterfaces`.

Fields:
- `snow_free` : the interface over snow-free ground, an `AtmosphereInterface` or a [`TiledLandInterface`](@ref).
- `snow`      : the interface over snow, of the same kind. Prognostic state of either tile is per unit
                area of that tile.
- `snowpack`  : the [`Snowpack`](@ref).
- `fluxes`    : the blended [`AtmosphereSurfaceFluxes`](@ref).
- `state`     : the [`SnowCoveredLandState`](@ref), whose `snow_water_storage` and `snow_temperature`
                are prognostic.
"""
struct SnowCoveredLandInterface{I, S, P, FL, T}
    snow_free :: I
    snow      :: S
    snowpack  :: P
    fluxes    :: FL
    state     :: T
end

"""
$(TYPEDSIGNATURES)

Build an atmosphere–land interface with a snow layer from the `snow_free` interface and the
`snowpack`. The snow starts with no mass; set it with
`set!(model; atmosphere_land_interface = (; Mˢⁿ, Tˢⁿ))`.

`snow_fluxes` specify the turbulent transport over snow without a canopy, with the roughness
lengths of snow. Snow under a canopy, and by default all snow, keeps the transport of `snow_free`.
"""
function SnowCoveredLandInterface(grid, atmosphere, land;
                                  snow_free   = atmosphere_land_interface(grid, atmosphere, land),
                                  snowpack    = Snowpack(eltype(grid)),
                                  snow_fluxes = nothing)
    state = SnowCoveredLandState(grid)
    Oceananigans.set!(state.snow_temperature, snowpack.freezing_temperature)
    fill_halo_regions!(state.snow_temperature)
    return SnowCoveredLandInterface(snow_free, snow_tile(snow_free, grid, snowpack, snow_fluxes), snowpack,
                                    AtmosphereSurfaceFluxes(grid), state)
end

function snow_tile(interface::AtmosphereInterface, grid, snowpack, snow_fluxes)
    formulation = interface.formulation
    fluxes = snow_turbulent_fluxes(formulation.state, formulation.turbulent_fluxes, snow_fluxes)
    return build_atmosphere_land_interface(grid, fluxes, snow_surface(formulation.state, snowpack),
                                           formulation.velocity_difference)
end

snow_tile(interface::TiledLandInterface, grid, snowpack, snow_fluxes) =
    TiledLandInterface(snow_tile(interface.vegetated, grid, snowpack, snow_fluxes),
                       snow_tile(interface.bare, grid, snowpack, snow_fluxes),
                       interface.cover_fraction, AtmosphereSurfaceFluxes(grid), CanopyState(grid))

snow_turbulent_fluxes(state, fluxes, snow_fluxes) = fluxes
snow_turbulent_fluxes(state::NamedTuple, fluxes, snow_fluxes::SimilarityTheoryFluxes) = snow_fluxes

# Snow is saturated over ice, without the resistances of a soil surface.
snow_surface(state::NamedTuple, snowpack) =
    (temperature = snow_surface_temperature(state.temperature),
     specific_humidity = FractionalHumidity(AtmosphericThermodynamics.Ice(); efficiency=1))

# The snow layer is its own surface, at the snow temperature. A skin with a heat capacity stays, as prognostic
# state of the snow tile.
snow_surface_temperature(formulation) = BulkTemperature()
snow_surface_temperature(t::EnergyBalanceTemperature) = isnothing(t.heat_capacity) ? BulkTemperature() : t

snow_surface(c::CanopyInterface, snowpack) =
    CanopyInterface(DryLayerHumidity(0, c.soil_humidity.vapor_exchange, nothing, AtmosphericThermodynamics.Ice()),
                    c.canopy_humidity, c.ground_heat_flux, c.leaf_albedo, snowpack.albedo, c.maximum_canopy_emissivity,
                    snowpack.emissivity, c.extinction, c.clumping, c.leaf_boundary_layer_velocity,
                    c.undercanopy_transfer_velocity, nothing, c.canopy_air_depth, c.capacity_per_leaf_area,
                    c.inner_iterations)

# Both tiles receive the rain; the snow tile reads the snow temperature and the snow optics.
function tile_surface_inputs(coupled_model, interface)
    surface = land_surface_inputs(coupled_model)
    state = interface.state
    snow_free = merge(surface, (; liquid_precipitation = state.rain))
    snow = (land_state = merge(surface.land_state, (; T = state.snow_temperature)),
            liquid_precipitation = state.rain,
            radiation_properties = snow_radiation_properties(surface.radiation_properties, interface.snowpack))
    return snow_free, snow
end

snow_radiation_properties(::Nothing, snowpack) = nothing

function snow_radiation_properties(properties, snowpack)
    land = get(properties.surface_properties, :land, nothing)
    isnothing(land) && return properties
    return (σ = properties.σ, surface_properties = (; land = (albedo = snowpack.albedo, emissivity = snowpack.emissivity)))
end

Base.summary(::SnowCoveredLandInterface) = "SnowCoveredLandInterface"
Base.show(io::IO, interface::SnowCoveredLandInterface) =
    print(io, "SnowCoveredLandInterface(snow_free=", summary(interface.snow_free),
              ", snowpack=", summary(interface.snowpack), ")")

@inline computed_fluxes(interface::SnowCoveredLandInterface) = interface.fluxes

absorbs_radiation(::SnowCoveredLandInterface) = true

land_state_accessors(interface::SnowCoveredLandInterface) =
    merge(land_state_accessors(interface.snow_free), land_state_accessors(interface.snow))

validate_zero_plane_displacement(interface::SnowCoveredLandInterface, zᵃᵗ) =
    validate_zero_plane_displacement(interface.snow_free, zᵃᵗ)

EarthSystemModels.surface_temperature(interface::SnowCoveredLandInterface) = interface.state.temperature
EarthSystemModels.surface_temperature(interface::SnowCoveredLandInterface, ocean_interface) =
    EarthSystemModels.surface_temperature(interface)

land_surface_fluxes(interface::SnowCoveredLandInterface, bulk_temperature) =
    (energy = interface.state.soil_energy_flux, vapor = interface.state.soil_vapor_flux,
     throughfall = interface.state.throughfall)

radiative_surface(interface::SnowCoveredLandInterface, direct_albedo, diffuse_albedo, emissivity) =
    (; temperature=interface.state.effective, direct_albedo=interface.state.effective_albedo,
       diffuse_albedo=interface.state.effective_albedo, emissivity=1)

function compute_atmosphere_land_fluxes!(coupled_model, interface::SnowCoveredLandInterface)
    partition_precipitation!(coupled_model, interface)
    snow_free, snow = tile_surface_inputs(coupled_model, interface)
    compute_atmosphere_land_fluxes!(coupled_model, interface.snow_free; surface = snow_free)
    compute_atmosphere_land_fluxes!(coupled_model, interface.snow; surface = snow)
    blend_snow_cover!(coupled_model, interface, snow_free, snow)
    return nothing
end

# The tiles are stepped under the snow cover at the start of the step, and take the cover at its end.
function step_atmosphere_land_interface!(coupled_model, interface::SnowCoveredLandInterface, Δt)
    snow_free, snow = tile_surface_inputs(coupled_model, interface)
    has_prognostic_state(interface.snow_free) && step_atmosphere_land_interface!(coupled_model, interface.snow_free, Δt; surface = snow_free)
    has_prognostic_state(interface.snow)      && step_atmosphere_land_interface!(coupled_model, interface.snow, Δt; surface = snow)
    blend_snow_cover!(coupled_model, interface, snow_free, snow)

    grid = coupled_model.interfaces.exchanger.grid
    arch = architecture(grid)
    launch!(arch, grid, interface_kernel_parameters(grid), _step_snowpack!,
            interface.state, interface.snowpack, snow_free.land_state.T, ground_conductance(interface.snow_free), Δt)
    change_snow_cover!(interface.snow, interface.snow_free, arch, grid, interface.state, interface.snowpack)
    return nothing
end

function initialize_atmosphere_land_state!(coupled_model, interface::SnowCoveredLandInterface)
    partition_precipitation!(coupled_model, interface)
    snow_free, snow = tile_surface_inputs(coupled_model, interface)
    initialize_atmosphere_land_state!(coupled_model, interface.snow_free; surface = snow_free)
    initialize_atmosphere_land_state!(coupled_model, interface.snow; surface = snow)
    return nothing
end

function initialize_land_interface!(coupled_model, interface::SnowCoveredLandInterface)
    initialize_land_interface!(coupled_model, interface.snow_free)
    initialize_land_interface!(coupled_model, interface.snow)
    blend_snow_cover!(coupled_model, interface, tile_surface_inputs(coupled_model, interface)...)
    return nothing
end

function partition_precipitation!(coupled_model, interface)
    exchanger = coupled_model.interfaces.exchanger
    grid = exchanger.grid
    atmosphere_state = exchanger.atmosphere.state
    phase_partition = resolves_precipitation_phase(coupled_model.atmosphere) ? nothing : interface.snowpack.phase_partition
    launch!(architecture(grid), grid, interface_kernel_parameters(grid), _partition_precipitation!,
            interface.state.rain, interface.state.snowfall, phase_partition,
            rainfall(atmosphere_state), snowfall(atmosphere_state), atmosphere_state.T)
    return nothing
end

@kernel function _partition_precipitation!(rain, snowfall, phase_partition, Jʳⁿ, Jˢⁿ, Tᵃᵗ)
    i, j = @index(Global, NTuple)
    @inbounds rain[i, j, 1], snowfall[i, j, 1] =
        partition_precipitation(phase_partition, i, j, Jʳⁿ[i, j, 1], Jˢⁿ[i, j, 1], Tᵃᵗ[i, j, 1])
end

# What the mosaic reads from a tile that was solved over `surface`.
function tile_outputs(tile, surface)
    land_fluxes = land_surface_fluxes(tile, surface.land_state.T)
    return (; land_fluxes,
              fluxes               = computed_fluxes(tile),
              temperature          = EarthSystemModels.surface_temperature(tile),
              throughfall          = get(land_fluxes, :throughfall, surface.liquid_precipitation),
              radiative_surface    = radiative_surface(tile, nothing, nothing, nothing),
              absorbs_radiation    = absorbs_radiation(tile),
              radiation_properties = surface.radiation_properties)
end

# What the slope of a surface's energy loss reads.
exchange_surface(tile) = (; tile.fluxes, ground_conductance = ground_conductance(tile),
                            radiative_surface(tile, nothing, nothing, nothing).temperature)

# The surfaces of a tile and the area fraction of the first. A tile with a single surface has it twice.
exchange_surfaces(tile) = (exchange_surface(tile), exchange_surface(tile)), 1
exchange_surfaces(tile::TiledLandInterface) =
    (exchange_surface(tile.vegetated), exchange_surface(tile.bare)), tile.cover_fraction

function blend_snow_cover!(coupled_model, interface, snow_free_surface, snow_surface)
    exchanger = coupled_model.interfaces.exchanger
    grid = exchanger.grid
    arch = architecture(grid)
    time = coupled_model.clock.time
    radiation_state = isnothing(exchanger.radiation) ? nothing : exchanger.radiation.state
    snow_surfaces, cover_fraction = exchange_surfaces(interface.snow)
    cover_fraction, cover_fraction_time_interpolator = kernel_surface_field(cover_fraction, arch, time)

    launch!(arch, grid, interface_kernel_parameters(grid), _blend_snow_cover!,
            interface.fluxes, interface.state, tile_outputs(interface.snow_free, snow_free_surface),
            tile_outputs(interface.snow, snow_surface), snow_surfaces, cover_fraction, cover_fraction_time_interpolator,
            interface.snowpack, exchanger.atmosphere.state, thermodynamics_parameters(coupled_model.atmosphere),
            grid, Time(time), radiation_state)

    return nothing
end

# A tile's radiating temperature and albedo, its upwelling longwave ℐꜛˡʷ = ϵ σ T⁴ − (1 − ϵ) ℐꜜˡʷ, and the
# net radiation its surface loses when its interface solve does not absorb it, all positive upward.
@inline function tile_radiation(tile, i, j, grid, time, radiation_state)
    Ψᵣ = air_land_interface_radiation_state(tile.radiation_properties, radiation_state, i, j, size(grid, 3), grid, time)
    T, α, ϵ = radiating_surface(tile.radiative_surface, i, j, Ψᵣ)
    ℐꜛˡʷ = ϵ * Ψᵣ.σ * T^4 - (1 - ϵ) * Ψᵣ.ℐꜜˡʷ
    ΣQ   = ℐꜛˡʷ + Ψᵣ.ℐꜜˡʷ + (1 - α) * Ψᵣ.ℐꜜˢʷ
    return T, α, ℐꜛˡʷ, ifelse(tile.absorbs_radiation, zero(ΣQ), ΣQ), Ψᵣ.σ
end

@inline area_weighted(fˢⁿ, snow, snow_free, i, j) = @inbounds fˢⁿ * snow[i, j, 1] + (1 - fˢⁿ) * snow_free[i, j, 1]

# The slope of a snow surface's energy loss in the snow temperature per unit area: the aerodynamic heat and vapor
# conductances and the radiative conductance of the surface, in series with the conductance Λᵍʳⁿᵈ between a snow
# skin and the snow.
@inline function snow_surface_conductance(surface, atmosphere_state, ℂᵃᵗ, σ, i, j)
    @inbounds begin
        Tˢⁿ = surface.temperature[i, j, 1]
        Tᵃᵗ = atmosphere_state.T[i, j, 1]
        pᵃᵗ = atmosphere_state.p[i, j, 1]
        qᵃᵗ = atmosphere_state.q[i, j, 1]
        u★  = surface.fluxes.friction_velocity[i, j, 1]
        Ξθ  = surface.fluxes.temperature_transfer_coefficient[i, j, 1]
        Ξq  = surface.fluxes.water_vapor_transfer_coefficient[i, j, 1]
    end
    ρᵃᵗ = AtmosphericThermodynamics.air_density(ℂᵃᵗ, Tᵃᵗ, pᵃᵗ, qᵃᵗ)
    cᵖᵐ = AtmosphericThermodynamics.cp_m(ℂᵃᵗ, qᵃᵗ)
    ℒⁱ  = AtmosphericThermodynamics.latent_heat_sublim(ℂᵃᵗ, Tᵃᵗ)
    dqⁱⁿ = saturation_humidity_slope(ℂᵃᵗ, Tˢⁿ, pᵃᵗ, AtmosphericThermodynamics.Ice())
    gᵃ = ρᵃᵗ * u★ * (cᵖᵐ * Ξθ + ℒⁱ * Ξq * dqⁱⁿ) + 4 * σ * Tˢⁿ^3
    return in_series(gᵃ, surface.ground_conductance)
end

@inline in_series(gᵃ, ::Nothing) = gᵃ
@inline in_series(gᵃ, Λᵍʳⁿᵈ) = gᵃ * Λᵍʳⁿᵈ / (gᵃ + Λᵍʳⁿᵈ)

@kernel function _blend_snow_cover!(fluxes, state, snow_free, snow, snow_surfaces, cover_fraction,
                                    cover_fraction_time_interpolator, snowpack, atmosphere_state, ℂᵃᵗ,
                                    grid, time, radiation_state)
    i, j = @index(Global, NTuple)
    fˢⁿ = @inbounds snow_cover_fraction(snowpack, state.snow_water_storage[i, j, 1])

    Tˢⁿ, αˢⁿ, ℐꜛˡʷˢⁿ, ΣQˢⁿ, σ = tile_radiation(snow, i, j, grid, time, radiation_state)
    Tᵍʳⁿᵈ, αᵍʳⁿᵈ, ℐꜛˡʷᵍʳⁿᵈ, ΣQᵍʳⁿᵈ, _ = tile_radiation(snow_free, i, j, grid, time, radiation_state)
    T⁴ = ifelse(σ > 0, (fˢⁿ * ℐꜛˡʷˢⁿ + (1 - fˢⁿ) * ℐꜛˡʷᵍʳⁿᵈ) / σ, fˢⁿ * Tˢⁿ^4 + (1 - fˢⁿ) * Tᵍʳⁿᵈ^4)

    f  = clamp(stateindex(cover_fraction, i, j, 1, cover_fraction_time_interpolator), 0, 1)
    g₁ = snow_surface_conductance(snow_surfaces[1], atmosphere_state, ℂᵃᵗ, σ, i, j)
    g₂ = snow_surface_conductance(snow_surfaces[2], atmosphere_state, ℂᵃᵗ, σ, i, j)

    @inbounds begin
        fluxes.latent_heat[i, j, 1]       = area_weighted(fˢⁿ, snow.fluxes.latent_heat,       snow_free.fluxes.latent_heat,       i, j)
        fluxes.sensible_heat[i, j, 1]     = area_weighted(fˢⁿ, snow.fluxes.sensible_heat,     snow_free.fluxes.sensible_heat,     i, j)
        fluxes.water_vapor[i, j, 1]       = area_weighted(fˢⁿ, snow.fluxes.water_vapor,       snow_free.fluxes.water_vapor,       i, j)
        fluxes.x_momentum[i, j, 1]        = area_weighted(fˢⁿ, snow.fluxes.x_momentum,        snow_free.fluxes.x_momentum,        i, j)
        fluxes.y_momentum[i, j, 1]        = area_weighted(fˢⁿ, snow.fluxes.y_momentum,        snow_free.fluxes.y_momentum,        i, j)
        fluxes.friction_velocity[i, j, 1] = area_weighted(fˢⁿ, snow.fluxes.friction_velocity, snow_free.fluxes.friction_velocity, i, j)
        fluxes.temperature_scale[i, j, 1] = area_weighted(fˢⁿ, snow.fluxes.temperature_scale, snow_free.fluxes.temperature_scale, i, j)
        fluxes.water_vapor_scale[i, j, 1] = area_weighted(fˢⁿ, snow.fluxes.water_vapor_scale, snow_free.fluxes.water_vapor_scale, i, j)

        state.snow_cover_fraction[i, j, 1] = fˢⁿ
        state.temperature[i, j, 1]         = area_weighted(fˢⁿ, snow.temperature, snow_free.temperature, i, j)
        state.effective[i, j, 1]           = sqrt(sqrt(T⁴))
        state.effective_albedo[i, j, 1]    = fˢⁿ * αˢⁿ + (1 - fˢⁿ) * αᵍʳⁿᵈ

        # The snow sublimates the ground vapor flux of its tile; the land supplies the transpiration over both tiles.
        Jᵛˢⁿ = snow.land_fluxes.ground_vapor[i, j, 1]
        state.soil_energy_flux[i, j, 1] = (1 - fˢⁿ) * (snow_free.land_fluxes.energy[i, j, 1] + ΣQᵍʳⁿᵈ)
        state.snow_energy_flux[i, j, 1] = fˢⁿ * (snow.land_fluxes.energy[i, j, 1] + ΣQˢⁿ)
        state.soil_vapor_flux[i, j, 1]  = fˢⁿ * (snow.land_fluxes.vapor[i, j, 1] - Jᵛˢⁿ) + (1 - fˢⁿ) * snow_free.land_fluxes.vapor[i, j, 1]
        state.snow_vapor_flux[i, j, 1]  = fˢⁿ * Jᵛˢⁿ
        state.throughfall[i, j, 1]      = (1 - fˢⁿ) * snow_free.throughfall[i, j, 1]
        state.snow_throughfall[i, j, 1] = fˢⁿ * snow.throughfall[i, j, 1]
        state.snow_surface_conductance[i, j, 1] = fˢⁿ * (f * g₁ + (1 - f) * g₂)
    end
end

# The melt and the rain the snow does not freeze reach the land with the throughfall, and the land evaporates
# what the snow could not sublimate.
@kernel function _step_snowpack!(state, snowpack, land_temperature, Λᵍʳⁿᵈ, Δt)
    i, j = @index(Global, NTuple)
    @inbounds begin
        Mˢⁿ  = state.snow_water_storage[i, j, 1]
        Jᵛˢⁿ = state.snow_vapor_flux[i, j, 1]

        Mˢⁿⁿ⁺¹, Tˢⁿⁿ⁺¹, Jᵐᵉˡᵗ, Jˢᵘᵇ, 𝒬ˢᵒⁱ =
            snowpack_update(snowpack, Mˢⁿ, state.snow_temperature[i, j, 1], land_temperature[i, j, 1],
                            state.snowfall[i, j, 1], state.snow_throughfall[i, j, 1], Jᵛˢⁿ,
                            state.snow_energy_flux[i, j, 1], state.snow_surface_conductance[i, j, 1],
                            state.soil_energy_flux[i, j, 1], Λᵍʳⁿᵈ, convert(typeof(Mˢⁿ), Δt))

        state.snow_water_storage[i, j, 1] = Mˢⁿⁿ⁺¹
        state.snow_temperature[i, j, 1]   = Tˢⁿⁿ⁺¹
        state.throughfall[i, j, 1]       += Jᵐᵉˡᵗ
        state.soil_vapor_flux[i, j, 1]   += Jᵛˢⁿ - Jˢᵘᵇ
        state.soil_energy_flux[i, j, 1]   = 𝒬ˢᵒⁱ
    end
end

function change_snow_cover!(snow::TiledLandInterface, snow_free, args...)
    change_snow_cover!(snow.vegetated, snow_free.vegetated, args...)
    change_snow_cover!(snow.bare, snow_free.bare, args...)
    return nothing
end

function change_snow_cover!(snow, snow_free, arch, grid, state, snowpack)
    for (snow_field, snow_free_field) in zip(prognostic_fields(snow), prognostic_fields(snow_free))
        launch!(arch, grid, interface_kernel_parameters(grid), _change_snow_cover!, snow_field, snow_free_field,
                state.snow_cover_fraction, state.snow_water_storage, snowpack)
    end
    return nothing
end

# The tile that grows takes the state of the area it gains, which keeps fˢⁿ snow + (1 − fˢⁿ) snow_free.
@kernel function _change_snow_cover!(snow, snow_free, cover_fraction, snow_water_storage, snowpack)
    i, j = @index(Global, NTuple)
    @inbounds begin
        fⁿ   = cover_fraction[i, j, 1]
        fⁿ⁺¹ = snow_cover_fraction(snowpack, snow_water_storage[i, j, 1])
        # Floors, because the compiler drops an `ifelse` around a divisor before it differentiates, which leaves 0 / 0.
        covered   = ifelse(fⁿ⁺¹ > fⁿ, (fⁿ⁺¹ - fⁿ) / floored_divisor(fⁿ⁺¹), zero(fⁿ))
        uncovered = ifelse(fⁿ⁺¹ < fⁿ, (fⁿ - fⁿ⁺¹) / floored_divisor(1 - fⁿ⁺¹), zero(fⁿ))
        difference = snow_free[i, j, 1] - snow[i, j, 1]
        snow[i, j, 1]      += covered * difference
        snow_free[i, j, 1] -= uncovered * difference
    end
end

has_prognostic_state(::SnowCoveredLandInterface) = true

prognostic_fields(interface::SnowCoveredLandInterface) =
    (Mˢⁿ = interface.state.snow_water_storage, Tˢⁿ = interface.state.snow_temperature)

function set_interface_state!(interface::SnowCoveredLandInterface; Mˢⁿ, Tˢⁿ, snow_free = (;), snow = (;))
    fields = prognostic_fields(interface)
    Oceananigans.set!(fields.Mˢⁿ, Mˢⁿ)
    Oceananigans.set!(fields.Tˢⁿ, Tˢⁿ)
    foreach(fill_halo_regions!, fields)
    set_interface_state!(interface.snow_free; snow_free...)
    set_interface_state!(interface.snow; snow...)
    return nothing
end
