#####
##### `SlabLand` — composable slab land-surface component for
##### `EarthSystemModel` (and direct atmosphere-side coupling).
#####
##### A `SlabLand` is a 2D land model on an Oceananigans grid composed of
##### bulk energy and hydrology:
#####
#####   - `energy    :: AbstractEnergyBalance`     -- bulk temperature
#####   - `hydrology :: AbstractHydrology`         -- water + moisture availability β ∈ [0, 1]
#####
##### Canopy-air and skin storage belong to the atmosphere-land interface.
#####
##### Aerodynamic roughness lengths are a property of the atmosphere-land flux
##### closure (`atmosphere_land_fluxes`), not of the land model.
#####
##### The prognostic `temperature` and `water_storage` fields and the
##### diagnostic `saturation` field live directly on the
##### container (top-level access: `land.temperature`, `land.water_storage`,
##### `land.saturation`). The flux accumulators the coupler
##### writes are sized from each closure's `flux_variables` declaration and
##### grouped in the `fluxes` NamedTuple.
#####
##### `saturation` (𝒮) is diagnostic — recomputed from
##### `water_storage` inside `update_diagnostics!` (called at the end of
##### `time_step!`) rather than inside the per-closure update.
#####

#####
##### Helpers — assemble the flux-accumulator NamedTuple from closure declarations
#####

function merge_unique(a::NTuple, b::NTuple)
    merged = a
    for name in b
        if !(name in a)
            merged = (merged..., name)
        end
    end
    return merged
end

# Generic field-tuple builder. Each closure declares its own keys via
# `keyfn(closure)` and constructs each field via `initfn(closure, name, grid)`.
function build_closure_fields(keyfn, initfn, grid, energy, hydrology)
    keys   = merge_unique(keyfn(energy), keyfn(hydrology))
    fields = ()
    for name in keys
        if name in keyfn(energy)
            fields = (fields..., initfn(energy, name, grid))
        else
            fields = (fields..., initfn(hydrology, name, grid))
        end
    end
    return NamedTuple{keys}(fields)
end

"""
    build_flux_accumulators(grid, energy, hydrology)

Allocate the flux/forcing accumulator `NamedTuple` for a `SlabLand`.
The coupler writes into these every step; closures only read.
"""
build_flux_accumulators(grid, energy, hydrology) = build_closure_fields(flux_variables, initial_flux, grid, energy, hydrology)

"""
    build_diagnostic_accumulators(grid, energy, hydrology)

Allocate the closure-owned diagnostics `NamedTuple` (e.g. `deep_liquid_water_flux`,
`surface_runoff`, `water_storage_tendency`). One closure can write a key the
other reads (hydrology publishes `water_storage_tendency`; energy reads it for
the variable-heat-capacity correction). Closures that need no diagnostics
declare an empty tuple via `diagnostic_variables(closure) = ()`.
"""
build_diagnostic_accumulators(grid, energy, hydrology) = build_closure_fields(diagnostic_variables, initial_diagnostic, grid, energy, hydrology)

"""
$(TYPEDSIGNATURES)

Names of prognostic fields a land closure supplies beyond temperature and water storage.
Defaults to no additional fields.
"""
prognostic_variables(::Union{AbstractEnergyBalance, AbstractHydrology}) = ()

"""
$(TYPEDSIGNATURES)

Initialize a closure prognostic as a zeroed `CenterField` on `grid`.
"""
initial_prognostic(::Union{AbstractEnergyBalance, AbstractHydrology}, ::Symbol, grid) = CenterField(grid)

"""
    build_closure_prognostics(grid, energy, hydrology)

Allocate the `NamedTuple` of closure-declared prognostic `Field`s beyond the
container's own `temperature`/`water_storage` (e.g. an
[`InfiltrationCapacityRunoff`](@ref)'s `surface_water_storage`), sized from each
closure's `prognostic_variables`. Empty (`(;)`) when no closure declares any.
"""
build_closure_prognostics(grid, energy, hydrology) = build_closure_fields(prognostic_variables, initial_prognostic, grid, energy, hydrology)

#####
##### Top-level struct
#####

"""
    SlabLand{FT, G, Clk, T, W, B, F, D, E, H}

A composable slab land-surface component. The default configuration —
`SlabEnergy + BucketHydrology` — is the classic bucket slab introduced by
[Manabe (1969)](@cite manabe1969climate). Replace
either axis to swap in a different energy or hydrology closure. Aerodynamic
roughness lengths are a property of the atmosphere-land flux closure
(`atmosphere_land_fluxes`), not of the land model.

# Fields
- `grid`                  : Oceananigans grid (typically `(Nx, Ny, Flat)`).
- `clock`                 : `Oceananigans.TimeSteppers.Clock`.
- `temperature`           : prognostic bulk land temperature `T` (K).
- `water_storage`         : prognostic land water mass per area `Mˡᵃ` (kg m⁻²).
- `saturation`            : diagnostic surface saturation `𝒮 = Mˡᵃ/Mˡᵃ⁺ ∈ [0, 1]` (–).
- `fluxes`                : `NamedTuple` of flux/forcing `Field`s the coupler writes.
- `diagnostics`           : `NamedTuple` of closure-owned diagnostic `Field`s.
- `prognostic`            : `NamedTuple` of *extra* prognostic `Field`s a closure declares
                            beyond `temperature`/`water_storage` (e.g. a surface pond);
                            `(;)` when none.
- `energy`                : an `AbstractEnergyBalance` (parameters).
- `hydrology`             : an `AbstractHydrology` (parameters).
- `area_fraction`         : the share of each cell the land covers, `ℵˡᵃ`.
"""
struct SlabLand{FT, G, Clk, T, W, B, F, D, P, E, H, A} <: AbstractLand
    grid          :: G
    clock         :: Clk
    temperature   :: T
    water_storage :: W
    saturation    :: B
    fluxes        :: F
    diagnostics   :: D
    prognostic    :: P
    energy        :: E
    hydrology     :: H
    area_fraction :: A
end

# Inner-style typed constructor capturing FT.
SlabLand{FT}(grid, clock, temperature, water_storage, saturation,
             fluxes, diagnostics, prognostic, energy, hydrology, area_fraction) where FT =
    SlabLand{FT, typeof(grid), typeof(clock),
             typeof(temperature), typeof(water_storage), typeof(saturation),
             typeof(fluxes), typeof(diagnostics), typeof(prognostic),
             typeof(energy), typeof(hydrology), typeof(area_fraction)}(
                 grid, clock, temperature, water_storage, saturation,
                 fluxes, diagnostics, prognostic, energy, hydrology, area_fraction)

"""
$(SIGNATURES)

Construct a `SlabLand` with the chosen closures. The prognostic
`temperature` and `water_storage` fields and the diagnostic
`saturation` field are allocated on `grid`; the flux
accumulators the coupler writes are sized from each closure's
`flux_variables` declaration. `area_fraction` is the share of each cell the land covers, a number or a field.
Interface temperature and humidity formulations, and canopy-air or skin storage, are configured on the coupled model;
the default surface humidity is `FractionalHumidity(efficiency = CriticalSaturation(0.75))`.
"""
function SlabLand(grid;
                  energy    = SlabEnergy(eltype(grid)),
                  hydrology = BucketHydrology(eltype(grid)),
                  clock     = Clock(grid),
                  area_fraction = 1)

    temperature   = CenterField(grid)
    water_storage = CenterField(grid)
    saturation    = CenterField(grid)
    fluxes        = build_flux_accumulators(grid, energy, hydrology)
    diagnostics   = build_diagnostic_accumulators(grid, energy, hydrology)
    prognostic    = build_closure_prognostics(grid, energy, hydrology)
    FT            = eltype(grid)
    ℵ             = field((Center(), Center(), nothing), convert_if_number(FT, area_fraction), grid)
    return SlabLand{FT}(grid, clock, temperature, water_storage, saturation,
                        fluxes, diagnostics, prognostic, energy, hydrology, ℵ)
end

Base.eltype(::SlabLand{FT}) where FT = FT

function Base.summary(land::SlabLand{FT}) where FT
    A = nameof(typeof(architecture(Grids.grid(land))))
    G = nameof(typeof(Grids.grid(land)))
    return string("SlabLand{$FT, $A, $G}",
                  "(time = ", prettytime(land.clock.time),
                  ", iteration = ", land.clock.iteration, ")")
end

function Base.show(io::IO, land::SlabLand)
    print(io, summary(land), '\n',
              "├── grid:                  ", summary(Grids.grid(land)), '\n',
              "├── energy:                ", summary(land.energy), '\n',
              "├── hydrology:             ", summary(land.hydrology), '\n',
              "├── temperature:           ", summary(land.temperature), '\n',
              "├── water_storage:         ", summary(land.water_storage), '\n',
              "├── saturation:            ", summary(land.saturation), '\n',
              "├── fluxes:                ", keys(land.fluxes), '\n',
              "├── diagnostics:           ", keys(land.diagnostics), '\n',
              "└── prognostic:            ", keys(land.prognostic))
end

#####
##### Time stepping
#####

"""
    time_step!(land::SlabLand, Δt)

Advance the slab by `Δt`. Each closure runs its own `time_step!`, then
`update_state!` refreshes diagnostics. Prognostic halos are filled at
the end so atmosphere kernels reading the surface state see consistent
values.

Closure-invocation order: `hydrology → energy`. Hydrology runs first so the
energy step reads the *same* step's `water_storage_tendency` (`dMˡᵃ/dt`) and
updated `Mˡᵃ`. The conservative `WaterCoupledEnergy` closure pairs the advective
energy carried by each mass flux against `cˡ(Tˡᵃ − Tᵣ) dMˡᵃ/dt`; that
cancellation — and hence energy conservation under water exchange at the slab
temperature — is exact only when both use the mass flux hydrology actually
applied this step.

The closures see `land.clock.time = t + Δt`. Time-dependent property providers should
therefore evaluate at the post-step time (consistent with `Atmospheres` and `Radiations`),
and every `FieldTimeSeries` among them is brought into memory at that time.
"""
function Oceananigans.TimeSteppers.time_step!(land::SlabLand, Δt)
    tick!(land.clock, Δt)
    # The clock accumulates in Float64; the closures' kernels see the time at the grid's precision
    time = clock_convert(kernel_time_type(land.clock), land.clock.time)

    for fts in extract_field_time_series(land)
        update_field_time_series!(fts, Time(time))
    end

    time_step!(land.hydrology, land, Δt, time)
    time_step!(land.energy,    land, Δt, time)

    Oceananigans.TimeSteppers.update_state!(land)
    return nothing
end

"""
    update_state!(land::SlabLand)

Refresh closure-owned diagnostics and fill the halos of the land state. Order is
`hydrology → energy`: hydrology produces `saturation` (𝒮) before the energy closure
assembles any heat-capacity diagnostic from the freshly updated water storage.
"""
function Oceananigans.TimeSteppers.update_state!(land::SlabLand)
    update_diagnostics!(land.hydrology, land)
    update_diagnostics!(land.energy,    land)
    fill_halo_regions!(land.temperature)
    fill_halo_regions!(land.water_storage)
    fill_halo_regions!(land.saturation)
    map(fill_halo_regions!, values(land.prognostic))
    return nothing
end

"""
$(SIGNATURES)

Set the slab's prognostic bulk temperature `T` and water storage `M` and refresh
diagnostics in one call (so `saturation` is consistent with `M` afterward).
Either keyword can be omitted to leave that field untouched. Extra
closure-declared prognostics are set by name, e.g. `set!(land; surface_water_storage = 0.2)`.
Each value is anything `Oceananigans.set!` accepts — a `Number`, `Field`,
`AbstractOperation`, function `(λ, φ, z)`, or array — so the initial state can stay
abstract, e.g. `set!(land; T = ERA5_T2m[1] - Γ * (z_land - z_era5), M = 75)`.
"""
function Oceananigans.set!(land::SlabLand; T=nothing, M=nothing, extra_prognostics...)
    isnothing(T) || Oceananigans.set!(land.temperature,   T)
    isnothing(M) || Oceananigans.set!(land.water_storage, M)
    for (name, value) in extra_prognostics
        Oceananigans.set!(getproperty(land.prognostic, name), value)
    end
    Oceananigans.TimeSteppers.update_state!(land)
    return land
end

#####
##### Prognostic-field accessors and checkpointing
#####

# Math-named NamedTuple of the prognostic fields (`saturation` is diagnostic).
# Bare symbols within the land namespace; the `ˡᵃ` superscript is reserved for
# cross-component contexts (coupling, the all-components notation table). Extra
# closure-declared prognostics (e.g. `surface_water_storage`) are appended verbatim.
Oceananigans.prognostic_fields(land::SlabLand) =
    merge((; T = land.temperature, M = land.water_storage), land.prognostic)

# The coupler-written flux/forcing fields are staggered state: computed at the
# end of each coupled step and consumed by the next `time_step!(land, Δt)`, so
# exact restarts must carry them alongside the prognostic fields; so are the
# closures' diagnostics, such as the runoff the rivers read at the next coupling.
function Oceananigans.prognostic_state(land::SlabLand)
    return (; clock         = prognostic_state(land.clock),
              temperature   = prognostic_state(land.temperature),
              water_storage = prognostic_state(land.water_storage),
              prognostic    = map(prognostic_state, land.prognostic),
              fluxes        = map(prognostic_state, land.fluxes),
              diagnostics   = map(prognostic_state, land.diagnostics))
end

function Oceananigans.restore_prognostic_state!(land::SlabLand, state)
    restore_prognostic_state!(land.clock,         state.clock)
    restore_prognostic_state!(land.temperature,   state.temperature)
    restore_prognostic_state!(land.water_storage, state.water_storage)
    extra = hasproperty(state, :prognostic) ? state.prognostic : (;)
    for name in keys(land.prognostic)
        hasproperty(extra, name) && restore_prognostic_state!(land.prognostic[name], extra[name])
    end
    forcing = hasproperty(state, :fluxes) ? state.fluxes : (;)
    for name in keys(land.fluxes)
        hasproperty(forcing, name) && restore_prognostic_state!(land.fluxes[name], forcing[name])
    end
    diagnostics = hasproperty(state, :diagnostics) ? state.diagnostics : (;)
    for name in keys(land.diagnostics)
        hasproperty(diagnostics, name) && restore_prognostic_state!(land.diagnostics[name], diagnostics[name])
    end
    update_state!(land)
    return land
end

Oceananigans.restore_prognostic_state!(land::SlabLand, ::Nothing) = land

#####
##### Container-level accessors
#####

surface_temperature(land::SlabLand) = surface_temperature(land.energy, land)
surface_saturation(land::SlabLand)  = saturation(land.hydrology, land)
runoff(land::SlabLand)              = runoff(land.hydrology, land)

Grids.grid(land::SlabLand) = land.grid

#####
##### What the slab land presents and receives
#####

EarthSystemModels.surface_state(land::SlabLand) = (temperature       = surface_temperature(land),
                                                   saturation        = surface_saturation(land),
                                                   temperature_units = DegreesKelvin(),
                                                   area_fraction     = land.area_fraction)

EarthSystemModels.boundaries(::SlabLand) = (atmosphere_land = (:surface_energy, :surface_vapor, :throughfall),
                                              atmosphere      = (:snowfall,),
                                              ocean           = (:area_fraction,))

"""
$(SIGNATURES)

Fill the flux accumulators the land closures declare from what the land receives: `surface_energy_flux` (positive
upward, out of the slab, with the fusion heat of the snow the slab melts), `precipitation` (throughfall, snowfall and
condensation, positive into the slab), `evaporation` (the positive part of the upward vapor flux), `vapor_flux` (the
vapor drawn from the land water store, positive upward), and `liquid_water_precipitation_flux` (the throughfall, the rain
that reaches the ground past a canopy water store, and the snowfall, positive downward). The interface's fluxes, per unit
area of the cell, are divided by the land area the coupler gives the land, `min(ℵˡᵃ, 1 − ℵᵒᶜ)` with `ℵᵒᶜ` the ocean's
fraction of the cell: exact wherever `ℵˡᵃ = 1` or the ocean's fraction is uniform over the cell. The atmosphere's
snowfall is per unit area of any surface.
"""
function EarthSystemModels.apply_boundaries!(land::SlabLand, boundaries)
    J = (surface_energy_flux             = get(land.fluxes, :surface_energy_flux, nothing),
         precipitation                   = get(land.fluxes, :precipitation, nothing),
         evaporation                     = get(land.fluxes, :evaporation, nothing),
         vapor_flux                      = get(land.fluxes, :vapor_flux, nothing),
         liquid_water_precipitation_flux = get(land.fluxes, :liquid_water_precipitation_flux, nothing))
    ℒᶠ = convert(eltype(land.grid), default_latent_heat_of_fusion)
    launch!(architecture(land.grid), land.grid, :xy, _assemble_slab_land_fluxes!, J, boundaries, land.area_fraction, ℒᶠ)
    return nothing
end

@kernel function _assemble_slab_land_fluxes!(J, received, area_fraction, ℒᶠ)
    i, j = @index(Global, NTuple)

    atmosphere_land = received.atmosphere_land

    @inbounds begin
        ℵ     = min(area_fraction[i, j, 1], 1 - received.ocean.area_fraction[i, j, 1])
        ℵ⁻¹   = ifelse(ℵ > 0, 1 / ℵ, zero(ℵ))
        𝒬     = atmosphere_land.surface_energy[i, j, 1] * ℵ⁻¹
        Jᵛ    = atmosphere_land.surface_vapor[i, j, 1] * ℵ⁻¹
        Pᵗʰʳᵘ = atmosphere_land.throughfall[i, j, 1] * ℵ⁻¹
        Pˢⁿ   = received.atmosphere.snowfall[i, j, 1]
    end

    store!(J.surface_energy_flux,             i, j, 𝒬 + ℒᶠ * Pˢⁿ)
    store!(J.precipitation,                   i, j, Pᵗʰʳᵘ + Pˢⁿ + max(0, -Jᵛ))
    store!(J.evaporation,                     i, j, max(0, Jᵛ))
    store!(J.vapor_flux,                      i, j, Jᵛ)
    store!(J.liquid_water_precipitation_flux, i, j, Pᵗʰʳᵘ + Pˢⁿ)
end

function EarthSystemModels.default_formulation(::Val{:atmosphere_land}, atmosphere, land::SlabLand)
    turbulent_fluxes     = default_atmosphere_land_fluxes(eltype(land.grid))
    radiative_properties = surface_radiative_properties(atmosphere, LandSurface())

    return AtmosphereSurfaceFluxes(LandSurface(), turbulent_fluxes, default_al_interface_state(eltype(land.grid)),
                                   RelativeVelocity(), radiative_properties)
end
