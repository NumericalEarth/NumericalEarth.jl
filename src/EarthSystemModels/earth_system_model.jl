using ClimaSeaIce.SeaIceThermodynamics: melting_temperature
using Oceananigans
using Oceananigans.TimeSteppers: Clock
using Oceananigans.Grids: znode, Center
using KernelAbstractions: @kernel, @index

mutable struct EarthSystemModel{R, A, L, I, O, F, C, Arch} <: AbstractModel{Nothing, Arch}
    architecture :: Arch
    clock :: C
    radiation :: R
    atmosphere :: A
    land :: L
    sea_ice :: I
    ocean :: O
    interfaces :: F
end

const ESM = EarthSystemModel

function Base.summary(model::ESM)
    A = nameof(typeof(architecture(model)))
    return string("EarthSystemModel{$A}",
                  "(time = ", prettytime(model.clock.time), ", iteration = ", model.clock.iteration, ")")
end

function Base.show(io::IO, cm::ESM)

    if cm.sea_ice isa Simulation
        sea_ice_summary = summary(cm.sea_ice.model)
    else
        sea_ice_summary = summary(cm.sea_ice)
    end

    print(io, summary(cm), "\n")

    if cm.ocean isa Simulation
        ocean_summary = summary(cm.ocean.model)
    else
        ocean_summary = summary(cm.ocean)
    end

    print(io, "├── radiation: ", summary(cm.radiation), "\n")
    print(io, "├── atmosphere: ", summary(cm.atmosphere), "\n")
    print(io, "├── land: ", summary(cm.land), "\n")
    print(io, "├── sea_ice: ", sea_ice_summary, "\n")
    print(io, "├── ocean: ", ocean_summary, "\n")
    print(io, "└── interfaces: ", summary(cm.interfaces))
    return nothing
end

Base.eltype(model::ESM) = Base.eltype(model.interfaces.exchanger.grid)
Oceananigans.prognostic_fields(::ESM) = nothing
Oceananigans.fields(::ESM) = NamedTuple()
Oceananigans.Architectures.architecture(model::ESM) = model.architecture
Oceananigans.Simulations.iteration(model::ESM) = model.clock.iteration
Oceananigans.Simulations.timestepper(::ESM) = nothing
Oceananigans.OutputWriters.default_included_properties(::ESM) = tuple()
Oceananigans.Utils.prettytime(model::ESM) = prettytime(model.clock.time)

Oceananigans.Simulations.reset_clock!(::Nothing) = nothing
Oceananigans.TimeSteppers.update_state!(::Nothing) = nothing
# A rewound component `Simulation` must re-initialize (write t = 0 output, re-arm schedules)
# on its next `time_step!`, since the coupled `run!` only re-initializes the outer simulation.
function Oceananigans.Simulations.reset_clock!(component::Simulation)
    reset_clock!(component.model)
    component.initialized = false
    return nothing
end
Oceananigans.Simulations.reset_clock!(component) = reset!(getproperty(component, :clock))

function Oceananigans.Simulations.reset_clock!(model::ESM)
    reset!(model.clock)

    for component in components(model)
        reset_clock!(component)
    end

    # Refill the prescribed forcing windows at the rewound time; stepping does this only
    # after the first step's fluxes are computed.
    update_state!(model.atmosphere)
    update_state!(model.radiation)

    # Prognostic interface state is kept, as the state of every component is.
    model.interfaces.initialized = true

    return nothing
end

Oceananigans.TimeSteppers.reset!(model::ESM) = reset_clock!(model)

# Make sure to initialize the exchanger here
function Oceananigans.initialize!(model::ESM)
    initialize!(model.interfaces.exchanger, model)
    return nothing
end

function Oceananigans.TimeSteppers.reconcile_state!(model::ESM)
    initialize!(model)
    update_state!(model)
    return nothing
end

"""
$(TYPEDSIGNATURES)

Set the prognostic state of the atmosphere--land interface, e.g.
`set!(model; atmosphere_land_interface = (; T = 288, q = 0.01))`, and diagnose the fluxes from it.
Every prognostic variable must be given: `T` and `q` (the canopy-air node) for a
[`CanopyInterface`](@ref) with a `canopy_air_depth`, `Mᶜⁿᵖʸ` (the canopy water store, per unit
vegetated area) for a `CanopyInterface` with a `capacity_per_leaf_area`, and `T` for an
[`EnergyBalanceTemperature`](@ref) with a `heat_capacity`. A [`TiledLandInterface`](@ref)
takes one entry per tile, `(; vegetated = (; T, q), bare = (; T))`. Each value is anything
`Oceananigans.set!` accepts. The set state replaces the initial state, the solution of a
massless interface over an empty canopy water store.
"""
function Oceananigans.set!(model::ESM; atmosphere_land_interface)
    InterfaceComputations.set_interface_state!(model.interfaces.atmosphere_land_interface; atmosphere_land_interface...)
    model.interfaces.initialized = true
    reconcile_state!(model)
    return nothing
end

function remove_default_stop_callbacks!(component)
    callbacks = component.callbacks

    if !isnothing(callbacks)
        pop!(callbacks, :stop_time_exceeded, nothing)
        pop!(callbacks, :stop_iteration_exceeded, nothing)
        pop!(callbacks, :wall_time_limit_exceeded, nothing)
        pop!(callbacks, :nan_checker, nothing)
    end

    return nothing
end

reference_density(unsupported) =
    throw(ArgumentError("Cannot extract reference density from $(typeof(unsupported))"))

heat_capacity(unsupported) =
    throw(ArgumentError("Cannot deduce the heat capacity from $(typeof(unsupported))"))

# Hook called after `interfaces` is constructed and the exchange grid is known.
# Concrete radiation types (e.g. `PrescribedRadiation`) overload this to
# allocate `interface_fluxes` per-surface on the exchange grid.
allocate_interface_fluxes!(::Any, exchange_grid, surfaces) = nothing
allocate_interface_fluxes!(::Nothing, exchange_grid, surfaces) = nothing

"""
    materialize_earth_system_radiation!(atmosphere, radiation)

Return `atmosphere` with any radiation skeletons populated against the
coupled-model `radiation`. Atmospheric components that carry an internal
radiation handle (e.g. Breeze's `AtmosphereModel.radiation`) overload this to
alias their internal flux divergence onto `radiation.flux_divergence`, so the
atmosphere's tendency machinery reads from the same field the coupled
`radiation` writes. Default: no-op, returning `atmosphere` unchanged.

Called from inside the [`EarthSystemModel`](@ref) constructor, after
`ComponentInterfaces` is built (so the radiation has already been bound to the
interfaces' surface temperature — see
[`materialize_earth_system_surface_properties`](@ref)).
"""
materialize_earth_system_radiation!(atmosphere, radiation) = atmosphere

"""
$(TYPEDSIGNATURES)

Return `radiation` with the surface properties it reads bound to the coupled interfaces:
the radiating temperature, and any optics the surface computes for itself rather than
takes as configuration. Radiation components that read surface properties (e.g. Breeze's
`RadiativeTransferModel`) overload this. Default: no-op, returning `radiation` unchanged.
"""
materialize_earth_system_surface_properties(radiation, interfaces) = radiation

"""
$(TYPEDSIGNATURES)

Return the coupled model's default clock, starting at the time of the first `Simulation` among `atmosphere`
and `components` (or at zero when there is none), since a `Simulation`'s state is at its clock's time.
A `Simulation` atmosphere's clock type is fixed by its grid and cannot be coerced, so the coupled clock
adopts it (e.g. a `Float32` atmosphere gets a `Float32` coupled clock). Otherwise the clock defaults to
`Float64`: prescribed atmospheres carry a coercible clock, so `adopt_clock` reconciles them to the
authoritative model clock rather than the other way around. A calendar clock cannot be coerced either
way, so an atmosphere keeping `DateTime` time gives a coupled clock on its calendar, at its time: a
calendar has no zero to start from. On `ReactantState` the coupled clock of a `Simulation` atmosphere
is a device clock in every field, as `Clock(grid)` is, so a compiled step can advance it.
"""
function default_earth_system_clock(atmosphere, components...)
    clock = start_clock(atmosphere)
    simulations = filter(component -> component isa Simulation, (atmosphere, components...))
    isempty(simulations) && return clock
    time = first(simulations).model.clock.time
    # assign only on a difference, so a device clock's time is not aliased to the simulation's
    time == clock.time || (clock.time = time)
    return clock
end

# The clock a run starts from: zero in the time type of a `Simulation` atmosphere (NumericalEarthReactantExt
# extends `zero` for device clocks), `Float64` zero otherwise, and a calendar atmosphere's own time, since
# a calendar has no zero to start from.
start_clock(atmosphere::Simulation) = zero(atmosphere.model.clock)
start_clock(atmosphere) = Clock{Float64}(time = 0)
start_clock(atmosphere::AbstractPrescribedComponent) =
    atmosphere.clock.time isa Dates.AbstractTime ? Clock(time = atmosphere.clock.time) : Clock{Float64}(time = 0)
Base.zero(clock::Clock) = Clock{typeof(clock.time)}(time = 0)

"""
    materialize_sea_ice(sea_ice, ocean)

Return a fully-materialized `sea_ice` component that has access to the ocean's grid.
Called from inside the [`EarthSystemModel`](@ref) constructor before `ComponentInterfaces`
is built. Default: no-op, returning `sea_ice` unchanged. Sea ice types that require
grid-allocated diagnostic fields (e.g. `FreezingLimitedOceanTemperature`) overload this.
"""
materialize_sea_ice!(sea_ice, ocean) = sea_ice

"""
$(SIGNATURES)

Construct a coupled earth system model. Components are passed in struct order
(top to bottom): radiation, atmosphere, land, sea_ice, ocean. Pass `nothing`
for components that are absent. For simpler configurations, see
[`OceanOnlyModel`](@ref), [`OceanSeaIceModel`](@ref), and
[`AtmosphereOceanModel`](@ref).

Arguments
==========

- `radiation`: Radiation component, or `nothing` for a radiatively decoupled surface.
               Pass a `PrescribedRadiation` (e.g. `JRA55PrescribedRadiation(...)`) to
               enable radiative forcing.
- `atmosphere`: A representation of a possibly time-dependent atmospheric state, or `nothing`.
                For a prognostic atmosphere, use `atmosphere_simulation`. For prescribed
                atmospheric forcing, use `JRA55PrescribedAtmosphere` or `PrescribedAtmosphere`.
- `land`: Land component, or `nothing`.
- `sea_ice`: A representation of a possibly time-dependent sea ice state, or `nothing`.
             For example, the minimalist `FreezingLimitedOceanTemperature` represents
             oceanic latent heating during freezing only, but does not evolve sea ice variables.
             For prognostic sea ice use an `Oceananigans.Simulation` of `ClimaSeaIce.SeaIceModel`.
- `ocean`: A representation of a possibly time-dependent ocean state. Currently, only `Oceananigans.Simulation`s
           of `Oceananigans.HydrostaticFreeSurfaceModel` are tested.

Keyword Arguments
==================

- `clock`: Keeps track of time. Defaults to a clock whose time type matches the
  atmosphere's (`Float64` without an atmosphere), starting at the time of the first `Simulation` component.
- `ocean_reference_density`: Reference density for the ocean. Defaults to value from ocean model.
- `ocean_heat_capacity`: Heat capacity for the ocean. Defaults to value from ocean model.
- `sea_ice_reference_density`: Reference density for sea ice. Defaults to value from sea ice model.
- `sea_ice_heat_capacity`: Heat capacity for sea ice. Defaults to value from sea ice model.
- `interfaces`: Component interfaces for coupling. Defaults to `nothing` and will be constructed automatically.
  To customize the sea ice-ocean heat flux formulation, create interfaces manually using `ComponentInterfaces`.
"""
function EarthSystemModel(radiation, atmosphere, land, sea_ice, ocean;
                          clock = default_earth_system_clock(atmosphere, ocean, sea_ice, land),
                          ocean_reference_density = reference_density(ocean),
                          ocean_heat_capacity = heat_capacity(ocean),
                          sea_ice_reference_density = reference_density(sea_ice),
                          sea_ice_heat_capacity = heat_capacity(sea_ice),
                          interfaces = nothing,
                          interface_kw...) # e.g. `atmosphere_land_interface_state`

    if isnothing(radiation) && atmosphere isa AbstractPrescribedComponent
        @warn """
            `EarthSystemModel` was constructed with a `PrescribedAtmosphere` but \
            `radiation = nothing`. This means no upwelling longwave (ϵσT⁴), no \
            absorbed downwelling longwave, and no shortwave absorption — \
            results will be physically inconsistent.

            If you previously relied on `Radiation()` defaults: pass \
            `radiation = JRA55PrescribedRadiation(arch; kwargs...)` (or \
            `ECCOPrescribedRadiation`) to restore \
            radiative forcing. Pass `radiation = PrescribedRadiation(grid)` for \
            emission-only mode. To suppress this warning, build the model \
            without a `PrescribedAtmosphere` (radiatively decoupled is the \
            intended `nothing` semantics).
        """ maxlog=1
    end

    ocean   isa Simulation && remove_default_stop_callbacks!(ocean)
    sea_ice isa Simulation && remove_default_stop_callbacks!(sea_ice)

    # Enforce a single clock time type across all components
    radiation  = adopt_clock(radiation, clock)
    atmosphere = adopt_clock(atmosphere, clock)
    land       = adopt_clock(land, clock)
    sea_ice    = adopt_clock(sea_ice, clock)
    ocean      = adopt_clock(ocean, clock)

    if atmosphere isa Simulation
        if !isnothing(atmosphere.callbacks)
            pop!(atmosphere.callbacks, :stop_time_exceeded, nothing)
            pop!(atmosphere.callbacks, :stop_iteration_exceeded, nothing)
            pop!(atmosphere.callbacks, :wall_time_limit_exceeded, nothing)
            pop!(atmosphere.callbacks, :nan_checker, nothing)
        end
    end

    sea_ice = materialize_sea_ice!(sea_ice, ocean)
    validate_frazil_liquidus(ocean, sea_ice)

    # Contains information about flux contributions: bulk formula, prescribed fluxes, etc.
    if isnothing(interfaces) && !(isnothing(atmosphere) && isnothing(sea_ice))
        interfaces = ComponentInterfaces(atmosphere, ocean, sea_ice;
                                         radiation,
                                         land,
                                         ocean_reference_density,
                                         ocean_heat_capacity,
                                         sea_ice_reference_density,
                                         sea_ice_heat_capacity,
                                         interface_kw...)
    end

    # Bind the interfaces' skin temperature into the radiation, then materialize the
    # atmosphere's radiation skeletons against it — in that order, so the atmosphere's
    # proxy aliases the bound radiation. Both are no-ops by default.
    radiation  = materialize_earth_system_surface_properties(radiation, interfaces)
    atmosphere = materialize_earth_system_radiation!(atmosphere, radiation)

    arch = architecture(interfaces.exchanger.grid)

    # Allocate per-surface InterfaceRadiationFlux on the exchange grid.
    surfaces = present_surfaces(ocean, sea_ice, land)
    allocate_interface_fluxes!(radiation, interfaces.exchanger.grid, surfaces)

    earth_system_model = EarthSystemModel(arch,
                                          clock,
                                          radiation,
                                          atmosphere,
                                          land,
                                          sea_ice,
                                          ocean,
                                          interfaces)

    # Make sure the initial temperature of the ocean
    # is not below freezing and above melting near the surface
    above_freezing_ocean_temperature!(ocean, interfaces.exchanger.grid, sea_ice)
    reconcile_state!(earth_system_model)

    return earth_system_model
end

"""
$(SIGNATURES)

Keyword-only constructor for `EarthSystemModel`. Equivalent to the positional
form, but lets you pass only the components you actually have:

```julia
EarthSystemModel(; atmosphere, ocean)                       # ocean + atmosphere
EarthSystemModel(; atmosphere, sea_ice, ocean, radiation)   # full coupled
```

All keyword arguments accepted by the positional constructor are forwarded.
"""
EarthSystemModel(; radiation = nothing,
                   atmosphere = nothing,
                   land = nothing,
                   sea_ice = nothing,
                   ocean = nothing,
                   kw...) =
    EarthSystemModel(radiation, atmosphere, land, sea_ice, ocean; kw...)

"""
    components(model::ESM)

Return a named tuple of the non-`nothing` components of an Earth System `model`.
"""
function components(model::ESM)
    all_components = (atmosphere = model.atmosphere,
                      radiation  = model.radiation,
                      ocean      = model.ocean,
                      land       = model.land,
                      sea_ice    = model.sea_ice,)

    return (; filter(p -> !isnothing(last(p)), pairs(all_components))...)
end

# Determine which surfaces are present in the model — used to allocate
# per-surface diagnostic radiation flux buffers.
function present_surfaces(ocean, sea_ice, land)
    surfaces = Symbol[]
    isnothing(ocean)   || push!(surfaces, :ocean)
    isnothing(sea_ice) || push!(surfaces, :sea_ice)
    isnothing(land)    || push!(surfaces, :land)
    return Tuple(surfaces)
end

# Blacklist predicates for catching swapped positional arguments to the convenience
# constructors below. The fallback returns `true` so unfamiliar component types are
# permitted; specializations in `Oceans` and `SeaIces` set the obviously-wrong cases
# (e.g. a sea ice simulation supplied where an ocean is expected) to `false`.
is_sea_ice_component(component) = true
is_ocean_component(component) = true

function invalid_component(constructor, position, expected, received)
    return ArgumentError("$constructor expects $expected as positional argument $position, " *
                         "got a $(typeof(received)) instead")
end

"""
$(SIGNATURES)

Construct an ocean-only model without a sea ice component.
This is a convenience constructor for [`EarthSystemModel`](@ref) that sets `sea_ice`
to `FreezingLimitedOceanTemperature` (a simple freezing limiter that does not evolve sea ice variables).

The `atmosphere`, `radiation`, and `land` keywords can be used to specify prescribed
components (e.g., `JRA55PrescribedAtmosphere`). All other keyword arguments are forwarded
to `EarthSystemModel`.

```jldoctest
using NumericalEarth, Oceananigans

grid = LatitudeLongitudeGrid(GPU();
                             size = (20, 20, 4),
                             z = (-100, 0),
                             latitude = (-80, 80),
                             longitude = (0, 360),
                             halo = (6, 6, 4))

ocean = ocean_simulation(grid, closure=nothing)
set!(ocean.model, T=20, S=35, u=0.01, v=-0.005)

ocean = OceanOnlyModel(ocean)
# output

EarthSystemModel{GPU}(time = 0 seconds, iteration = 0)
├── radiation: Nothing
├── atmosphere: Nothing
├── land: Nothing
├── sea_ice: FreezingLimitedOceanTemperature
├── ocean: HydrostaticFreeSurfaceModel{CUDAGPU, LatitudeLongitudeGrid}(time = 0 seconds, iteration = 0)
└── interfaces: ComponentInterfaces
```
"""
function OceanOnlyModel(ocean; atmosphere=nothing, land=nothing, radiation=nothing, kw...)
    is_ocean_component(ocean) || throw(invalid_component(:OceanOnlyModel, 1, "an ocean simulation", ocean))
    return EarthSystemModel(radiation, atmosphere, land, default_sea_ice(), ocean; kw...)
end

"""
$(SIGNATURES)

Construct a coupled ocean--sea ice model.

This is a convenience constructor for [`EarthSystemModel`](@ref) with explicit ocean and sea ice components
and optional prescribed atmosphere, prescribed radiation, and prescribed land.

Positional arguments are `ocean` then `sea_ice`.

Example
=======

```jldoctest
using NumericalEarth, Oceananigans

grid = LatitudeLongitudeGrid(size = (20, 20, 4),
                             z = (-100, 0),
                             latitude = (-80, 80),
                             longitude = (0, 360),
                             halo = (6, 6, 4))

ocean = ocean_simulation(grid, closure=nothing)
set!(ocean.model, T=20, S=35, u=0.01, v=-0.005)

sea_ice = sea_ice_simulation(grid, ocean)

hi(λ, φ) = φ > 70 || φ < -70
set!(sea_ice.model, h=hi, ℵ=hi)

coupled_model = OceanSeaIceModel(ocean, sea_ice)

# output

EarthSystemModel{CPU}(time = 0 seconds, iteration = 0)
├── radiation: Nothing
├── atmosphere: Nothing
├── land: Nothing
├── sea_ice: SeaIceModel{CPU, LatitudeLongitudeGrid}(time = 0 seconds, iteration = 0)
├── ocean: HydrostaticFreeSurfaceModel{CPU, LatitudeLongitudeGrid}(time = 0 seconds, iteration = 0)
└── interfaces: ComponentInterfaces
```
"""
function OceanSeaIceModel(ocean, sea_ice; atmosphere=nothing, land=nothing, radiation=nothing, kw...)
    is_ocean_component(ocean) || throw(invalid_component(:OceanSeaIceModel, 1, "an ocean simulation", ocean))
    is_sea_ice_component(sea_ice) || throw(invalid_component(:OceanSeaIceModel, 2, "a sea ice simulation", sea_ice))
    return EarthSystemModel(radiation, atmosphere, land, sea_ice, ocean; kw...)
end

"""
    AtmosphereOceanModel(atmosphere, ocean; kw...)

Construct a coupled atmosphere--ocean model.
Convenience constructor for [`EarthSystemModel`](@ref) with an atmosphere and ocean
but no sea ice. All keyword arguments are forwarded to `EarthSystemModel`.
"""
function AtmosphereOceanModel(atmosphere, ocean; land=nothing, radiation=nothing, kw...)
    is_ocean_component(ocean) || throw(invalid_component(:AtmosphereOceanModel, 2, "an ocean simulation", ocean))
    return EarthSystemModel(radiation, atmosphere, land, nothing, ocean; kw...)
end

"""
$(SIGNATURES)

Construct a coupled atmosphere--land model.
Convenience constructor for [`EarthSystemModel`](@ref) with an atmosphere and
land but no ocean or sea ice. All keyword arguments are forwarded to
`EarthSystemModel`.

The atmosphere--land turbulent fluxes are computed via
`SimilarityTheoryFluxes` using land-side roughness and a β-reduced surface
specific humidity (`qᵃᵗ + β·[qⁱⁿ - qᵃᵗ]`).
"""
AtmosphereLandModel(atmosphere, land; radiation=nothing, kw...) =
    EarthSystemModel(radiation, atmosphere, land, nothing, nothing; kw...)

time(coupled_model::EarthSystemModel) = coupled_model.clock.time

# Check for NaNs in the first prognostic field (generalizes to prescribed velocities).
function Oceananigans.Diagnostics.default_nan_checker(model::EarthSystemModel)
    if isnothing(model.ocean)
        # Fall back to the surface skin temperature held at the atmosphere-land
        # interface when there is no ocean. If neither ocean nor the
        # atmosphere-land interface is present, return no NaN checker.
        T_land = surface_temperature(model.interfaces)
        isnothing(T_land) && return nothing
        return NaNChecker((; T_land))
    end

    T_ocean = ocean_temperature(model.ocean)
    return NaNChecker((; T_ocean))
end

@kernel function _above_freezing_ocean_temperature!(Tᵒᶜ, grid, Sᵒᶜ, ℵˢⁱ, liquidus)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    @inbounds begin
        for k in 1:Nz
            z  = znode(i, j, k, grid, Center(), Center(), Center())
            Tm = melting_temperature(liquidus, Sᵒᶜ[i, j, k], z)
            Tᵒᶜ[i, j, k] = max(Tᵒᶜ[i, j, k], Tm)
        end
    end
end

function above_freezing_ocean_temperature!(ocean, grid, sea_ice)
    Tᵒᶜ = ocean_temperature(ocean)
    Sᵒᶜ = ocean_salinity(ocean)
    ℵˢⁱ = sea_ice_concentration(sea_ice)
    liquidus = sea_ice.model.phase_transitions.liquidus

    arch = architecture(grid)
    @apply_regionally launch!(arch, grid, :xy, _above_freezing_ocean_temperature!,
                              Tᵒᶜ, grid, Sᵒᶜ, ℵˢⁱ, liquidus)
    fill_halo_regions!(Tᵒᶜ, ocean.model.clock, Oceananigans.fields(ocean.model))

    return nothing
end

# Extended where the ocean's frazil heat goes to a sea ice that must freeze at the same liquidus
validate_frazil_liquidus(ocean, sea_ice) = nothing

# nothing sea-ice
above_freezing_ocean_temperature!(ocean, grid, ::Nothing) = nothing

#####
##### Checkpointing
#####

function Oceananigans.prognostic_state(esm::EarthSystemModel)
    return (clock = prognostic_state(esm.clock),
            radiation = prognostic_state(esm.radiation),
            ocean = prognostic_state(esm.ocean),
            atmosphere = prognostic_state(esm.atmosphere),
            land = prognostic_state(esm.land),
            sea_ice = prognostic_state(esm.sea_ice),
            interfaces = prognostic_state(esm.interfaces))
end

refresh_atmosphere_fields!(model) = nothing

# Breeze does not checkpoint its tendencies: `initialize!` computes them before the first step. A simulation
# that has already run must initialize again to step from a restored state.
request_initialization!(component) = nothing

function request_initialization!(simulation::Simulation)
    simulation.initialized = false
    return nothing
end

function Oceananigans.restore_prognostic_state!(esm::EarthSystemModel, state)
    restore_prognostic_state!(esm.clock, state.clock)
    # Older checkpoints may not have a `radiation` entry
    restore_prognostic_state!(esm.radiation, get(state, :radiation, nothing))
    restore_prognostic_state!(esm.interfaces, state.interfaces)
    restore_prognostic_state!(esm.ocean, state.ocean)
    restore_prognostic_state!(esm.atmosphere, state.atmosphere)
    restore_prognostic_state!(esm.land, state.land)
    restore_prognostic_state!(esm.sea_ice, state.sea_ice)
    refresh_atmosphere_fields!(component_model(esm.atmosphere))
    request_initialization!(esm.atmosphere)

    # Re-solving the restored atmosphere fluxes would only converge to the solver tolerance, so reuse them
    interpolate_states!(esm)
    # Older checkpoints do not have the atmosphere-ocean and atmosphere-sea-ice interfaces
    if !hasproperty(state.interfaces, :atmosphere_sea_ice_interface)
        compute_atmosphere_fluxes!(esm)
    end
    assemble_net_fluxes!(esm)
    return esm
end

Oceananigans.restore_prognostic_state!(esm::EarthSystemModel, ::Nothing) = esm
