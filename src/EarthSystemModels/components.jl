using Oceananigans.Grids: grid

#####
##### Temperature units
#####

struct DegreesCelsius end
struct DegreesKelvin end

const celsius_to_kelvin = 273.15
@inline convert_to_kelvin(::DegreesCelsius, T::FT) where FT = T + convert(FT, celsius_to_kelvin)
@inline convert_to_kelvin(::DegreesKelvin, T) = T

@inline convert_from_kelvin(::DegreesCelsius, T::FT) where FT = T - convert(FT, celsius_to_kelvin)
@inline convert_from_kelvin(::DegreesKelvin, T) = T

#####
##### generic defaults
#####

# Default: build the exchange grid from the ocean. When the model has no
# ocean / sea ice, fall back to the land grid (used by AtmosphereLandModel).
exchange_grid(atmosphere, ocean, sea_ice, land=nothing) = grid(ocean)
exchange_grid(atmosphere, ::Nothing, ::Nothing, land) = land.grid

# Prescribed fields are FieldTimeSeries; set a `Number` into every time slice.
# `nothing` leaves the field untouched.
set_prescribed_field!(fts, ::Nothing) = nothing

function set_prescribed_field!(fts, value::Number)
    Oceananigans.set!(fts, value)
    fill_halo_regions!(fts)
    return nothing
end

#####
##### Functions extended by sea-ice and ocean models
#####

ocean_temperature(ocean) = ZeroField()
ocean_salinity(ocean) = ZeroField()
ocean_surface_temperature(ocean) = ZeroField()
ocean_surface_salinity(ocean) = ZeroField()
ocean_surface_velocities(ocean) = ZeroField(), ZeroField()
frazil_heat(ocean) = ZeroField()

"""
$(TYPEDSIGNATURES)

Ocean velocities averaged over the top `reference_depth` meters, the reference velocities of the sea ice-ocean drag;
`reference_depth = nothing` returns `ocean_surface_velocities`.
"""
surface_layer_velocities(ocean, reference_depth) = ocean_surface_velocities(ocean)

#####
##### Functions extended by sea-ice models
#####

sea_ice_thickness(::Nothing) = ZeroField()
sea_ice_concentration(::Nothing) = ZeroField()
intercepted_snowfall(::Nothing) = ZeroField()
function default_sea_ice end

#####
##### Functions extended by atmosphere models
#####

function thermodynamics_parameters end
function molmass_dryair end
function surface_layer_height end
function boundary_layer_height end

surface_layer_height(::Nothing) = 0
boundary_layer_height(::Nothing) = 0

# Grid-aware surface-layer height, built once and cached in `interfaces.properties`.
# The generic fallback ignores the exchange grid and returns the scalar height
# (prescribed atmospheres carry a fixed measurement height); atmosphere models with
# per-column geometry (e.g. Breeze on a terrain-following grid) override this to
# materialize a 2-D field on the exchange grid.
surface_layer_height(atmosphere, exchange_grid) = surface_layer_height(atmosphere)

#####
##### Functions extended by all component models
#####

"""
    component_model(component)

Return the bare component model from a wrapper. ESM components are sometimes
passed as a bare model (e.g. `Breeze.AtmosphereModel`, `Breeze.RadiativeTransferModel`)
and sometimes as a `Simulation` wrapping that model (e.g. `Simulation{<:Breeze.AtmosphereModel}`).
Component-interface methods that need the underlying model — to reach for
`.grid`, `.velocities`, boundary conditions, etc. — call `component_model(x)` so
they can share one implementation between the wrapped and unwrapped forms. The
default unwraps a `Simulation`; the identity fallback covers bare models.
"""
@inline component_model(sim::Simulation) = sim.model
@inline component_model(component) = component

#####
##### The component contract of the coupler
#####

"""
$(SIGNATURES)

What `component` presents for the interfaces and the other components, by name: fields on the exchange grid (views and
lazy operations of its storage) and constants (numbers, units, parameter objects).
"""
surface_state(component) = NamedTuple()

"""
$(SIGNATURES)

What `component` receives, by origin, an interface of the model's `ComponentInterfaces` or a component, with the names of
the fields it reads from it: `(; atmosphere_ocean_interface = (:sensible_heat, ...), atmosphere = (:Jʳⁿ, ...))`. An
interface's fluxes are per unit area of the interface.
"""
boundaries(component) = NamedTuple()

"""
$(SIGNATURES)

Apply what `component` received, `boundaries` by origin as it declares them (a `ZeroField` where an origin is absent or
gives no field of that name), to its storage. A component none of whose interfaces is present receives `nothing`.
"""
apply_boundaries!(component, boundaries) = nothing

function interpolate_state! end
function update_net_fluxes! end

# Fallbacks for a  generic component model
update_net_fluxes!(coupled_model, component) = nothing
interpolate_state!(exchanger, grid, component, coupled_model) = nothing

"""
$(SIGNATURES)

The albedo and emissivity models `atmosphere` gives `surface` by default, `nothing` where the surface does not radiate.
"""
surface_radiative_properties(atmosphere, surface) = nothing

#####
##### Surface (skin) temperature diagnostic
#####

function surface_temperature end
surface_temperature(::Any) = nothing

#####
##### Clock type consistency across components
#####

"""
    adopt_clock(component, clock)

Return `component` reconfigured so that its clock starts at the time of the authoritative `EarthSystemModel`
`clock` and tracks time with the same time type. `EarthSystemModel` construction calls this on every component
so their clocks cannot drift apart over long runs — e.g. `Float32` and `Float64` clocks accumulating `Δt`
differently across thousands of days.

Behavior depends on how the component tracks time:

  - the generic method leaves `component` untouched, so a component with its own clock representation (e.g.
    SpeedyWeather or Veros, which track time internally) only extends this method if it needs coercion;
  - a `Simulation`, whose state is at its clock's time and whose clock type is fixed by its grid, errors when
    either differs from `clock`;
  - prescribed components that carry an Oceananigans `Clock` extend this method through `reclock`, which
    moves the clock to the time of `clock`, coerces it to the model time type, and warns when the type changes.
"""
adopt_clock(component, clock) = component
adopt_clock(::Nothing, clock) = nothing

function adopt_clock(simulation::Simulation, clock)
    time = simulation.model.clock.time
    time == clock.time || throw(ArgumentError(string("the simulation clock is at t = ", time,
                                                     " but the EarthSystemModel clock starts at t = ", clock.time)))
    same_time_type(time, clock.time) && return simulation
    throw(ArgumentError(string("the simulation clock tracks time as ", typeof(time),
                               " but the EarthSystemModel clock uses ", typeof(clock.time))))
end

same_time_type(::TT, ::ST) where {TT, ST} = ST === TT

"""
$(TYPEDSIGNATURES)

A clock for a component on `architecture` whose kernels see time as `FT`, for constructors that need one
before the grid exists (`Clock(grid)` otherwise): `Float64` time, and a device clock on `ReactantState`
(NumericalEarthReactantExt), which a compiled time step can advance.
"""
default_clock(architecture, FT) = Clock{Float64}(; time = 0, kernel_time_type = FT)

"""
$(TYPEDSIGNATURES)

The clock a prescribed component starts with when none is given: `numeric_clock` for data at
numeric `times`, and a calendar clock at the first sample for data at `DateTime`s, which only
a calendar clock indexes.
"""
default_prescribed_clock(times, numeric_clock) = numeric_clock
default_prescribed_clock(times::AbstractVector{<:Dates.AbstractTime}, numeric_clock) =
    Clock(time = first(on_architecture(CPU(), times)))

# Return a clock at `clock`'s time with its time type (or nothing if `old` already is)
function matching_clock(old::Clock, clock)
    same_time_type(old.time, clock.time) && old.time == clock.time && return nothing
    TT = typeof(clock.time)
    return Clock{TT}(time = clock.time,
                     last_Δt = old.last_Δt,
                     last_stage_Δt = old.last_stage_Δt,
                     iteration = old.iteration,
                     stage = old.stage)
end

warn_clock_coercion(component, new_clock) = same_time_type(component.clock.time, new_clock.time) ||
                                            @warn string(summary(component), " tracks time as ",  typeof(component.clock.time),
                                                         " but the EarthSystemModel clock uses ", typeof(new_clock.time),
                                                         "; coercing the component clock to keep components synchronized.")

function reclock(component, clock)
    new_clock = matching_clock(component.clock, clock)
    isnothing(new_clock) && return component
    warn_clock_coercion(component, new_clock)
    names = fieldnames(typeof(component))
    args = ntuple(i -> names[i] === :clock ? new_clock : getfield(component, i), length(names))
    return typeof(component).name.wrapper(args...)
end
