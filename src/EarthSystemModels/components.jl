using Oceananigans.Grids: grid

#####
##### Temperature units
#####

struct DegreesCelsius end
struct DegreesKelvin end

@inline Oceananigans.Utils.getvalue(units::Union{DegreesCelsius, DegreesKelvin}, i, j, k, grid, args...) = units

const celsius_to_kelvin = 273.15
@inline convert_to_kelvin(::DegreesCelsius, T::FT) where FT = T + convert(FT, celsius_to_kelvin)
@inline convert_to_kelvin(::DegreesKelvin, T) = T

@inline convert_from_kelvin(::DegreesCelsius, T::FT) where FT = T - convert(FT, celsius_to_kelvin)
@inline convert_from_kelvin(::DegreesKelvin, T) = T

@inline convert_to_celsius(::DegreesCelsius, T) = T
@inline convert_to_celsius(::DegreesKelvin, T::FT) where FT = T - convert(FT, celsius_to_kelvin)

#####
##### generic defaults
#####

Oceananigans.Grids.grid(simulation::Simulation) = grid(simulation.model)

# Prescribed fields are FieldTimeSeries; set a `Number` into every time slice.
# `nothing` leaves the field untouched.
set_prescribed_field!(fts, ::Nothing) = nothing

function set_prescribed_field!(fts, value::Number)
    Oceananigans.set!(fts, value)
    fill_halo_regions!(fts)
    return nothing
end

#####
##### Functions extended by atmosphere models
#####

function molmass_dryair end

#####
##### Functions extended by all component models
#####

"""
$(SIGNATURES)

The model of `component`: the model a `Simulation` wraps, the component itself otherwise.
"""
@inline component_model(sim::Simulation) = sim.model
@inline component_model(component) = component

#####
##### The component contract of the coupler
#####

"""
    surface_state(component)

What `component` presents for its partners, by name: values, two-dimensional fields on its own grid at any horizontal
location (views and lazy operations of its storage), and constants, anything else (numbers, parameter objects). A
surface (the ocean, the sea ice, the land) presents its share as `area_fraction` (`ℵ`): of the surface it lies on (the
sea ice, of the ocean), of the cell otherwise. The fluxes it gives a partner are per unit of the area it lies within.
"""
surface_state(component) = NamedTuple()

"""
$(SIGNATURES)

What `component` receives at its `top` and `bottom`: the names, applied at once by `apply_boundaries!`. An empty
`NamedTuple` for a component that receives nothing. A name receives itself unless `boundary_sums` makes it a sum.
"""
boundaries(component) = NamedTuple()

"""
$(SIGNATURES)

The names `component` receives as a sum of other names, each with the names it sums: `(; heat = (:sensible_heat, ...))`.
"""
boundary_sums(component) = NamedTuple()

"""
$(SIGNATURES)

Apply what `component` received, `boundaries.top` and `boundaries.bottom` by name (a `ZeroField` where nothing
reaches it), to its storage.
"""
apply_boundaries!(component, boundaries) = nothing

# Write `value` into a component's storage at `(i, j)`; a storage the component does not have is `nothing`.
@inline store!(::Nothing, i, j, value) = nothing
@inline store!(J, i, j, value) = @inbounds J[i, j, 1] = value

"""
$(SIGNATURES)

The formulation of a coupling of `earth_system_partners` between `partners`: its declared upper partners in order
(`nothing` for an absent one), then its lower partner. `nothing` where no formulation couples them.
"""
default_formulation(partners...) = nothing

"""
$(SIGNATURES)

The albedo and emissivity models `radiation` gives `surface`, or `nothing` where it does not cover it.
"""
surface_radiative_properties(radiation, surface) = nothing

#####
##### Clock type consistency across components
#####

"""
$(SIGNATURES)

`component` with its clock at the time of `clock` and its time tracked in the time type of `clock`: unchanged by
default; an error for a `Simulation` whose clock is at another time or has another time type; for a prescribed component
with an Oceananigans `Clock`, the component with a clock at that time and of that type, and a warning when the type
changes (`reclock`).
"""
adopt_clock(component, clock) = component
adopt_clock(::Nothing, clock) = nothing

function adopt_clock(simulation::Simulation, clock)
    time = simulation.model.clock.time
    if time != clock.time
        throw(ArgumentError(string("the simulation clock is at t = ", time, " but the EarthSystemModel clock starts at t = ",
                                   clock.time)))
    elseif same_time_type(time, clock.time)
        return simulation
    else
        throw(ArgumentError(string("the simulation clock tracks time as ", typeof(time),
                                   " but the EarthSystemModel clock uses ", typeof(clock.time))))
    end
end

same_time_type(::TT, ::ST) where {TT, ST} = ST === TT

"""
$(TYPEDSIGNATURES)

A clock for a component on `architecture` whose kernels see time as `FT`, for constructors that need one
before the grid exists (`Clock(grid)` otherwise): `Float64` time, and a device clock on `ReactantState`
(NumericalEarthReactantExt), which a compiled time step can advance.
"""
default_clock(architecture, FT) = Clock{Float64}(; time = 0, kernel_time_type = FT)

# Return a clock at `clock`'s time with its time type (or nothing if `old` already is)
function matching_clock(old::Clock, clock)
    if same_time_type(old.time, clock.time) && old.time == clock.time
        return nothing
    end
    TT = typeof(clock.time)
    return Clock{TT}(time = clock.time,
                     last_Δt = old.last_Δt,
                     last_stage_Δt = old.last_stage_Δt,
                     iteration = old.iteration,
                     stage = old.stage)
end

function warn_clock_coercion(component, new_clock)
    if !same_time_type(component.clock.time, new_clock.time)
        @warn string(summary(component), " tracks time as ",  typeof(component.clock.time),
                     " but the EarthSystemModel clock uses ", typeof(new_clock.time),
                     "; coercing the component clock to keep components synchronized.")
    end
    return nothing
end

function reclock(component, clock)
    new_clock = matching_clock(component.clock, clock)
    if isnothing(new_clock)
        return component
    end
    warn_clock_coercion(component, new_clock)
    return setproperties(component; clock = new_clock)
end
