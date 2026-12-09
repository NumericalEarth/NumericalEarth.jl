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
component that occupies part of the surface presents its share as `area_fraction` (`ℵ`): of the cell, or of the surface
it lies on; a component without one spans the cell. The fluxes it gives a partner are per unit of the area it lies
within.
"""
surface_state(component) = NamedTuple()

"""
$(SIGNATURES)

What `component` receives at its `top` and `bottom`, by name: a name alone is received at cell centers and `name =>
location` at that location, both applied at once by `apply_boundaries!`; `name => field` is computed into that field of
the component from its partners' values, before the couplings compute, for a value it reads during its step. An empty
`NamedTuple` for a component that receives nothing.
"""
boundaries(component) = NamedTuple()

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

The formulation of the coupling of `upper` lying on `lower`: a surface with the surface it lies on, or the components
spanning the cell (a `NamedTuple`) with a surface. `nothing` where they do not couple.
"""
default_formulation(upper, lower) = nothing

# Whether the components spanning the cell include an atmosphere, one with thermodynamics parameters.
includes_atmosphere(spanning) = any(haskey(surface_state(component), :thermodynamics_parameters) for component in spanning)

# The radiative properties the first of the components spanning the cell covering `surface` gives it, `nothing` for none.
function spanning_radiative_properties(spanning, surface)
    for component in spanning
        properties = surface_radiative_properties(component, surface)
        isnothing(properties) || return properties
    end
    return nothing
end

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

`component` with its time tracked in the time type of `clock`: unchanged by default; an error for a `Simulation` whose
clock has another time type; for a prescribed component with an Oceananigans `Clock`, the component with a clock of that
type, and a warning (`reclock`).
"""
adopt_clock(component, clock) = component
adopt_clock(::Nothing, clock) = nothing

function adopt_clock(simulation::Simulation, clock)
    same_time_type(simulation.model.clock.time, clock.time) && return simulation
    throw(ArgumentError(string("the simulation clock tracks time as ", typeof(simulation.model.clock.time),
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

# Return a clock matching `clock`'s time type (or nothing if clocks are the same)
function matching_clock(old::Clock, clock)
    same_time_type(old.time, clock.time) && return nothing
    TT = typeof(clock.time)
    return Clock{TT}(time = convert(TT, old.time),
                     last_Δt = old.last_Δt,
                     last_stage_Δt = old.last_stage_Δt,
                     iteration = old.iteration,
                     stage = old.stage)
end

warn_clock_coercion(component, new_clock) = @warn string(summary(component), " tracks time as ",  typeof(component.clock.time),
                                                         " but the EarthSystemModel clock uses ", typeof(new_clock.time),
                                                         "; coercing the component clock to keep components synchronized.")

function reclock(component, clock)
    new_clock = matching_clock(component.clock, clock)
    isnothing(new_clock) && return component
    warn_clock_coercion(component, new_clock)
    return setproperties(component; clock = new_clock)
end
