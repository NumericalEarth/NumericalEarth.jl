# Currently `freshwater_flux` is the only state held here because river runoff
# and iceberg calving are the only land→ocean couplings we use. Atmosphere--land
# coupling would require additional fields (e.g. albedo, skin temperature); see
# https://github.com/NumericalEarth/NumericalEarth.jl/issues/30 for the related
# discussion of moving surface albedo to a radiation component.
mutable struct PrescribedLand{G, T, F, TI, R, D} <: AbstractPrescribedComponent
    grid :: G
    clock :: Clock{T}
    freshwater_flux :: F     # NamedTuple, e.g. (rivers=FTS, icebergs=FTS)
    times :: TI
    river_routing :: R       # `nothing`, or a `NamedTuple` of `RiverRouting` (one per
                             # freshwater component) mapping native river mouths to
                             # coastal ocean cells (see river_routing.jl)
    discharge :: D           # `nothing`, or the routed discharge on the routing's grid, by the names the ocean receives
end

function Base.summary(pl::PrescribedLand)
    Nx, Ny, Nz = size(pl.grid)
    Nt = length(pl.times)
    sz_str = string(Nx, "×", Ny, "×", Nz, "×", Nt)
    return string(sz_str, " PrescribedLand")
end

function Base.show(io::IO, pl::PrescribedLand)
    print(io, summary(pl), " on ", grid_name(pl.grid), ":", '\n')
    print(io, "├── times: ", prettysummary(pl.times), '\n')
    flux_names = keys(pl.freshwater_flux)
    print(io, "└── freshwater_flux: ", flux_names)
end

"""
$(SIGNATURES)

Return a `PrescribedLand` from a `NamedTuple` of `FieldTimeSeries` freshwater fluxes (e.g. rivers, icebergs).

Keyword Arguments
=================
- `clock`: the component's `Clock`. Default: `nothing`, a `Clock` matching the element type of `freshwater_flux`.
- `river_routing`: `NamedTuple` of [`RiverRouting`](@ref), one per component, scattering each onto coastal ocean cells conserving volume
  (see [`GloFASPrescribedLand`](@ref), [`JRA55PrescribedLand`](@ref)). Default: `nothing`, which interpolates the flux pointwise onto the ocean grid.
"""
function PrescribedLand(freshwater_flux; clock=nothing, river_routing=nothing)
    first_flux = first(freshwater_flux)
    grid = first_flux.grid
    times = first_flux.times

    if isnothing(clock)
        clock = Clock{eltype(first_flux)}(time=0)
    end

    discharge = isnothing(river_routing) ? nothing :
                map(_ -> Field{Center, Center, Nothing}(first(river_routing).grid), discharge_components(freshwater_flux))
    land = PrescribedLand(grid, clock, freshwater_flux, times, river_routing, discharge)
    update_state!(land)
    return land
end

"""
$(TYPEDSIGNATURES)

Return a `PrescribedLand` holding the freshwater components of `land` and `other`, e.g. GloFAS rivers
and GEUS icebergs. Components of `other` replace those of `land` with the same name.
"""
Base.merge(land::PrescribedLand, other::PrescribedLand) =
    PrescribedLand(merge(land.freshwater_flux, other.freshwater_flux);
                   river_routing = merge(land.river_routing, other.river_routing))

@inline function Oceananigans.TimeSteppers.update_state!(land::PrescribedLand)
    time = Time(land.clock.time)
    ftses = extract_field_time_series(land)

    for fts in ftses
        update_field_time_series!(fts, time)
    end
    isnothing(land.discharge) || route_discharge!(land)
    return nothing
end

@inline function Oceananigans.TimeSteppers.time_step!(land::PrescribedLand, Δt)
    tick!(land.clock, Δt)
    update_state!(land)
    return nothing
end

Grids.grid(land::PrescribedLand) = land.grid

#####
##### What the prescribed land presents: its river and iceberg discharge, by the names the ocean receives them under
#####

function discharge_components(freshwater_flux)
    names  = keys(freshwater_flux)
    rivers = filter(name -> name !== :icebergs, names)
    return merge(isempty(rivers)    ? NamedTuple() : (; runoff   = rivers),
                 :icebergs in names ? (; icebergs = (:icebergs,)) : NamedTuple())
end

EarthSystemModels.surface_state(land::PrescribedLand) =
    map(discharge_components(land.freshwater_flux)) do components
        reduce(+, map(name -> TimeSeriesInterpolation(land.freshwater_flux[name], land.grid; land.clock), components))
    end

EarthSystemModels.adopt_clock(land::PrescribedLand, clock) = EarthSystemModels.reclock(land, clock)

#####
##### Checkpointing
#####

function Oceananigans.prognostic_state(land::PrescribedLand)
    return (; clock = prognostic_state(land.clock))
end

function Oceananigans.restore_prognostic_state!(land::PrescribedLand, state)
    restore_prognostic_state!(land.clock, state.clock)
    update_state!(land)
    return land
end

Oceananigans.restore_prognostic_state!(land::PrescribedLand, ::Nothing) = land
