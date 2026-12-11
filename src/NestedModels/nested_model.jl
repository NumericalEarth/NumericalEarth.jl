#####
##### NestedModel: an Oceananigans `AbstractModel` that pairs a child model
##### with a parent state and ticks the parent's clock during `time_step!`.
#####
#
# The child carries the actual prognostic state and the NormalFlow BCs / interior
# `Relaxation` forcings that reference the parent's `FieldTimeSeries`. Wrapping
# the child in `NestedModel` lifts the parent-sync into the integrator itself
# (where it belongs — it's not output behavior), so a plain
# `Simulation(NestedModel(parent, child))` just works.
#
# The Oceananigans model-protocol calls (`fields`, `prognostic_fields`, `architecture`, `iteration`,
# `update_state!`, `cell_advection_timescale`, ...) are forwarded to the child with explicit methods —
# NOT via `Base.getproperty`, which would silently forward typos and is discouraged (see AGENTS.md).
# `Simulation`/`run!` reads `model.clock` as a field, so `NestedModel` holds the child's clock directly
# (a shared reference). `time_step!` carries the new behavior: refresh the exchanger, step the child,
# then advance the parent to match. Child-specific state (`velocities`, `grid`, `dynamics`, ...) is
# reached explicitly through `nested.child`.

using Oceananigans: Oceananigans, AbstractModel, fields, prognostic_state, restore_prognostic_state!, prognostic_fields, set!
using Oceananigans.Advection: cell_advection_timescale
using Oceananigans.Architectures: architecture
using Oceananigans.Simulations: iteration
using Oceananigans.TimeSteppers: time_step!, update_state!

"""
    NestedModel(parent, child::AbstractModel)

Pair a `child` Oceananigans model with a `parent` state (e.g. a 3D
`PrescribedAtmosphere`). The result is itself an `AbstractModel` whose
property access and integrator-protocol methods forward to the child, except
for `time_step!`, which advances the child and then ticks the parent to
match the child's new clock time.

Construct from a `child` model directly, or use the
[`NestedSimulation`](@ref) convenience that bundles model construction and
`Simulation` wrapping.
"""
mutable struct NestedModel{P, M, X, CB, C, TS, A} <: AbstractModel{TS, A}
    parent          :: P
    child           :: M
    exchanger       :: X    # mediates parent state → child variables (see `exchange_state!`); `nothing` if unused
    child_callbacks :: CB   # callbacks added to the child's at every time step (e.g. boundary relaxation)
    clock           :: C    # shared reference to the child's clock (Simulation/run! read `model.clock`)
end

NestedModel(parent, child::AbstractModel{TS, A}, exchanger=nothing, child_callbacks=()) where {TS, A} =
    NestedModel{typeof(parent), typeof(child), typeof(exchanger), typeof(child_callbacks), typeof(child.clock), TS, A}(
        parent, child, exchanger, child_callbacks, child.clock)

# Refresh the parent-derived child state held by the exchanger to the current `time`. The exchanger
# (a NumericalEarth object; see the Breeze extension's `StateExchanger`) recomputes the child
# prognostics on the parent grid as needed. Default no-op so a bare `NestedModel(parent, child)` — or
# one whose parent needs no state transform — just forwards.
exchange_state!(exchanger, time) = nothing
exchange_state!(exchangers::NamedTuple, time) = foreach(exchanger -> exchange_state!(exchanger, time), exchangers)

# After a checkpoint restore the exchanger re-brackets at the restored `time`; no-op by default.
restart_exchange!(exchanger, time) = nothing

# Fill an exchanger's derived state before the first step; a strip parent carries one exchanger per side.
initialize_exchanger!(exchanger) = nothing
initialize_exchanger!(exchangers::NamedTuple) = foreach(initialize_exchanger!, exchangers)

# Run `initialize!(args...)` on `arch`; on `ReactantState` (NumericalEarthReactantExt) as one `@jit` program.
initialize_on!(arch, initialize!, args...) = initialize!(args...)

function Oceananigans.initialize!(nm::NestedModel)
    initialize_exchanger!(nm.exchanger)
    Oceananigans.initialize!(nm.child)
    return nothing
end

# Model-protocol dispatches, forwarded explicitly to the child.
Oceananigans.fields(nm::NestedModel)                     = fields(nm.child)
Oceananigans.prognostic_fields(nm::NestedModel)          = prognostic_fields(nm.child)
Oceananigans.Architectures.architecture(nm::NestedModel) = architecture(nm.child)
Base.eltype(nm::NestedModel)                             = eltype(nm.child)
Oceananigans.Simulations.iteration(nm::NestedModel)      = iteration(nm.child)

# Adaptive Δt: the wizard's `AdvectiveCFL` queries the simulation model, which is the
# `NestedModel` — forward to the child (the prognostic model whose grid/velocities set the CFL).
Oceananigans.Advection.cell_advection_timescale(nm::NestedModel) = cell_advection_timescale(nm.child)

# Refresh the parent-derived child state first so the child's boundary conditions / forcings see current
# values. The child's own callbacks run alongside any passed in.
function Oceananigans.TimeSteppers.update_state!(nm::NestedModel, callbacks=[]; kwargs...)
    exchange_state!(nm.exchanger, nm.clock.time)
    return update_state!(nm.child, (callbacks..., nm.child_callbacks...); kwargs...)
end

# Setting the initial state targets the child's prognostics.
Oceananigans.Fields.set!(nm::NestedModel, args...; kwargs...) = set!(nm.child, args...; kwargs...)

# Ordering: refresh the exchanger FIRST — it advances the parent's own FTS windows and fills the
# derived 2-level window — so the parent data the child interpolates over `[t, t+Δt]` is resident
# *before* the child steps. Bracket the step END (`t + Δt`), not `t`: the exchanger positions a
# 2-level window around the passed time, so refreshing at `t` leaves the whole step extrapolated
# whenever `t` lands on a parent time level (every hourly ERA5 crossing). Refreshing at `t + Δt`
# keeps the step's late stages in-window; at most a ≤Δt start-side extrapolation remains on the
# crossing step (a 2-level window cannot span a parent interval). Then step the child, and bring the
# parent to the child's new time (`advance_parent!`). `Simulation` calls
# `time_step!(model, Δt; callbacks=...)`.
function Oceananigans.TimeSteppers.time_step!(nm::NestedModel, Δt; callbacks=())
    exchange_state!(nm.exchanger, nm.clock.time + Δt)
    time_step!(nm.child, Δt; callbacks = (callbacks..., nm.child_callbacks...))
    advance_parent!(nm.parent, nm.child.clock)
    return nothing
end

# A prescribed parent is a function of time: it takes the child's clock and refreshes its state there.
# No branch on the gap between the clocks, which is a traced number inside a compiled step.
function advance_parent!(parent::AbstractPrescribedComponent, clock)
    copy_clock!(parent.clock, clock)
    update_state!(parent)
    return nothing
end

function advance_parent!(parent::BoundaryPrescribedComponent, clock)
    copy_clock!(parent.clock, clock)
    foreach(strip -> advance_parent!(strip, clock), boundary_strips(parent))
    return nothing
end

# A parent with its own dynamics integrates over the gap to the child's time.
function advance_parent!(parent, clock)
    Δt_parent = clock.time - parent.clock.time
    Δt_parent > 0 && time_step!(parent, Δt_parent)
    return nothing
end

# Rebinding the fields is for host clocks; a traced clock (NumericalEarthReactantExt) writes through its
# own numbers instead, so the two clocks stay distinct program results.
function copy_clock!(clock, source)
    clock.time = source.time
    clock.iteration = source.iteration
    clock.last_Δt = source.last_Δt
    clock.last_stage_Δt = source.last_stage_Δt
    return nothing
end

# Checkpointing: only the child has prognostic state; the parent is rebuilt at the restored time.
Oceananigans.prognostic_state(nm::NestedModel) = prognostic_state(nm.child)

function Oceananigans.restore_prognostic_state!(nm::NestedModel, state)
    restore_prognostic_state!(nm.child, state)
    advance_parent!(nm.parent, nm.child.clock)
    restart_exchange!(nm.exchanger, nm.child.clock.time)
    return nm
end

Base.summary(nm::NestedModel) = string("NestedModel(", summary(nm.parent), " → ", summary(nm.child), ")")

function Base.show(io::IO, nm::NestedModel)
    print(io, summary(nm), '\n',
              "├── parent: ", summary(nm.parent), '\n',
              "└── child:  ", summary(nm.child))
end
