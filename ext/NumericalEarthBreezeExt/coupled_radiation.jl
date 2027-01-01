#####
##### `CoupledRadiation` — a thin proxy that satisfies Breeze's radiation
##### contract (`update_radiation!`, `radiation_flux_divergence`) without
##### owning any allocations of its own. In the coupled configuration, the
##### real `Breeze.RadiativeTransferModel` lives at `EarthSystemModel.radiation`
##### and a `CoupledRadiation` lives at `atmosphere.radiation`, aliasing the
##### RTM's `flux_divergence` so Breeze's tendency machinery and the RTM's
##### update path share the same memory.
#####
##### The skeleton form `CoupledRadiation()` carries `Nothing` for both fields;
##### Breeze's tendency code reads `radiation_flux_divergence(::Nothing) = nothing`
##### and the inline `@inline radiation_flux_divergence(i,j,k,grid,::Nothing) =
##### zero(eltype(grid))` makes the radiative contribution literally zero. The
##### atmosphere runs radiatively-decoupled in this state and allocates nothing
##### extra. The materialized form holds a back-reference to the RTM and aliases
##### its `flux_divergence`; `update_radiation!` then delegates to the RTM,
##### preserving its schedule.
#####

using Accessors: @set
using Breeze.AtmosphereModels: radiation_cache_is_valid
using NumericalEarth.NestedModels: NestedModel
using NumericalEarth.EarthSystemModels.InterfaceComputations: initialize_land_interface!, initialize_ocean_interface!,
                                                              update_surface_temperature!

function Oceananigans.initialize!(model::NumericalEarth.EarthSystemModels.EarthSystemModel{<:Breeze.RadiativeTransferModel})
    Oceananigans.initialize!(model.interfaces.exchanger, model)
    if model.clock.iteration == 0
        initialize_land_interface!(model)
        initialize_ocean_interface!(model)
        update_surface_temperature!(model)
        update_state!(component_model(model.atmosphere); compute_tendencies=false)
    end
    return nothing
end

"""
$(TYPEDSIGNATURES)

A thin proxy for the radiation interface that Breeze's `AtmosphereModel`
expects. Holds an aliased `flux_divergence` field plus a back-reference to
the source `RadiativeTransferModel` so that the atmosphere's
`update_radiation!` call can delegate without the atmosphere knowing about
the real RTM.

Defaults to the *skeleton* form (`flux_divergence = nothing`,
`radiative_transfer_model = nothing`), which makes the atmosphere
radiatively decoupled with zero extra allocation.
`materialize_earth_system_radiation!` replaces the skeleton in-place when an
`EarthSystemModel` is constructed with a non-`nothing` radiation.
"""
struct CoupledRadiation{F, R}
    flux_divergence          :: F
    radiative_transfer_model :: R
    holds_restored_fluxes    :: Base.RefValue{Bool} # true from a checkpoint restore to the first stage of the next step
end

CoupledRadiation(flux_divergence, radiative_transfer_model) =
    CoupledRadiation(flux_divergence, radiative_transfer_model, Ref(false))

CoupledRadiation() = CoupledRadiation(nothing, nothing)

# From Breeze 0.14, `AtmosphereModel` validates `radiation.schedule` at construction
# (`validate_radiation(radiation, clock, arch)`); the proxy carries no schedule of its own, since the
# wrapped radiative transfer model is validated where it is built. Breeze 0.13 calls a two-argument
# method, so this one is unused there.
Breeze.AtmosphereModels.validate_radiation(::CoupledRadiation, clock, arch) = nothing
CoupledRadiation(radiative_transfer_model::Breeze.RadiativeTransferModel) =
    CoupledRadiation(radiative_transfer_model.flux_divergence, radiative_transfer_model)

Base.summary(::CoupledRadiation{Nothing, Nothing}) = "CoupledRadiation (skeleton)"
Base.summary(::CoupledRadiation) = "CoupledRadiation (materialized)"

# Breeze tendency hook: hand back the (possibly aliased) flux-divergence field.
# The (i,j,k,grid,::Nothing) inline in Breeze returns zero, so the skeleton
# form contributes nothing to the tendency without any branching here.
Breeze.AtmosphereModels.radiation_flux_divergence(r::CoupledRadiation) = r.flux_divergence

# Breeze update hook: skeleton form does nothing; materialized form delegates
# to the RTM's schedule-aware `update_radiation!`, which fires the RRTMGP
# solve when due and writes into `radiative_transfer_model.flux_divergence` —
# same memory as `r.flux_divergence`, so the atmosphere sees the update on
# the next tendency.
Breeze.AtmosphereModels.update_radiation!(::CoupledRadiation{Nothing, Nothing}, model) = nothing
function Breeze.AtmosphereModels.update_radiation!(r::CoupledRadiation, model)
    # An uninterrupted run enters a step with the fluxes that the previous step left. Initializing a
    # restored model updates its state outside a step (stage 1), when the surface temperature has already
    # advanced, so updating the fluxes there would change the first tendency. At iteration 0 both solve.
    if r.holds_restored_fluxes[]
        model.clock.stage == 1 && model.clock.iteration > 0 && return nothing
        r.holds_restored_fluxes[] = false
    end
    return Breeze.AtmosphereModels.update_radiation!(r.radiative_transfer_model, model)
end

# After the first stage of a step, Breeze only updates the fluxes of the last solve for the sun and the surface
# temperature. Without this method its fallback for an unknown radiation type would silently do nothing.
Breeze.AtmosphereModels.update_radiation_between_solves!(r::CoupledRadiation, model) =
    Breeze.AtmosphereModels.update_radiation_between_solves!(r.radiative_transfer_model, model)

# The proxy carries no state of its own: what it aliases is checkpointed with the radiative transfer model.
Oceananigans.prognostic_state(::CoupledRadiation) = nothing

# The coupled model restores the radiative transfer model before the atmosphere. Without valid saved
# fluxes, the next `update_state!` solves for them.
function Oceananigans.restore_prognostic_state!(r::CoupledRadiation, ::Nothing)
    r.holds_restored_fluxes[] = radiation_cache_is_valid(r.radiative_transfer_model)
    return r
end

Oceananigans.restore_prognostic_state!(r::CoupledRadiation{Nothing, Nothing}, ::Nothing) = r

# Time step at the EarthSystemModel level is a no-op for the RTM: the
# atmosphere's own `update_state!` (which runs each step) drives the radiation
# update via the proxy. The ESM time stepper's existing
# `!isnothing(radiation) && time_step!(radiation, Δt)` line then does nothing.
Oceananigans.TimeSteppers.time_step!(::Breeze.RadiativeTransferModel, Δt) = nothing

#####
##### Materialize a CoupledRadiation skeleton inside an atmosphere Simulation
#####

# Default (no Breeze RTM): leave the skeleton in place.
NumericalEarth.EarthSystemModels.materialize_earth_system_radiation!(atmosphere::Simulation{<:Breeze.AtmosphereModel}, ::Nothing) = atmosphere

# Real RTM: replace the AtmosphereModel's CoupledRadiation with one that
# aliases radiative_transfer_model.flux_divergence. The atmosphere is now coupled.
function NumericalEarth.EarthSystemModels.materialize_earth_system_radiation!(
        atmosphere               :: Simulation{<:Breeze.AtmosphereModel},
        radiative_transfer_model :: Breeze.RadiativeTransferModel)
    materialized = CoupledRadiation(radiative_transfer_model)
    return @set atmosphere.model.radiation = materialized
end

# Nested atmosphere: materialize the child, then rebuild the (concretely-typed) nest and
# Simulation around it; all child fields are shared by reference.
function NumericalEarth.EarthSystemModels.materialize_earth_system_radiation!(
        atmosphere               :: Simulation{<:NestedModel{<:Any, <:Simulation{<:Breeze.AtmosphereModel}}},
        radiative_transfer_model :: Breeze.RadiativeTransferModel)
    nest = atmosphere.model
    child = nest.child
    child = @set child.model.radiation = CoupledRadiation(radiative_transfer_model)
    nest = NestedModel(nest.parent, child, nest.exchanger)
    return Simulation(nest; Δt = atmosphere.Δt, verbose = atmosphere.verbose)
end
