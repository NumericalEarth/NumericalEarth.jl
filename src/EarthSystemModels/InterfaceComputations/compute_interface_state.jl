#####
##### Solver stop criteria
#####

struct ConvergenceStopCriteria{FT}
    tolerance :: FT
    maxiter :: Int
end

@inline function iterating(Ψⁿ, Ψ⁻, iteration, convergence::ConvergenceStopCriteria)
    maxiter = convergence.maxiter
    tolerance = convergence.tolerance
    hasnt_started = iteration == 0
    reached_maxiter = iteration ≥ maxiter
    drift = abs(Ψⁿ.fluxes.u★ - Ψ⁻.fluxes.u★) + abs(Ψⁿ.fluxes.θ★ - Ψ⁻.fluxes.θ★) + abs(Ψⁿ.fluxes.q★ - Ψ⁻.fluxes.q★)
    converged = drift < tolerance
    return !(converged | reached_maxiter) | hasnt_started
end

"""
    FixedIterations(iterations)

Stop criteria running the interface fixed point, and each Newton iteration and root search, for at
most `iterations`, rather than to the tolerance of `ConvergenceStopCriteria`. The fixed point then
takes the same path on every GPU thread; the friction-velocity root search still stops early
where a trial reaches a limit of the search.
"""
struct FixedIterations{I}
    iterations :: I
end

@inline iterating(Ψⁿ, Ψ⁻, iteration, fixed::FixedIterations) = iteration < fixed.iterations

# Whether the trials xᵃ and xᵇ of a root search are still further apart than the tolerance
# and the floating-point spacing.
@inline bracketing(xᵃ, xᵇ, iteration, convergence::ConvergenceStopCriteria) =
    (abs(xᵇ - xᵃ) > max(convergence.tolerance, eps(xᵇ))) & (iteration < convergence.maxiter)

@inline bracketing(xᵃ, xᵇ, iteration, fixed::FixedIterations) = iteration < fixed.iterations

@inline converges_to_tolerance(stop_criteria) = stop_criteria isa ConvergenceStopCriteria

#####
##### Solvers for the interface state
#####

"""
    FixedPointSolver(stop_criteria)
    FixedPointSolver(FT = Oceananigans.defaults.FloatType; tolerance = 1e-8, maxiter = 100)

Solve for the interface state by fixed-point iteration of the interface fluxes, stopped by
`stop_criteria` (`ConvergenceStopCriteria(tolerance, maxiter)` by default, or e.g. `FixedIterations(8)`).
Pass as the `solver` of `SimilarityTheoryFluxes` or `CoefficientBasedFluxes`.
"""
struct FixedPointSolver{S}
    stop_criteria :: S
end

"""
    NestedFrictionVelocitySolver(stop_criteria)
    NestedFrictionVelocitySolver(FT = Oceananigans.defaults.FloatType; tolerance = 1e-8, maxiter = 100)

Solve for the interface state by nested searches, each stopped by `stop_criteria`. The outer unknown is
`x = log u★ - asinh(ζ)`, found by a bracketed search for the `x` at which the stability of the surface layer is
the stability that the interface fluxes imply. For each trial `x`, the stability `ζ` at which the momentum
relation holds with `u★ = exp(x + asinh(ζ))` is found by a bracketed search, and the skin temperature by Newton
iteration. In contrast, the `FixedPointSolver` updates all characteristic scales and the interface state
together in one loop. Pass as the `solver` of `SimilarityTheoryFluxes`.

An interface can have several states that satisfy the similarity relations and close its energy budget, as
over rough land in light wind with `atmosphere_land_stability_functions`. The search follows the stabilities
at which the momentum relation holds from the neutral one, in bounded steps, and returns the first state that
it brackets. The `DefaultInterfaceSolver` can return another, more unstable state of the same interface.

Where that search does not converge to its tolerance, a second takes the most unstable `ζ` at which the
momentum relation holds for each `x`. Where neither reaches a root, a massless `EnergyBalanceTemperature`
over land is solved as by the `DefaultInterfaceSolver` if the fluxes meet its requirements, and any other
interface by the fixed point.

At each `u★`, an interface with a sea-ice `SkinTemperature` or with a massless `EnergyBalanceTemperature`
over land has the temperature that closes its surface energy budget, and an interface with a
`BulkTemperature` has that temperature. Building an interface with any other state, such as a prognostic
skin or a `CanopyInterface`, with this solver throws an `ArgumentError`.

Example
========

```jldoctest
using NumericalEarth
using NumericalEarth.EarthSystemModels.InterfaceComputations: NestedFrictionVelocitySolver

fluxes = SimilarityTheoryFluxes(solver = NestedFrictionVelocitySolver(maxiter=50))
fluxes.solver

# output
NestedFrictionVelocitySolver(ConvergenceStopCriteria{Float64})
```
"""
struct NestedFrictionVelocitySolver{S}
    stop_criteria :: S
end

"""
    DefaultInterfaceSolver(stop_criteria)
    DefaultInterfaceSolver(FT = Oceananigans.defaults.FloatType; tolerance = 1e-8, maxiter = 100)

Solve each interface with the solver that suits its state, stopped by `stop_criteria`. A massless
`EnergyBalanceTemperature` over land with `SimilarityTheoryFluxes` is solved by nested searches for the
stability parameter at which its fluxes imply that stability, for the skin temperature that closes the
energy budget at each stability, and then for the friction velocity, because the fixed point does not
close its energy budget in calm air. Where the stability that the fluxes imply equals the stability at
several stabilities, the search returns the one that its regula falsi between the neutral stability and a
bound of the stability functions reaches, which need not be the nearest to neutral. This requires `atmosphere_land_stability_functions`, which are
bounded, and subgrid velocities with a closed form for the friction velocity. Every other interface is
solved with the `FixedPointSolver`.
"""
struct DefaultInterfaceSolver{S}
    stop_criteria :: S
end

for Solver in (:FixedPointSolver, :NestedFrictionVelocitySolver, :DefaultInterfaceSolver)
    @eval begin
        $Solver(FT::DataType = Oceananigans.defaults.FloatType; tolerance = 1e-8, maxiter = 100) =
            $Solver(ConvergenceStopCriteria(convert(FT, tolerance), maxiter))

        Base.summary(s::$Solver) = string($(string(Solver)), "(", summary(s.stop_criteria), ")")
        Base.show(io::IO, s::$Solver) = print(io, summary(s))
    end
end

# The stop criteria of the solver of a turbulent flux formulation.
@inline solver_stop_criteria(fluxes) = fluxes.solver.stop_criteria

#####
##### The solver
#####

@inline compute_interface_state(interface_formulation, initial_interface_state, atmosphere_state, interior_state,
                                radiation_state, atmosphere_properties, interior_properties, Δt = 0) =
    fixed_point_interface_state(interface_formulation, initial_interface_state, atmosphere_state, interior_state,
                                radiation_state, atmosphere_properties, interior_properties, Δt)

# Iterating condition for the characteristic scales solvers
@inline function fixed_point_interface_state(interface_formulation,
                                             initial_interface_state,
                                             atmosphere_state,
                                             interior_state,
                                             radiation_state,
                                             atmosphere_properties,
                                             interior_properties,
                                             Δt)

    Ψₐ = atmosphere_state
    Ψᵢ = interior_state
    Ψⁱⁿⁿ = Ψⁱⁿ⁻ = initial_interface_state
    stop_criteria = solver_stop_criteria(interface_formulation.turbulent_fluxes)
    iteration = 0

    while iterating(Ψⁱⁿⁿ, Ψⁱⁿ⁻, iteration, stop_criteria)
        Ψⁱⁿ⁻ = Ψⁱⁿⁿ
        Ψⁱⁿⁿ = iterate_interface_state(interface_formulation,
                                      Ψⁱⁿ⁻, Ψₐ, Ψᵢ,
                                      radiation_state,
                                      atmosphere_properties,
                                      interior_properties, Δt)
        iteration += 1
    end

    return Ψⁱⁿⁿ
end

@inline function interface_temperature_and_humidity(state::NamedTuple,
                                                    Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙⁱⁿ, ℙₐ, ℙᵢ, Δt)
    Tⁱⁿ = compute_interface_temperature(state.temperature, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙⁱⁿ, ℙₐ, ℙᵢ)
    qⁱⁿ = compute_interface_humidity(state.specific_humidity, Tⁱⁿ, Ψⁱⁿ, Ψₐ, Ψᵢ, Ψᵣ, ℙₐ)
    return Tⁱⁿ, qⁱⁿ
end

"""
$(TYPEDSIGNATURES)

Return the nth iterate of the interface state `Ψⁱⁿⁿ` computed according to the
`interface_formulation`, given the interface state at the previous iterate `Ψⁱⁿⁿ⁻¹`,
as well as the atmosphere state `Ψₐ`, the interior state `Ψᵢ`,
downwelling radiation `Qᵣ`, and the atmosphere and interior properties `ℙₐ` and `ℙᵢ`.
"""
@inline function iterate_interface_state(interface_formulation,
                                         approximate_interface_state,
                                         atmosphere_state,
                                         interior_state,
                                         radiation_state,
                                         atmosphere_properties,
                                         interior_properties,
                                         Δt)

    FT = eltype(approximate_interface_state)

    qᵃᵗ = atmosphere_state.q
    Tⁱⁿ, qⁱⁿ = interface_temperature_and_humidity(interface_formulation.state,
                                                approximate_interface_state,
                                                atmosphere_state,
                                                interior_state,
                                                radiation_state,
                                                interface_formulation,
                                                atmosphere_properties,
                                                interior_properties, Δt)

    # Compute the specific humidity increment
    Δq = qᵃᵗ - qⁱⁿ

    θᵃᵗ = surface_atmosphere_temperature(atmosphere_state, atmosphere_properties)
    Δθ = θᵃᵗ - Tⁱⁿ
    Δh = atmosphere_state.z # Assumption! The surface is at z = 0 -> Δh = zᵃᵗ - 0

    u★, θ★, q★, Ξθ, Ξq = iterate_interface_fluxes(interface_formulation.turbulent_fluxes,
                                                  Tⁱⁿ, qⁱⁿ, Δθ, Δq, Δh,
                                                  approximate_interface_state,
                                                  atmosphere_state,
                                                  interface_formulation,
                                                  atmosphere_properties)

    fluxes = InterfaceFluxScales(convert(FT, u★), convert(FT, θ★), convert(FT, q★),
                                 convert(FT, Ξθ), convert(FT, Ξq))

    return rebuild_interface_state(approximate_interface_state,
                                   fluxes,
                                   convert(FT, Tⁱⁿ),
                                   convert(FT, qⁱⁿ))
end
