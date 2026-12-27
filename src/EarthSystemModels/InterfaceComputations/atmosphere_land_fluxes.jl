#####
##### The land surface of `AtmosphereSurfaceFluxes`, at one point
#####

default_al_interface_state(FT) = (temperature = BulkTemperature(),
                                  specific_humidity = FractionalHumidity(AtmosphericThermodynamics.Liquid();
                                                                         efficiency = CriticalSaturation(convert(FT, 0.75))))

# Aerodynamic roughness lengths and the zero-plane displacement are properties of the flux closure, not of the land:
# uniform 0.1 m momentum and 0.01 m scalar roughness, no displacement. They may be `Field`s of per-cell values.
function default_atmosphere_land_fluxes(FT; solver = DefaultInterfaceSolver(FT))
    return SimilarityTheoryFluxes(FT;
                                  stability_functions          = atmosphere_land_stability_functions(FT),
                                  momentum_roughness_length    = convert(FT, 0.1),
                                  temperature_roughness_length = convert(FT, 0.01),
                                  water_vapor_roughness_length = convert(FT, 0.01),
                                  solver)
end

# Distance over which a skin conducts to the bulk temperature.
thermal_exchange_depth(temperature)                                   = Inf
thermal_exchange_depth(temperature::EnergyBalanceTemperature)         = temperature.coupling.thickness
thermal_exchange_depth(temperature::CanopyInterface)                  = temperature.ground_heat_flux.thickness
thermal_exchange_depth(temperature::SkinTemperature{<:DiffusiveFlux}) = temperature.internal_flux.δ

#####
##### The prognostic state of a land interface
#####

"""
$(TYPEDSIGNATURES)

The fields of an interface's `state` that are stepped rather than diagnosed, by the names `set!` takes them: `T` and
`q`, the canopy-air node, for a `CanopyInterface` with a `canopy_air_depth`, `Mᶜⁿᵖʸ`, the canopy water store, for one
with a `capacity_per_leaf_area`, and `T` for an `EnergyBalanceTemperature` with a `heat_capacity`. Empty for a
diagnostic interface.
"""
prognostic_fields(formulation, state) = (;)
prognostic_fields(f::AtmosphereSurfaceFluxes, state) = prognostic_fields(temperature_formulation(f.interface_state), state)

prognostic_fields(c::CanopyInterface, state) =
    merge(isnothing(c.canopy_air_depth) ? (;) : (; T = state.canopy_air_temperature, q = state.canopy_air_specific_humidity),
          isnothing(c.capacity_per_leaf_area) ? (;) : (; Mᶜⁿᵖʸ = state.canopy_water_storage))

prognostic_fields(t::EnergyBalanceTemperature, state) = isnothing(t.heat_capacity) ? (;) : (; T = state.interface_temperature)

massless(f::AtmosphereSurfaceFluxes) = AtmosphereSurfaceFluxes(f.surface, f.turbulent_fluxes, massless(f.interface_state),
                                                               f.velocity_difference, f.radiative_properties,
                                                               f.altitude_correction)

# The interface temperature and humidity a prognostic formulation stored: the canopy-air node, or the skin's.
@inline stored_interface_values(formulation, previous)      = (previous.interface_temperature, previous.interface_specific_humidity)
@inline stored_interface_values(::CanopyInterface, previous) = (previous.canopy_air_temperature, previous.canopy_air_specific_humidity)

# Initial interface values for the fixed point: the bulk land temperature and its saturation humidity, or the stored
# state of a prognostic interface, which the fixed point holds.
@inline initial_interface_values(formulation, previous, T₀, q₀)                           = (T₀, q₀)
@inline initial_interface_values(c::CanopyInterface{<:Number}, previous, T₀, q₀)          = stored_interface_values(c, previous)
@inline initial_interface_values(t::EnergyBalanceTemperature{<:Number}, previous, T₀, q₀) = (first(stored_interface_values(t, previous)), q₀)

#####
##### The interface state: diagnosed without a step (`Δt = nothing`), stepped over `Δt` otherwise
#####

@inline function interface_state(::LandSurface, f, Ψₐ, inputs, previous, point, Δt)
    ℙₐ          = inputs.upper
    land        = inputs.lower
    temperature = temperature_formulation(f.interface_state)
    T           = convert_to_kelvin(land.temperature_units, land.temperature)
    FT          = typeof(T)

    Ψˡᵃ = merge(land, (T                      = T,
                       𝒮                      = land.saturation,
                       Pˡ                     = convert(FT, get(ℙₐ, :rainfall, zero(FT))),
                       Mᶜⁿᵖʸ                  = convert(FT, get(previous, :canopy_water_storage, zero(FT))),
                       thermal_exchange_depth = thermal_exchange_depth(temperature)),
                      interface_vegetation_state(specific_humidity_formulation(f.interface_state)))
    Ψᵣ = radiation_state(f.radiative_properties, T, point, inputs)

    Ψⁱⁿ = land_interface_state(temperature, f, previous, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ, Δt)

    return finalize_interface_state(temperature, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, f, ℙₐ, Δt)
end

# Diagnosed: the solve of the interface, which holds a prognostic state.
@inline function land_interface_state(temperature, f, previous, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ, ::Nothing)
    ℂᵃᵗ      = ℙₐ.thermodynamics_parameters
    FT       = typeof(Ψˡᵃ.T)
    u★       = convert(FT, 1e-4)
    q₀       = saturation_specific_humidity(ℂᵃᵗ, Ψˡᵃ.T, Ψₐ.p, interface_phase(specific_humidity_formulation(f.interface_state)))
    Tⁱⁿ, qⁱⁿ = initial_interface_values(temperature, previous, Ψˡᵃ.T, convert(FT, q₀))
    Ψⁱⁿ⁰     = AirLandInterfaceState(u★, u★, u★, zero(FT), zero(FT), convert(FT, Tⁱⁿ), convert(FT, qⁱⁿ))
    return compute_interface_state(f, Ψⁱⁿ⁰, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ, (;))
end

# Stepped: the stored state, with the similarity scales and transfer coefficients of the last diagnosis.
@inline function land_interface_state(temperature, f, previous, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ, Δt)
    FT       = typeof(Ψˡᵃ.T)
    Tⁱⁿ, qⁱⁿ = stored_interface_values(temperature, previous)
    scales   = InterfaceFluxScales(convert(FT, previous.friction_velocity),
                                   convert(FT, previous.temperature_scale),
                                   convert(FT, previous.water_vapor_scale),
                                   convert(FT, previous.temperature_transfer_coefficient),
                                   convert(FT, previous.water_vapor_transfer_coefficient))
    return AirLandInterfaceState(scales, InterfaceVelocities(zero(FT), zero(FT)), convert(FT, Tⁱⁿ), convert(FT, qⁱⁿ))
end

# The interface state and what the land's outputs need from its formulation's own solve.
@inline finalize_interface_state(formulation, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ, Δt) = (Ψⁱⁿ, Ψˡᵃ)

# The canopy's partition, at a node it holds without a step; over a step the node relaxes toward the equilibrium the
# skins were solved against and the canopy water store advances. The fluxes are those of the step-mean node.
@inline function finalize_interface_state(c::CanopyInterface, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ, Δt)
    solution   = canopy_air_space_solve(c, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ, Δt)
    canopy_air = canopy_air_state(solution, Ψⁱⁿ, Δt)
    return rebuild_interface_state(Ψⁱⁿ, Ψₐ, ℙₐ, solution.Tᵃᶜᵃⁿ, solution.qᵃᶜᵃⁿ), merge(solution, canopy_air)
end

@inline canopy_air_state(solution, Ψⁱⁿ, ::Nothing) = (Tⁿ⁺¹ = solution.Tᵃᶜᵃⁿ, qⁿ⁺¹ = solution.qᵃᶜᵃⁿ)

@inline canopy_air_state(solution, Ψⁱⁿ, Δt) =
    (Tⁿ⁺¹ = advance_canopy_air(Ψⁱⁿ.temperature, solution.equilibrium_temperature, solution.Σgᵀ, solution.Cᵀ, Δt),
     qⁿ⁺¹ = advance_canopy_air(Ψⁱⁿ.specific_humidity, solution.equilibrium_humidity, solution.Σgᵛ, solution.Cᵛ, Δt))

# Backward Euler for skin heat storage, with Newton refinement of radiation and vapor fluxes.
@inline function finalize_interface_state(t::EnergyBalanceTemperature{<:Number}, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ, Δt::Number)
    FT  = eltype(Ψⁱⁿ)
    Tⁱⁿ = Ψⁱⁿ.temperature
    C   = convert(FT, t.heat_capacity)

    Tⁿ⁺¹ = Tⁱⁿ
    for _ in 1:3
        F, Σg = skin_energy_imbalance(Tⁿ⁺¹, t, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ)
        R     = C * (Tⁿ⁺¹ - Tⁱⁿ) / Δt - F
        dR    = C / Δt + Σg
        Tⁿ⁺¹  = ifelse(dR > 0, Tⁿ⁺¹ - R / dR, Tⁿ⁺¹)
    end

    qⁿ⁺¹ = compute_interface_humidity(specific_humidity_formulation(ℙⁱⁿ.interface_state), Tⁿ⁺¹, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ)
    return rebuild_interface_state(Ψⁱⁿ, Ψₐ, ℙₐ, Tⁿ⁺¹, qⁿ⁺¹), Ψˡᵃ
end

#####
##### The land's outputs: the energy and water it receives, and a canopy's partition
#####

land_output_names(temperature) = (:surface_energy, :surface_vapor, :throughfall,
                                  :temperature_transfer_coefficient, :water_vapor_transfer_coefficient)

land_flux_names(temperature) = (:surface_energy, :surface_vapor, :throughfall)

land_flux_names(::CanopyInterface) =
    (:surface_energy, :surface_vapor, :throughfall, :canopy_evaporation, :ground_heat_flux, :canopy_latent_heat,
     :ground_latent_heat, :canopy_sensible_heat, :ground_sensible_heat, :wet_canopy_latent_heat, :transpiration)

land_output_names(::CanopyInterface) =
    (:surface_energy, :surface_vapor, :throughfall, :temperature_transfer_coefficient, :water_vapor_transfer_coefficient,
     :canopy_evaporation, :canopy_temperature, :ground_temperature, :effective_temperature, :effective_albedo,
     :ground_heat_flux, :canopy_latent_heat, :ground_latent_heat, :canopy_sensible_heat, :ground_sensible_heat,
     :wet_canopy_latent_heat, :transpiration, :canopy_air_temperature, :canopy_air_specific_humidity,
     :canopy_water_storage)

# The energy a bare land loses: its turbulent and net radiative fluxes, or the conduction into its bulk when a ground
# conductance couples the skin to it (the skin then absorbs the radiation itself).
@inline surface_energy(::Nothing, Tⁱⁿ, Tˡᵃ, fluxes) =
    (fluxes.sensible_heat + fluxes.latent_heat) +
    (fluxes.upwelling_longwave + fluxes.absorbed_longwave + fluxes.transmitted_shortwave)

@inline surface_energy(Λ, Tⁱⁿ, Tˡᵃ, fluxes) = - Λ * (Tⁱⁿ - Tˡᵃ)

@inline radiating_surface(::CanopyInterface, solution, T, Ψᵣ) =
    (solution.effective_temperature, solution.effective_albedo, one(T))

@inline function land_outputs(temperature, Ψⁱⁿ, Ψˡᵃ, fluxes)
    Λ = ground_conductance(temperature)
    return (surface_energy                   = surface_energy(Λ, fluxes.interface_temperature, Ψˡᵃ.T, fluxes),
            surface_vapor                    = fluxes.water_vapor,
            throughfall                      = Ψˡᵃ.Pˡ,
            temperature_transfer_coefficient = Ψⁱⁿ.fluxes.Ξθ,
            water_vapor_transfer_coefficient = Ψⁱⁿ.fluxes.Ξq)
end

@inline function land_outputs(::CanopyInterface, Ψⁱⁿ, solution, fluxes)
    ℒ          = solution.ℒ
    Jʷᵉᵗ       = solution.Jʷᵉᵗ
    land_vapor = (solution.𝒬ᵛˡᵉᵃᶠ + solution.𝒬ᵛᵍʳⁿᵈ) / ℒ - Jʷᵉᵗ
    return (surface_energy                   = - solution.𝒬ᵍʳⁿᵈ,
            surface_vapor                    = land_vapor,
            throughfall                      = solution.Pᵗʰʳᵘ,
            temperature_transfer_coefficient = Ψⁱⁿ.fluxes.Ξθ,
            water_vapor_transfer_coefficient = Ψⁱⁿ.fluxes.Ξq,
            canopy_evaporation               = Jʷᵉᵗ,
            canopy_temperature               = solution.Tˡᵉᵃᶠ,
            ground_temperature               = solution.Tᵍʳⁿᵈ,
            effective_temperature            = solution.effective_temperature,
            effective_albedo                 = solution.effective_albedo,
            ground_heat_flux                 = solution.𝒬ᵍʳⁿᵈ,
            canopy_latent_heat               = solution.𝒬ᵛˡᵉᵃᶠ,
            ground_latent_heat               = solution.𝒬ᵛᵍʳⁿᵈ,
            canopy_sensible_heat             = solution.𝒬ᵀˡᵉᵃᶠ,
            ground_sensible_heat             = solution.𝒬ᵀᵍʳⁿᵈ,
            wet_canopy_latent_heat           = ℒ * Jʷᵉᵗ,
            transpiration                    = solution.𝒬ᵛˡᵉᵃᶠ / ℒ - Jʷᵉᵗ,
            canopy_air_temperature           = solution.Tⁿ⁺¹,
            canopy_air_specific_humidity     = solution.qⁿ⁺¹,
            canopy_water_storage             = solution.Mᶜⁿᵖʸⁿ⁺¹)
end

#####
##### Land state derived with the formulation's own parameters
#####

"""
$(TYPEDSIGNATURES)

What an atmosphere–land formulation derives from the land's state with its own parameters, as a `NamedTuple` of
accessors such as `(field_capacity_saturation = SaturationAtSuction(ψ),)`; the land presents `accessor(land)` under
each name, beside its own `T` and `𝒮`.
"""
land_state_accessors(f::AtmosphereSurfaceFluxes)    = land_state_accessors(f.interface_state)
land_state_accessors(state::NamedTuple)             = land_state_accessors(state.specific_humidity)
land_state_accessors(specific_humidity_formulation) = NamedTuple()
land_state_accessors(q::FractionalHumidity)         = land_state_accessors(q.efficiency)

# A skin solved with the DefaultInterfaceSolver is solved for its stability between the finite bounds of the land
# stability functions, with a friction velocity in closed form at each stability. A skin with a heat capacity starts
# from the massless skin.
function validate_solver_temperature(::DefaultInterfaceSolver, fluxes, t::EnergyBalanceTemperature)
    other_solvers = isnothing(t.heat_capacity) ? "or the NestedFrictionVelocitySolver or FixedPointSolver as the solver of the fluxes" :
                                                 "or the FixedPointSolver as the solver of the fluxes"
    fluxes.stability_functions.momentum isa BoundedStabilityFunction ||
        throw(ArgumentError("an EnergyBalanceTemperature skin with the DefaultInterfaceSolver requires atmosphere_land_stability_functions, $other_solvers, found $(summary(fluxes.stability_functions))"))
    fluxes.subgrid_velocities isa ClosedFormSubgridVelocity ||
        throw(ArgumentError("an EnergyBalanceTemperature skin with the DefaultInterfaceSolver requires subgrid velocities of nothing, a Number, ConvectiveGustiness, or a SubgridVelocityCorrection of these with a static mesoscale part, $other_solvers, found $(summary(fluxes.subgrid_velocities))"))
    ψ = fluxes.stability_functions.momentum
    ζᵐⁱⁿ, ζᵐᵃˣ = -ψ.unstable.maximum_stability_parameter, ψ.stable.maximum_stability_parameter
    isfinite(ζᵐⁱⁿ) && isfinite(ζᵐᵃˣ) ||
        throw(ArgumentError("an EnergyBalanceTemperature skin with the DefaultInterfaceSolver requires finite stability bounds, $other_solvers, found [$ζᵐⁱⁿ, $ζᵐᵃˣ]"))
    return nothing
end

const land_inputs = (:temperature,
                     :temperature_units,
                     :saturation)

interface_inputs(f::AtmosphereSurfaceFluxes{<:LandSurface}) =
    (upper = (upper_inputs..., :rainfall),
     lower = (land_inputs...,
              keys(land_state_accessors(f))...))

derived_state(f::AtmosphereSurfaceFluxes{<:LandSurface}, land) = map(accessor -> accessor(land), land_state_accessors(f))

# The vegetation each humidity formulation reads: only the canopy formulations carry a leaf area index.
@inline interface_vegetation_state(q_formulation) = (;)
