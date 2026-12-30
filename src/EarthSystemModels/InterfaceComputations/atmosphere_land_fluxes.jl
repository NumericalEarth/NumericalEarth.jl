using Oceananigans.Grids: inactive_node

# Distance over which a skin conducts to the bulk temperature.
thermal_exchange_depth(temperature) = Inf
thermal_exchange_depth(temperature::EnergyBalanceTemperature) = temperature.coupling.thickness
thermal_exchange_depth(temperature::CanopyInterface) = temperature.ground_heat_flux.thickness
thermal_exchange_depth(temperature::SkinTemperature{<:DiffusiveFlux}) = temperature.internal_flux.δ

#####
##### Atmosphere-Land interface constructor

atmosphere_land_interface(grid, ::Nothing,    land;     kw...) = nothing
atmosphere_land_interface(grid, atmosphere, ::Nothing; kw...) = nothing
atmosphere_land_interface(grid, ::Nothing,  ::Nothing; kw...) = nothing

"""
$(SIGNATURES)

Build the atmosphere–land interface. `state` specifies the interface-state formulation:
a named tuple of `temperature` and `specific_humidity` models, or a `CanopyInterface`
that solves the coupled canopy and ground balances. A `CanopyInterface` with a
`canopy_air_depth` or a `capacity_per_leaf_area`, or an [`EnergyBalanceTemperature`](@ref) with a
`heat_capacity`, makes the interface state prognostic. `fluxes` and `velocity_difference` specify turbulent
transport and relative motion, `radiative_properties` the land's albedo and emissivity (a
`SurfaceRadiationProperties`, or `nothing` for a land that does not radiate).

The flux closure's roughness lengths and zero-plane displacement may be per-cell
`Field`s at `(Center, Center, Nothing)` on `grid` — for example from
`urban_roughness` or a canopy roughness closure — localized to each cell before the
Monin--Obukhov solve.
"""
function atmosphere_land_interface(grid, atmosphere, land;
                                   fluxes               = default_atmosphere_land_fluxes(land, eltype(grid)),
                                   state                = default_al_interface_state(land),
                                   velocity_difference  = RelativeVelocity(),
                                   radiative_properties = surface_radiative_properties(atmosphere, LandSurface()))
    return build_atmosphere_land_interface(grid, fluxes, state, velocity_difference, radiative_properties)
end

# A massless skin is solved for its stability between the finite bounds of the land stability functions, with a
# friction velocity in closed form at each stability. A skin with a heat capacity starts from the massless skin.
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

function build_atmosphere_land_interface(grid, fluxes, state, velocity_difference, radiative_properties)
    validate_flux_formulation(fluxes, grid)
    validate_interface_solver(fluxes, state)
    al_fluxes = AtmosphereSurfaceFluxes(grid)
    formulation = InterfaceFormulation(LandSurface(), fluxes, state, velocity_difference, radiative_properties)
    return AtmosphereInterface(al_fluxes, build_interface_state(temperature_formulation(state), grid), formulation)
end

@inline build_interface_state(temperature_formulation, grid) = TemperatureHumidityState(grid)
@inline build_interface_state(surface::CanopyInterface, grid) = CanopyState(grid)

function initialize_land_interface!(coupled_model)
    interface = coupled_model.interfaces.atmosphere_land_interface
    isnothing(interface) && return nothing
    exchanger = coupled_model.interfaces.exchanger
    EarthSystemModels.interpolate_state!(exchanger.land, exchanger.grid, coupled_model.land, coupled_model)
    initialize_land_interface!(coupled_model, interface)
    return nothing
end

function initialize_land_interface!(coupled_model, interface)
    exchanger = coupled_model.interfaces.exchanger
    grid = exchanger.grid
    arch = architecture(grid)
    clock = coupled_model.clock
    state_formulation = interface.formulation.state
    leaf_area_index = canopy_leaf_area_index(specific_humidity_formulation(state_formulation))
    vegetation, time_interpolator = kernel_surface_field(leaf_area_index, arch, clock.time)
    # A prognostic temperature that was set, restored or stepped is kept.
    keep_temperature = coupled_model.interfaces.initialized && haskey(prognostic_fields(interface), :T)
    launch!(arch, grid, interface_kernel_parameters(grid), _initialize_land_interface!, interface.state,
            exchanger.land.state.temperature, grid, clock, state_formulation, vegetation, time_interpolator, keep_temperature)
    return nothing
end

@kernel function _initialize_land_interface!(state, bulk_temperature, grid, clock, state_formulation,
                                             vegetation, time_interpolator, keep_temperature)
    i, j = @index(Global, NTuple)
    formulation = local_interface_formulation(state_formulation, i, j)
    vegetation_state = interface_vegetation_state(i, j, grid, formulation, vegetation, time_interpolator)
    T = state2dindex(bulk_temperature, i, j, grid, Time(clock.time))
    Tⁱⁿ = @inbounds ifelse(keep_temperature, state.temperature[i, j, 1], T)
    initialize_interface_state!(state, i, j, Tⁱⁿ, T, formulation, vegetation_state)
end

@inline function initialize_interface_state!(state, i, j, Tⁱⁿ, T, formulation, vegetation)
    @inbounds state.temperature[i, j, 1] = Tⁱⁿ
    return nothing
end

@inline function initialize_interface_state!(state::CanopyState, i, j, Tⁱⁿ, T, c, vegetation)
    transmittance = canopy_transmittance(c.extinction, c.clumping, vegetation.leaf_area_index)
    @inbounds begin
        state.temperature[i, j, 1] = Tⁱⁿ
        state.canopy[i, j, 1] = T
        state.ground[i, j, 1] = T
        state.effective[i, j, 1] = T
        state.effective_albedo[i, j, 1] = (1 - transmittance) * c.leaf_albedo + transmittance * c.ground_albedo
    end
    return nothing
end

# Initial interface values for the fixed point: the bulk land temperature and its
# saturation humidity, or the state of a prognostic interface.
@inline initial_interface_values(formulation, state, i, j, T₀, q₀) = (T₀, q₀)
@inline initial_interface_values(::CanopyInterface{<:Number}, state, i, j, T₀, q₀) =
    @inbounds (state.temperature[i, j, 1], state.specific_humidity[i, j, 1])
@inline initial_interface_values(::EnergyBalanceTemperature{<:Number}, state, i, j, T₀, q₀) =
    @inbounds (state.temperature[i, j, 1], q₀)

# Store the diagnostics of the converged boundary solve.
@inline function store_interface_diagnostics!(interface_state, i, j, formulation, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ)
    @inbounds begin
        interface_state.temperature[i, j, 1]       = Ψⁱⁿ.temperature
        interface_state.specific_humidity[i, j, 1] = Ψⁱⁿ.specific_humidity
    end
    return Ψⁱⁿ
end

@inline function store_interface_diagnostics!(interface_state, i, j, c::CanopyInterface{Nothing}, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ)
    solution = canopy_air_space_solve(c, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ)
    @inbounds begin
        interface_state.temperature[i, j, 1]       = solution.Tᵃᶜᵃⁿ
        interface_state.specific_humidity[i, j, 1] = solution.qᵃᶜᵃⁿ
    end
    return store_canopy_solution!(interface_state, i, j, solution, Ψⁱⁿ, Ψₐ, ℙₐ)
end

# A prognostic node is held fixed.
@inline function store_interface_diagnostics!(interface_state, i, j, c::CanopyInterface, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ)
    solution = canopy_air_space_solve(c, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ)
    return store_canopy_solution!(interface_state, i, j, solution, Ψⁱⁿ, Ψₐ, ℙₐ)
end

@inline function store_canopy_solution!(interface_state, i, j, solution, Ψⁱⁿ, Ψₐ, ℙₐ)
    @inbounds begin
        interface_state.throughfall[i, j, 1]            = solution.Pᵗʰʳᵘ
        interface_state.canopy[i, j, 1]                 = solution.Tˡᵉᵃᶠ
        interface_state.ground[i, j, 1]                 = solution.Tᵍʳⁿᵈ
        interface_state.effective[i, j, 1]              = solution.effective_temperature
        interface_state.effective_albedo[i, j, 1]       = solution.effective_albedo
        interface_state.ground_heat_flux[i, j, 1]       = solution.𝒬ᵍʳⁿᵈ
        interface_state.canopy_latent_heat[i, j, 1]     = solution.𝒬ᵛˡᵉᵃᶠ
        interface_state.ground_latent_heat[i, j, 1]     = solution.𝒬ᵛᵍʳⁿᵈ
        interface_state.canopy_sensible_heat[i, j, 1]   = solution.𝒬ᵀˡᵉᵃᶠ
        interface_state.ground_sensible_heat[i, j, 1]   = solution.𝒬ᵀᵍʳⁿᵈ
        interface_state.canopy_evaporation[i, j, 1]     = solution.Jʷᵉᵗ
        interface_state.wet_canopy_latent_heat[i, j, 1] = solution.ℒ * solution.Jʷᵉᵗ
        interface_state.land_vapor_flux[i, j, 1]        = (solution.𝒬ᵛˡᵉᵃᶠ + solution.𝒬ᵛᵍʳⁿᵈ) / solution.ℒ - solution.Jʷᵉᵗ
        interface_state.transpiration[i, j, 1]          = solution.𝒬ᵛˡᵉᵃᶠ / solution.ℒ - solution.Jʷᵉᵗ
    end

    # The exported scales are evaluated at the node the fluxes above were partitioned at.
    return rebuild_interface_state(Ψⁱⁿ, Ψₐ, ℙₐ, solution.Tᵃᶜᵃⁿ, solution.qᵃᶜᵃⁿ)
end

# The node advances by its exact relaxation toward the equilibrium the skins were solved against.
# The returned state carries the step-mean node of the fluxes.
@inline function step_interface_state!(interface_state, i, j, c::CanopyInterface, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ, Δt)
    solution = canopy_air_space_solve(c, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ, Δt)
    @inbounds begin
        interface_state.temperature[i, j, 1]          = advance_canopy_air(Ψⁱⁿ.temperature, solution.equilibrium_temperature, solution.Σgᵀ, solution.Cᵀ, Δt)
        interface_state.specific_humidity[i, j, 1]    = advance_canopy_air(Ψⁱⁿ.specific_humidity, solution.equilibrium_humidity, solution.Σgᵛ, solution.Cᵛ, Δt)
        interface_state.canopy_water_storage[i, j, 1] = solution.Mᶜⁿᵖʸⁿ⁺¹
    end
    return store_canopy_solution!(interface_state, i, j, solution, Ψⁱⁿ, Ψₐ, ℙₐ)
end

# Backward Euler for skin heat capacity, with Newton refinement of radiation and vapor fluxes.
@inline function step_interface_state!(interface_state, i, j, t::EnergyBalanceTemperature{<:Number}, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ, Δt)
    FT = eltype(Ψⁱⁿ)
    Tⁱⁿ = Ψⁱⁿ.temperature
    C  = convert(FT, t.heat_capacity)

    Tⁿ⁺¹ = Tⁱⁿ
    for _ in 1:3
        F, Σg = skin_energy_imbalance(Tⁿ⁺¹, t, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ)
        R    = C * (Tⁿ⁺¹ - Tⁱⁿ) / Δt - F
        dR   = C / Δt + Σg
        Tⁿ⁺¹ = ifelse(dR > 0, Tⁿ⁺¹ - R / dR, Tⁿ⁺¹)
    end

    qⁿ⁺¹ = compute_interface_humidity(specific_humidity_formulation(ℙⁱⁿ.state), Tⁿ⁺¹, Ψⁱⁿ, Ψₐ, Ψˡᵃ, Ψᵣ, ℙₐ)
    Ψⁿ⁺¹ = rebuild_interface_state(Ψⁱⁿ, Ψₐ, ℙₐ, Tⁿ⁺¹, qⁿ⁺¹)
    return store_interface_diagnostics!(interface_state, i, j, t, Ψⁿ⁺¹, Ψₐ, Ψˡᵃ, Ψᵣ, ℙⁱⁿ, ℙₐ)
end

#####
##### Flux compute driver
#####

"""
$(TYPEDSIGNATURES)

Diagnose atmosphere–land fluxes from the current land and interface state.
Prognostic interface state is held fixed.
"""
compute_atmosphere_land_fluxes!(coupled_model) =
    compute_atmosphere_land_fluxes!(coupled_model, coupled_model.interfaces.atmosphere_land_interface)

compute_atmosphere_land_fluxes!(coupled_model, ::Nothing) = nothing

function compute_atmosphere_land_fluxes!(coupled_model, interface, formulation = interface.formulation)
    grid = coupled_model.interfaces.exchanger.grid
    solve_inputs = atmosphere_land_solve_inputs(coupled_model, formulation)

    launch!(architecture(grid), grid, interface_kernel_parameters(grid), _compute_atmosphere_land_interface_state!,
            interface.fluxes, interface.state, solve_inputs)

    return nothing
end

"""
$(TYPEDSIGNATURES)

Advance prognostic interface state over `Δt`, and store the step-mean atmosphere–land fluxes.
The step starts from the similarity scales and transfer coefficients that
`compute_atmosphere_land_fluxes!` diagnosed for the current state, rather than solving for them again.
"""
function step_atmosphere_land_interface!(coupled_model, interface, Δt)
    grid = coupled_model.interfaces.exchanger.grid
    solve_inputs = atmosphere_land_solve_inputs(coupled_model, interface.formulation)
    launch!(architecture(grid), grid, interface_kernel_parameters(grid), _step_atmosphere_land_interface!,
            interface.fluxes, interface.state, solve_inputs, Δt)
    return nothing
end

"""
$(TYPEDSIGNATURES)

Set prognostic interface state to the solution of a massless interface from the bulk land state.
"""
initialize_atmosphere_land_state!(coupled_model, interface) =
    compute_atmosphere_land_fluxes!(coupled_model, interface, massless(interface.formulation))

# A stepped interface keeps its state.
function initialize_atmosphere_land_state!(clock, coupled_model, interface)
    clock.iteration == 0 && initialize_atmosphere_land_state!(coupled_model, interface)
    return nothing
end

function atmosphere_land_solve_inputs(coupled_model, formulation)
    exchanger = coupled_model.interfaces.exchanger
    grid = exchanger.grid
    arch = architecture(grid)
    clock = coupled_model.clock

    atmosphere_state = merge(exchanger.atmosphere.state,
                             (; h_bℓ = boundary_layer_height(coupled_model.atmosphere)))

    atmosphere_properties = (thermodynamics_parameters = thermodynamics_parameters(coupled_model.atmosphere),
                             surface_layer_height = coupled_model.interfaces.properties.surface_layer_height,
                             gravitational_acceleration = coupled_model.interfaces.properties.gravitational_acceleration,
                             stefan_boltzmann_constant = coupled_model.interfaces.properties.stefan_boltzmann_constant)

    # The land's temperature and saturation are the solve's `T` and `𝒮`
    land       = exchanger.land.state
    land_state = merge(Base.structdiff(land, NamedTuple{(:temperature, :saturation)}),
                       (; T  = land.temperature,
                          𝒮  = land.saturation,
                          Pˡ = liquid_precipitation(exchanger.atmosphere.state),
                          thermal_exchange_depth = thermal_exchange_depth(temperature_formulation(formulation.state))))

    # Prescribed leaf area index off the canopy formulation (or `nothing`),
    # reduced to a kernel-friendly value plus its host-side time interpolator.
    leaf_area_index = canopy_leaf_area_index(specific_humidity_formulation(formulation.state))
    vegetation, time_interpolator = kernel_surface_field(leaf_area_index, arch, clock.time)

    return (; grid, clock, formulation, land_state, vegetation, time_interpolator, atmosphere_state, atmosphere_properties)
end

# The rain `Jʳⁿ` of the atmosphere, or none for an atmosphere without precipitation.
liquid_precipitation(atmosphere_state) = hasproperty(atmosphere_state, :Jʳⁿ) ? atmosphere_state.Jʳⁿ : ZeroField()

# The canopy water store, read in place.
@inline canopy_water_store(interface_state, i, j) = (;)
@inline canopy_water_store(state::CanopyState, i, j) = @inbounds (; Mᶜⁿᵖʸ = state.canopy_water_storage[i, j, 1])

#####
##### Prescribed, possibly time-varying surface inputs (λˡᵉᵃᶠ, vegetation fraction, …): a
##### `Number`, a static `Field`, or a `FieldTimeSeries`.
#####

# A `FieldTimeSeries` is brought into memory at `time` and paired with the time interpolator
# it is read at; anything else passes through with none.
@inline kernel_surface_field(surface_field, arch, time) = (surface_field, nothing)
@inline function kernel_surface_field(surface_field::FieldTimeSeries, arch, time)
    update_field_time_series!(surface_field, Time(time))
    time_interpolator = cpu_interpolating_time_indices(arch, surface_field.times, surface_field.time_indexing, time)
    return surface_field, time_interpolator
end

# The λˡᵉᵃᶠ spec lives on the canopy humidity formulation; other formulations carry
# none. The canopy / composite methods are defined alongside those formulations.
@inline canopy_leaf_area_index(q_formulation) = nothing

#####
##### Land state read by the interface solver
#####

"""
$(TYPEDSIGNATURES)

The land state, beyond the temperature and saturation the land presents, that the atmosphere--land interface
described by `formulation` reads at each cell, as a `NamedTuple` of accessor functions such as
`(; effective_vapor_diffusivity = SoilVaporDiffusivity(vapor_exchange))`. The land component publishes
`accessor(land)` for each entry, on the exchange grid, through its `ComponentExchanger`; the flux kernel reads them
pointwise as the land state `Ψˡᵃ`, under the same names.
"""
land_state_accessors(formulation::InterfaceFormulation) = land_state_accessors(specific_humidity_formulation(formulation.state))

land_state_accessors(specific_humidity_formulation) = NamedTuple()
land_state_accessors(q::FractionalHumidity) = land_state_accessors(q.efficiency)

# Vegetation state, per humidity formulation. Only the canopy formulations
# (defined in their own files) pull a leaf area index; everything else is empty.
@inline interface_vegetation_state(i, j, grid, interface_model, vegetation, time_interpolator) = (;)

@kernel function _compute_atmosphere_land_interface_state!(interface_fluxes, interface_state, solve_inputs)
    i, j = @index(Global, NTuple)
    Ψⁱⁿ, Ψᵃᵗ, Ψˡᵃ, Ψᵣ, formulation = solve_atmosphere_land_interface(i, j, solve_inputs, interface_state)
    ℙₐ = solve_inputs.atmosphere_properties
    Ψⁱⁿ = store_interface_diagnostics!(interface_state, i, j, temperature_formulation(formulation.state),
                                       Ψⁱⁿ, Ψᵃᵗ, Ψˡᵃ, Ψᵣ, formulation, ℙₐ)
    store_interface_fluxes!(interface_fluxes, i, j, Ψⁱⁿ, Ψᵃᵗ, ℙₐ, formulation)
end

@kernel function _step_atmosphere_land_interface!(interface_fluxes, interface_state, solve_inputs, Δt)
    i, j = @index(Global, NTuple)
    Ψᵃᵗ, Ψˡᵃ, Ψᵣ, formulation = local_atmosphere_land_state(i, j, solve_inputs, interface_state)
    Ψⁱⁿ = diagnosed_interface_state(i, j, interface_fluxes, interface_state, typeof(Ψˡᵃ.T))
    ℙₐ = solve_inputs.atmosphere_properties
    Ψⁱⁿ = step_interface_state!(interface_state, i, j, temperature_formulation(formulation.state),
                                Ψⁱⁿ, Ψᵃᵗ, Ψˡᵃ, Ψᵣ, formulation, ℙₐ, convert(typeof(Ψˡᵃ.T), Δt))
    store_interface_fluxes!(interface_fluxes, i, j, Ψⁱⁿ, Ψᵃᵗ, ℙₐ, formulation)
end

# The atmosphere, land and radiation states and the interface formulation at one cell.
@inline function local_atmosphere_land_state(i, j, inputs, interface_state)
    grid = inputs.grid
    time = Time(inputs.clock.time)
    interface_formulation = inputs.formulation
    ℙₐ = inputs.atmosphere_properties

    Ψᵃᵗ = local_atmosphere_state(i, j, inputs.atmosphere_state, ℙₐ)

    # The land state at this cell, with the canopy's prescribed vegetation (leaf area index) and water store.
    vegetation_state = interface_vegetation_state(i, j, grid, specific_humidity_formulation(interface_formulation.state),
                                                  inputs.vegetation, inputs.time_interpolator)
    Ψˡᵃ = merge(state2dindex(inputs.land_state, i, j, grid, time), vegetation_state, canopy_water_store(interface_state, i, j))

    formulation = local_interface_formulation(interface_formulation, i, j)

    point = (λ = ξnode(i, j, 1, grid, Center(), Center(), Center()),
             φ = ηnode(i, j, 1, grid, Center(), Center(), Center()),
             t = inputs.clock.time)

    @inbounds radiation = (σ    = ℙₐ.stefan_boltzmann_constant,
                           ℐꜜˢʷ = inputs.atmosphere_state.ℐꜜˢʷ[i, j, 1],
                           ℐꜜˡʷ = inputs.atmosphere_state.ℐꜜˡʷ[i, j, 1])

    properties = stateindex(interface_formulation.radiative_properties, i, j, 1, grid, time, (Center, Center, Center))
    Ψᵣ = AirLandRadiationState(eltype(grid), radiation_state(properties, Ψˡᵃ.T, point, (; radiation)))

    return Ψᵃᵗ, Ψˡᵃ, Ψᵣ, formulation
end

# The interface state at one cell. Prognostic interface state is held fixed.
@inline function solve_atmosphere_land_interface(i, j, inputs, interface_state)
    ℙₐ = inputs.atmosphere_properties
    ℂᵃᵗ = ℙₐ.thermodynamics_parameters
    Ψᵃᵗ, Ψˡᵃ, Ψᵣ, formulation = local_atmosphere_land_state(i, j, inputs, interface_state)
    # `typeof(Ψˡᵃ.T)`, not `eltype(grid)`, which is a traced type inside a Reactant kernel.
    FT  = typeof(Ψˡᵃ.T)

    u★  = convert(FT, 1e-4)
    qⁱⁿ = convert(FT, saturation_specific_humidity(ℂᵃᵗ, Ψˡᵃ.T, Ψᵃᵗ.p, interface_phase(specific_humidity_formulation(formulation.state))))
    Tⁱⁿ, qⁱⁿ = initial_interface_values(temperature_formulation(formulation.state), interface_state, i, j, Ψˡᵃ.T, qⁱⁿ)
    Ψⁱⁿ⁰ = AirLandInterfaceState(u★, u★, u★, zero(FT), zero(FT), convert(FT, Tⁱⁿ), convert(FT, qⁱⁿ))

    Ψⁱⁿ = compute_interface_state(formulation, Ψⁱⁿ⁰, Ψᵃᵗ, Ψˡᵃ, Ψᵣ, ℙₐ, (;))

    return Ψⁱⁿ, Ψᵃᵗ, Ψˡᵃ, Ψᵣ, formulation
end

# The converged interface state at one cell, as `compute_atmosphere_land_fluxes!` stored it: the
# similarity fixed point holds prognostic interface state fixed, so it does not depend on the step.
@inline function diagnosed_interface_state(i, j, interface_fluxes, interface_state, FT)
    scales = @inbounds InterfaceFluxScales(convert(FT, interface_fluxes.friction_velocity[i, j, 1]),
                                           convert(FT, interface_fluxes.temperature_scale[i, j, 1]),
                                           convert(FT, interface_fluxes.water_vapor_scale[i, j, 1]),
                                           convert(FT, interface_fluxes.temperature_transfer_coefficient[i, j, 1]),
                                           convert(FT, interface_fluxes.water_vapor_transfer_coefficient[i, j, 1]))

    return @inbounds AirLandInterfaceState(scales, InterfaceVelocities(zero(FT), zero(FT)),
                                           convert(FT, interface_state.temperature[i, j, 1]),
                                           convert(FT, interface_state.specific_humidity[i, j, 1]))
end

"""
$(TYPEDSIGNATURES)

Surface energy loss and water fluxes consumed by land, positive upward (W m⁻² and kg m⁻² s⁻¹),
and under a canopy the throughfall, positive downward (kg m⁻² s⁻¹). The energy loss of an interface without ground
conductance includes the radiation its surface absorbs and emits; a skin that closes its own energy balance absorbs
the radiation itself and passes on its conduction to the land.
"""
land_surface_fluxes(interface::AtmosphereInterface, Tˡᵃ) = land_surface_fluxes(interface.state, interface, Tˡᵃ)

# TODO: Use KernelFunctionOperation after Oceananigans reconciles its Reactant traced
# scalar type with the unwrapped element type produced by GPU adaptation.
struct LandSurfaceEnergyFlux{G, T, F, L, C}
    grid :: G
    interface_temperature :: T
    fluxes :: F
    land_temperature :: L
    ground_conductance :: C
end

Adapt.@adapt_structure LandSurfaceEnergyFlux

@inline Base.getindex(𝒬::LandSurfaceEnergyFlux, i, j, k) =
    surface_energy_loss(i, j, 𝒬.grid, 𝒬.interface_temperature, 𝒬.fluxes, 𝒬.land_temperature, 𝒬.ground_conductance)

function land_surface_fluxes(state, interface, Tˡᵃ)
    Tⁱⁿ = state.temperature
    fluxes = interface.fluxes
    Λᵍʳⁿᵈ = ground_conductance(interface)
    energy = LandSurfaceEnergyFlux(Tⁱⁿ.grid, Tⁱⁿ, fluxes, Tˡᵃ, Λᵍʳⁿᵈ)
    return (; energy, vapor=fluxes.water_vapor)
end

land_surface_fluxes(canopy::CanopyState, interface, Tˡᵃ) =
    (; energy=-canopy.ground_heat_flux, vapor=canopy.land_vapor_flux, throughfall=canopy.throughfall)

@inline function surface_energy_loss(i, j, grid, Tⁱⁿ, fluxes, Tˡᵃ, ::Nothing)
    inactive = inactive_node(i, j, 1, grid, Center(), Center(), Center())
    @inbounds begin
        ΣQ = fluxes.upwelling_longwave[i, j, 1] + fluxes.absorbed_longwave[i, j, 1] + fluxes.transmitted_shortwave[i, j, 1]
        return fluxes.sensible_heat[i, j, 1] + fluxes.latent_heat[i, j, 1] + ifelse(inactive, zero(grid), ΣQ)
    end
end

@inline surface_energy_loss(i, j, grid, Tⁱⁿ, fluxes, Tˡᵃ, Λᵍʳⁿᵈ) =
    @inbounds -Λᵍʳⁿᵈ * (Tⁱⁿ[i, j, 1] - Tˡᵃ[i, j, 1])

"""
$(TYPEDSIGNATURES)

Surface temperature, direct and diffuse albedos, and emissivity for outgoing radiation.
"""
radiative_surface(interface::AtmosphereInterface, direct_albedo, diffuse_albedo, emissivity) =
    radiative_surface(interface.state, direct_albedo, diffuse_albedo, emissivity)
radiative_surface(state, direct_albedo, diffuse_albedo, emissivity) =
    (; state.temperature, direct_albedo, diffuse_albedo, emissivity)
radiative_surface(canopy::CanopyState, direct_albedo, diffuse_albedo, emissivity) =
    (; temperature=canopy.effective, direct_albedo=canopy.effective_albedo,
       diffuse_albedo=canopy.effective_albedo, emissivity=1)

#####
##### The radiation of the land
#####

radiative_properties(interface::AtmosphereInterface) = interface.formulation.radiative_properties

"""
$(TYPEDSIGNATURES)

Store the longwave the land emits and absorbs and the shortwave it transmits and reflects (positive upward) in the
fluxes of the atmosphere–land `interface`, at the temperature, albedo and emissivity the land radiates with: a
canopy's effective ones, the interface's otherwise.
"""
compute_atmosphere_land_radiative_fluxes!(coupled_model, ::Nothing) = nothing

function compute_atmosphere_land_radiative_fluxes!(coupled_model, interface)
    exchanger = coupled_model.interfaces.exchanger
    grid = exchanger.grid
    atmosphere_state = exchanger.atmosphere.state

    launch!(architecture(grid), grid, :xy,
            _compute_atmosphere_land_radiative_fluxes!,
            computed_fluxes(interface),
            grid,
            coupled_model.clock,
            radiative_properties(interface),
            coupled_model.interfaces.properties.stefan_boltzmann_constant,
            atmosphere_state.ℐꜜˢʷ,
            atmosphere_state.ℐꜜˡʷ,
            radiative_surface(interface, nothing, nothing, nothing))

    return nothing
end

@inline radiating_surface(surface, i, j, Ψᵣ) =
    (stateindex(surface.temperature, i, j, 1), radiative_surface_value(surface.direct_albedo, Ψᵣ.α, i, j),
     radiative_surface_value(surface.emissivity, Ψᵣ.ϵ, i, j))

@inline radiative_surface_value(::Nothing, value, i, j) = value
@inline radiative_surface_value(field, value, i, j) = stateindex(field, i, j, 1)

@kernel function _compute_atmosphere_land_radiative_fluxes!(fluxes, grid, clock, radiative_properties, σ, ℐꜜˢʷ, ℐꜜˡʷ, surface)
    i, j = @index(Global, NTuple)
    kᴺ = size(grid, 3)
    time = Time(clock.time)

    point = (λ = ξnode(i, j, 1, grid, Center(), Center(), Center()),
             φ = ηnode(i, j, 1, grid, Center(), Center(), Center()),
             t = clock.time)

    @inbounds radiation = (σ = σ, ℐꜜˢʷ = ℐꜜˢʷ[i, j, 1], ℐꜜˡʷ = ℐꜜˡʷ[i, j, 1])

    properties = stateindex(radiative_properties, i, j, kᴺ, grid, time, (Center, Center, Center))
    T  = stateindex(surface.temperature, i, j, 1)
    Ψᵣ = AirLandRadiationState(eltype(grid), radiation_state(properties, T, point, (; radiation)))

    Tʳ, αʳ, ϵʳ = radiating_surface(surface, i, j, Ψᵣ)
    outputs = radiative_outputs(Ψᵣ, Tʳ, αʳ, ϵʳ)

    @inbounds begin
        fluxes.upwelling_longwave[i, j, 1]    = outputs.upwelling_longwave
        fluxes.absorbed_longwave[i, j, 1]     = outputs.absorbed_longwave
        fluxes.transmitted_shortwave[i, j, 1] = outputs.transmitted_shortwave
        fluxes.reflected_shortwave[i, j, 1]   = outputs.reflected_shortwave
    end
end

#####
##### Which interfaces are prognostic
#####

# The fields of the interface state that are stepped rather than diagnosed: these are set and checkpointed.
prognostic_fields(formulation, state) = (;)
prognostic_fields(c::CanopyInterface, state) =
    merge(isnothing(c.canopy_air_depth) ? (;) : (; T = state.temperature, q = state.specific_humidity),
          isnothing(c.capacity_per_leaf_area) ? (;) : (; Mᶜⁿᵖʸ = state.canopy_water_storage))
prognostic_fields(t::EnergyBalanceTemperature, state) = isnothing(t.heat_capacity) ? (;) : (; T = state.temperature)
prognostic_fields(interface::AtmosphereInterface) =
    prognostic_fields(temperature_formulation(interface.formulation.state), interface.state)

has_prognostic_state(interface) = false
has_prognostic_state(interface::AtmosphereInterface) = !isempty(prognostic_fields(interface))

#####
##### Setting prognostic interface state
#####

function set_interface_state!(interface::AtmosphereInterface; values...)
    fields = prognostic_fields(interface)
    issetequal(keys(values), keys(fields)) ||
        throw(ArgumentError("the interface's prognostic state is $(keys(fields)); got $(Tuple(keys(values)))"))
    for name in keys(fields)
        Oceananigans.set!(fields[name], values[name])
        fill_halo_regions!(fields[name]) # the interface kernels run over the halo columns too
    end
    return nothing
end
