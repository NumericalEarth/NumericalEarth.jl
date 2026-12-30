using Oceananigans.Grids: inactive_node

atmosphere_ocean_fields(coupled_model) = coupled_model.interfaces.exchanger.atmosphere.state

atmosphere_ocean_data(coupled_model) = merge(atmosphere_ocean_fields(coupled_model),
                                             (; h_bℓ = boundary_layer_height(coupled_model.atmosphere)))

atmosphere_ocean_properties(coupled_model) = (; thermodynamics_parameters = thermodynamics_parameters(coupled_model.atmosphere),
                                                surface_layer_height = coupled_model.interfaces.properties.surface_layer_height,
                                                gravitational_acceleration = coupled_model.interfaces.properties.gravitational_acceleration,
                                                stefan_boltzmann_constant = coupled_model.interfaces.properties.stefan_boltzmann_constant)

# Before the first flux solve, the interface radiates at the ocean's surface temperature.
function initialize_ocean_interface!(coupled_model)
    interface = coupled_model.interfaces.atmosphere_ocean_interface
    isnothing(interface) && return nothing
    exchanger = coupled_model.interfaces.exchanger
    grid = exchanger.grid
    EarthSystemModels.interpolate_state!(exchanger.ocean, grid, coupled_model.ocean, coupled_model)
    launch!(architecture(grid), grid, :xy, _initialize_ocean_interface!,
            interface.state.temperature, exchanger.ocean.state.temperature, grid)
    return nothing
end

@kernel function _initialize_ocean_interface!(Tⁱⁿ, T, grid)
    i, j = @index(Global, NTuple)
    kᴺ = size(grid, 3)
    @inbounds Tⁱⁿ[i, j, 1] = T[i, j, kᴺ]
end

function compute_atmosphere_ocean_fluxes!(coupled_model)
    exchanger = coupled_model.interfaces.exchanger
    grid = exchanger.grid
    arch = architecture(grid)
    clock = coupled_model.clock
    # Simplify NamedTuple to reduce parameter space consumption.
    # See https://github.com/CliMA/ClimaOcean.jl/issues/116.
    atmosphere_data = atmosphere_ocean_data(coupled_model)

    interface_fluxes = coupled_model.interfaces.atmosphere_ocean_interface.fluxes
    interface_temperature = coupled_model.interfaces.atmosphere_ocean_interface.state.temperature
    interface_specific_humidity = coupled_model.interfaces.atmosphere_ocean_interface.state.specific_humidity
    interface_formulation = coupled_model.interfaces.atmosphere_ocean_interface.formulation
    ocean_properties = coupled_model.interfaces.ocean_properties
    atmosphere_properties = atmosphere_ocean_properties(coupled_model)
    ocean_state = assemble_interior_fields(exchanger.ocean.state, temperature_formulation(interface_formulation.state))

    kernel_parameters = interface_kernel_parameters(grid)

    launch!(arch, grid, kernel_parameters,
            _compute_atmosphere_ocean_interface_state!,
            interface_fluxes,
            interface_temperature,
            interface_specific_humidity,
            grid,
            clock,
            interface_formulation,
            ocean_state,
            atmosphere_data,
            atmosphere_properties,
            ocean_properties)

    return nothing
end

@inline function assemble_interior_state(i, j, kᴺ, grid, interior_state, temperature_formulation)
    @inbounds begin
        x_velocity  = ℑxᶜᵃᵃ(i, j, kᴺ, grid, interior_state.x_velocity)
        y_velocity  = ℑyᵃᶜᵃ(i, j, kᴺ, grid, interior_state.y_velocity)
        temperature = interior_state.temperature[i, j, kᴺ]
        salinity    = interior_state.salinity[i, j, kᴺ]
    end
    return (; x_velocity, y_velocity, temperature, salinity)
end

@inline function assemble_interior_state(i, j, kᴺ, grid, interior_state, ::IDST)
    Ψᵢ = assemble_interior_state(i, j, kᴺ, grid, interior_state, nothing)
    vertical_diffusivity = @inbounds interior_state.vertical_diffusivity[i, j, 1]
    return merge(Ψᵢ, (; vertical_diffusivity))
end

""" Compute turbulent fluxes between an atmosphere and an interface state using similarity theory """
@kernel function _compute_atmosphere_ocean_interface_state!(interface_fluxes,
                                                            interface_temperature,
                                                            interface_specific_humidity,
                                                            grid,
                                                            clock,
                                                            interface_formulation,
                                                            interior_state,
                                                            atmosphere_state,
                                                            atmosphere_properties,
                                                            ocean_properties)

    i, j = @index(Global, NTuple)
    kᴺ   = size(grid, 3) # index of the top ocean cell
    time = Time(clock.time)

    Ψₐ = local_atmosphere_state(i, j, atmosphere_state, atmosphere_properties)

    ocean = merge(assemble_interior_state(i, j, kᴺ, grid, interior_state, temperature_formulation(interface_formulation.state)),
                  ocean_properties)

    properties = stateindex(interface_formulation.radiative_properties, i, j, kᴺ, grid, time, (Center, Center, Center))
    formulation = InterfaceFormulation(interface_formulation.surface,
                                       interface_formulation.turbulent_fluxes,
                                       interface_formulation.state,
                                       interface_formulation.velocity_difference,
                                       properties)

    point = (λ = ξnode(i, j, 1, grid, Center(), Center(), Center()),
             φ = ηnode(i, j, 1, grid, Center(), Center(), Center()),
             t = clock.time)

    @inbounds radiation = (σ    = atmosphere_properties.stefan_boltzmann_constant,
                           ℐꜜˢʷ = atmosphere_state.ℐꜜˢʷ[i, j, 1],
                           ℐꜜˡʷ = atmosphere_state.ℐꜜˡʷ[i, j, 1])

    inputs = (upper = atmosphere_properties, lower = ocean, radiation)

    FT = typeof(ocean.temperature)

    # Don't use convergence criteria in an inactive cell
    stop_criteria = solver_stop_criteria(interface_formulation.turbulent_fluxes)
    needs_to_converge = stop_criteria isa ConvergenceStopCriteria
    not_water = inactive_node(i, j, kᴺ, grid, Center(), Center(), Center())

    if needs_to_converge && not_water
        Ψⁱⁿ = zero_interface_state(FT)
    else
        Ψⁱⁿ = interface_state(formulation.surface, formulation, Ψₐ, inputs, point)
    end

    # In the case of FixedIterations, make sure interface state is zero'd
    Ψⁱⁿ = ifelse(not_water, zero_interface_state(FT), Ψⁱⁿ)
    Tⁱⁿ = convert_from_kelvin(ocean_properties.temperature_units, Ψⁱⁿ.temperature)
    Ψᵣ  = radiation_state(properties, Ψⁱⁿ.temperature, point, inputs)

    store_interface_fluxes!(interface_fluxes, interface_temperature, interface_specific_humidity, i, j,
                            Ψⁱⁿ, Ψₐ, atmosphere_properties, Tⁱⁿ, formulation,
                            radiative_outputs(Ψᵣ, Ψⁱⁿ.temperature, Ψᵣ.α, Ψᵣ.ϵ))
end
