using Oceananigans.Fields: ZeroField
using Oceananigans.Grids: inactive_node

atmosphere_sea_ice_fields(coupled_model) = coupled_model.interfaces.exchanger.atmosphere.state

atmosphere_sea_ice_data(coupled_model) = merge(atmosphere_sea_ice_fields(coupled_model),
                                               (; h_bℓ = boundary_layer_height(coupled_model.atmosphere)))

atmosphere_sea_ice_properties(coupled_model) = (; thermodynamics_parameters = thermodynamics_parameters(coupled_model.atmosphere),
                                                  surface_layer_height = coupled_model.interfaces.properties.surface_layer_height,
                                                  gravitational_acceleration = coupled_model.interfaces.properties.gravitational_acceleration,
                                                  stefan_boltzmann_constant = coupled_model.interfaces.properties.stefan_boltzmann_constant)

function compute_atmosphere_sea_ice_fluxes!(coupled_model)
    exchanger = coupled_model.interfaces.exchanger
    grid = exchanger.grid
    arch = architecture(grid)
    clock = coupled_model.clock

    sea_ice_state  = exchanger.sea_ice.state
    interior_state = merge(sea_ice_state[(:temperature, :area_fraction, :ice_thickness, :snow_thickness, :ice_consolidation_thickness)],
                           (; Tᵒᶜ = exchanger.ocean.state.temperature,
                              Sᵒᶜ = exchanger.ocean.state.salinity))

    atmosphere_data = atmosphere_sea_ice_data(coupled_model)

    interface_fluxes = coupled_model.interfaces.atmosphere_sea_ice_interface.fluxes
    interface_temperature = coupled_model.interfaces.atmosphere_sea_ice_interface.state.temperature
    interface_specific_humidity = coupled_model.interfaces.atmosphere_sea_ice_interface.state.specific_humidity
    interface_formulation = coupled_model.interfaces.atmosphere_sea_ice_interface.formulation
    sea_ice_properties = coupled_model.interfaces.sea_ice_properties
    ocean_properties = coupled_model.interfaces.ocean_properties

    atmosphere_properties = atmosphere_sea_ice_properties(coupled_model)

    kernel_parameters = interface_kernel_parameters(grid)

    launch!(arch, grid, kernel_parameters,
            _compute_atmosphere_sea_ice_interface_state!,
            interface_fluxes,
            interface_temperature,
            interface_specific_humidity,
            grid,
            clock,
            interface_formulation,
            interior_state,
            atmosphere_data,
            atmosphere_properties,
            sea_ice_properties,
            ocean_properties)

    return nothing
end

""" Compute turbulent fluxes between an atmosphere and an interface state using similarity theory """
@kernel function _compute_atmosphere_sea_ice_interface_state!(interface_fluxes,
                                                              interface_temperature,
                                                              interface_specific_humidity,
                                                              grid,
                                                              clock,
                                                              interface_formulation,
                                                              interior_state,
                                                              atmosphere_state,
                                                              atmosphere_properties,
                                                              sea_ice_properties,
                                                              ocean_properties)

    i, j = @index(Global, NTuple)
    kᴺ   = size(grid, 3) # index of the top ocean cell
    FT   = eltype(grid)
    time = Time(clock.time)

    Ψₐ = local_atmosphere_state(i, j, atmosphere_state, atmosphere_properties)

    stop_criteria = solver_stop_criteria(interface_formulation.turbulent_fluxes)
    needs_to_converge = stop_criteria isa ConvergenceStopCriteria
    not_water = inactive_node(i, j, kᴺ, grid, Center(), Center(), Center())

    @inbounds begin
        # Where the solver must converge, a dry cell is ice free
        ℵˢⁱ = ifelse(needs_to_converge & not_water, zero(FT), interior_state.area_fraction[i, j, 1])

        ice = merge((temperature                 = interior_state.temperature[i, j, 1],
                     area_fraction               = ℵˢⁱ,
                     ice_thickness               = interior_state.ice_thickness[i, j, 1],
                     snow_thickness              = interior_state.snow_thickness[i, j, 1],
                     ice_consolidation_thickness = interior_state.ice_consolidation_thickness[i, j, 1]),
                    sea_ice_properties)

        # Ocean properties below sea ice
        ocean = (temperature       = interior_state.Tᵒᶜ[i, j, kᴺ],
                 temperature_units = ocean_properties.temperature_units,
                 salinity          = interior_state.Sᵒᶜ[i, j, kᴺ])
    end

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

    inputs = (upper = atmosphere_properties, lower = ice, base = ocean, radiation)

    Ψⁱⁿ = interface_state(formulation.surface, formulation, Ψₐ, inputs, point)
    Tᵢ  = convert_from_kelvin(sea_ice_properties.temperature_units, Ψⁱⁿ.temperature)
    Ψᵣ  = radiation_state(properties, Ψⁱⁿ.temperature, point, inputs)

    store_interface_fluxes!(interface_fluxes, interface_temperature, interface_specific_humidity, i, j,
                            Ψⁱⁿ, Ψₐ, atmosphere_properties, Tᵢ, formulation,
                            radiative_outputs(Ψᵣ, Ψⁱⁿ.temperature, Ψᵣ.α, Ψᵣ.ϵ))
end
