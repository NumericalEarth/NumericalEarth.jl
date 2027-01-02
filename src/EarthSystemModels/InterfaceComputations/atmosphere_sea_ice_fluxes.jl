using Oceananigans.Fields: ZeroField
using Oceananigans.Grids: inactive_node

atmosphere_sea_ice_fields(coupled_model) = coupled_model.interfaces.exchanger.atmosphere.state

atmosphere_sea_ice_data(coupled_model) = merge(atmosphere_sea_ice_fields(coupled_model),
                                               (; h_bℓ = boundary_layer_height(coupled_model.atmosphere)))

atmosphere_sea_ice_properties(coupled_model) = (; thermodynamics_parameters = thermodynamics_parameters(coupled_model.atmosphere),
                                                  surface_layer_height = coupled_model.interfaces.properties.surface_layer_height,
                                                  gravitational_acceleration = coupled_model.interfaces.properties.gravitational_acceleration)

atmosphere_sea_ice_radiation_state(coupled_model) = begin
    radiation_exchanger = coupled_model.interfaces.exchanger.radiation
    return isnothing(radiation_exchanger) ? nothing : radiation_exchanger.state
end

function compute_atmosphere_sea_ice_fluxes!(coupled_model)
    exchanger = coupled_model.interfaces.exchanger
    grid = exchanger.grid
    arch = architecture(grid)
    clock = coupled_model.clock

    interior_state = merge(exchanger.sea_ice.state,
                           (; Tᵒᶜ = exchanger.ocean.state.T,
                              Sᵒᶜ = exchanger.ocean.state.S))

    atmosphere_data = atmosphere_sea_ice_data(coupled_model)

    interface_fluxes = coupled_model.interfaces.atmosphere_sea_ice_interface.fluxes
    interface_temperature = coupled_model.interfaces.atmosphere_sea_ice_interface.state.temperature
    interface_specific_humidity = coupled_model.interfaces.atmosphere_sea_ice_interface.state.specific_humidity
    interface_formulation = coupled_model.interfaces.atmosphere_sea_ice_interface.formulation
    sea_ice_properties = coupled_model.interfaces.sea_ice_properties
    ocean_properties = coupled_model.interfaces.ocean_properties

    atmosphere_properties = atmosphere_sea_ice_properties(coupled_model)

    radiation = coupled_model.radiation
    radiation_kernel_props = kernel_radiation_properties(radiation, exchanger.radiation)
    radiation_state = atmosphere_sea_ice_radiation_state(coupled_model)

    kernel_parameters = interface_kernel_parameters(grid)

    @apply_regionally launch!(arch, grid, kernel_parameters,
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
                              ocean_properties,
                              radiation_kernel_props,
                              radiation_state)

    fill_momentum_flux_halos!(grid, interface_fluxes)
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
                                                              ocean_properties,
                                                              radiation_kernel_props,
                                                              radiation_exchanger_state)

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
        ℵˢⁱ = ifelse(needs_to_converge & not_water, zero(FT), interior_state.ℵ[i, j, 1])

        ice = merge((temperature                 = interface_temperature[i, j, 1],
                     area_fraction               = ℵˢⁱ,
                     ice_thickness               = interior_state.hi[i, j, 1],
                     snow_thickness              = interior_state.hs[i, j, 1],
                     ice_consolidation_thickness = interior_state.hc[i, j, 1]),
                    sea_ice_properties)

        # Ocean properties below sea ice
        ocean = (temperature       = interior_state.Tᵒᶜ[i, j, kᴺ],
                 temperature_units = ocean_properties.temperature_units,
                 salinity          = interior_state.Sᵒᶜ[i, j, kᴺ])
    end

    radiation_state = air_sea_ice_interface_radiation_state(radiation_kernel_props,
                                                            radiation_exchanger_state,
                                                            i, j, kᴺ, grid, time)

    inputs = (upper     = atmosphere_properties,
              lower     = ice,
              base      = ocean,
              radiation = radiation_state)

    Ψⁱⁿ = interface_state(interface_formulation.surface, interface_formulation, Ψₐ, inputs)
    Tᵢ  = convert_from_kelvin(sea_ice_properties.temperature_units, Ψⁱⁿ.temperature)

    store_interface_fluxes!(interface_fluxes, interface_temperature, interface_specific_humidity, i, j,
                            Ψⁱⁿ, Ψₐ, atmosphere_properties, Tᵢ, interface_formulation)
end
