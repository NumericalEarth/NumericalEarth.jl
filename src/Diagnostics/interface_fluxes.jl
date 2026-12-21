@inline flux_field(condition) = condition
@inline flux_field(bc::MultipleFluxes) = bc.flux_field
@inline flux_field(bc::DiscreteBoundaryFunction) = flux_field(bc.func)

# The outputs of the sea ice–ocean interface, per unit ocean area.
sea_ice_ocean_output(esm::EarthSystemModel, name) =
    haskey(esm.interfaces, :sea_ice_ocean) ? esm.interfaces.sea_ice_ocean.state[name] : ZeroField()

###########################
### Temperature fluxes
###########################

"""
    frazil_temperature_flux(esm::EarthSystemModel)

Return the two-dimensional frazil temperature flux (K m s⁻¹) in a coupled `esm`.
"""
function frazil_temperature_flux(esm::EarthSystemModel)
    ℙᵒᶜ = esm.exchanger.values.ocean
    return 1 / (ℙᵒᶜ.reference_density * ℙᵒᶜ.heat_capacity) * frazil_heat_flux(esm)
end

"""
    net_ocean_temperature_flux(esm::EarthSystemModel)

Return the net temperature flux (K m s⁻¹) at the ocean's surface in a coupled `esm`.
"""
function net_ocean_temperature_flux(esm::EarthSystemModel)
    Jᵀ = flux_field(esm.components.ocean.model.tracers.T.boundary_conditions.top.condition)
    return Jᵀ + frazil_temperature_flux(esm)
end

"""
    sea_ice_ocean_temperature_flux(esm::EarthSystemModel)

Return the sea ice-ocean temperature flux (K m s⁻¹) at the sea ice-ocean interface
in a coupled `esm`.
"""
function sea_ice_ocean_temperature_flux(esm::EarthSystemModel)
    ℙᵒᶜ = esm.exchanger.values.ocean
    return 1 / (ℙᵒᶜ.reference_density * ℙᵒᶜ.heat_capacity) * sea_ice_ocean_heat_flux(esm)
end

"""
    atmosphere_ocean_temperature_flux(esm::EarthSystemModel)

Return the atmosphere-ocean temperature flux (K m s⁻¹) at the atmosphere-ocean
interface in a coupled `esm`.
"""
atmosphere_ocean_temperature_flux(esm::EarthSystemModel) =
        net_ocean_temperature_flux(esm) - sea_ice_ocean_temperature_flux(esm)

###########################
### Heat fluxes
###########################

"""
    frazil_heat_flux(esm::EarthSystemModel)

Return the two-dimensional frazil heat flux (W m⁻²) in a coupled `esm`.
"""
frazil_heat_flux(esm::EarthSystemModel) = frazil_heat_flux(frazil(esm.components.ocean))
frazil_heat_flux(::Nothing)             = ZeroField()
frazil_heat_flux(frazil)                = frazil.heat

"""
    net_ocean_heat_flux(esm::EarthSystemModel)

Return the net heat flux (W m⁻²) at the ocean's surface in a coupled `esm`.
"""
function net_ocean_heat_flux(esm::EarthSystemModel)
    ℙᵒᶜ = esm.exchanger.values.ocean
    return ℙᵒᶜ.reference_density * ℙᵒᶜ.heat_capacity * net_ocean_temperature_flux(esm)
end

"""
    sea_ice_ocean_heat_flux(esm::EarthSystemModel)

Return the sea ice-ocean heat flux (W m⁻²) at the sea ice-ocean interface
in a coupled `esm`.
"""
sea_ice_ocean_heat_flux(esm::EarthSystemModel) = sea_ice_ocean_output(esm, :interface_heat) + frazil_heat_flux(esm)

"""
    atmosphere_ocean_heat_flux(esm::EarthSystemModel)

Return the atmosphere-ocean heat flux (W m⁻²) at the atmosphere-ocean
interface in a coupled `esm`.
"""
function atmosphere_ocean_heat_flux(esm::EarthSystemModel)
    ℙᵒᶜ = esm.exchanger.values.ocean
    return ℙᵒᶜ.reference_density * ℙᵒᶜ.heat_capacity * atmosphere_ocean_temperature_flux(esm)
end

###########################
### Salinity fluxes
###########################

"""
    net_ocean_salinity_flux(esm::EarthSystemModel)

Return the net salinity flux (g/kg m s⁻¹) at the ocean's surface in a coupled `esm`.
"""
net_ocean_salinity_flux(esm::EarthSystemModel) =
    flux_field(esm.components.ocean.model.tracers.S.boundary_conditions.top.condition)

"""
    sea_ice_ocean_salinity_flux(esm::EarthSystemModel)

Return the sea ice-ocean salinity flux (g/kg m s⁻¹) at the sea ice-ocean interface
in a coupled `esm`.
"""
sea_ice_ocean_salinity_flux(esm::EarthSystemModel) = sea_ice_ocean_output(esm, :salt)

"""
    atmosphere_ocean_salinity_flux(esm::EarthSystemModel)

Return the atmosphere-ocean salinity flux (g/kg m s⁻¹) at the atmosphere-ocean
interface in a coupled `esm`.
"""
atmosphere_ocean_salinity_flux(esm::EarthSystemModel) =
    net_ocean_salinity_flux(esm) - sea_ice_ocean_salinity_flux(esm)

###########################
### Freshwater mass fluxes
###########################

# A salinity flux J as the freshwater mass flux that dilutes the reference salinity by as much: −ρᵒᶜ J / Sᵒᶜ.
function freshwater_flux(esm, salinity_flux, reference_salinity)
    ρᵒᶜ = esm.exchanger.values.ocean.reference_density
    Sᵒᶜ = convert(typeof(ρᵒᶜ), reference_salinity)
    return - ρᵒᶜ / Sᵒᶜ * salinity_flux
end

"""
    net_ocean_freshwater_flux(esm::EarthSystemModel)

Return the net freshwater mass flux (kg m⁻² s⁻¹) at the ocean's surface in a coupled `esm`.
"""
net_ocean_freshwater_flux(esm::EarthSystemModel; reference_salinity = 35) =
    freshwater_flux(esm, net_ocean_salinity_flux(esm), reference_salinity)

"""
    sea_ice_ocean_freshwater_flux(esm::EarthSystemModel)

Return the sea ice-ocean freshwater mass flux (kg m⁻² s⁻¹) at the sea ice-ocean interface
in a coupled `esm`.
"""
sea_ice_ocean_freshwater_flux(esm::EarthSystemModel; reference_salinity = 35) =
    freshwater_flux(esm, sea_ice_ocean_salinity_flux(esm), reference_salinity)

"""
    atmosphere_ocean_freshwater_flux(esm::EarthSystemModel)

Return the atmosphere-ocean freshwater mass flux (kg m⁻² s⁻¹) at the atmosphere-ocean
interface in a coupled `esm`.
"""
atmosphere_ocean_freshwater_flux(esm::EarthSystemModel; reference_salinity = 35) =
    freshwater_flux(esm, atmosphere_ocean_salinity_flux(esm), reference_salinity)
