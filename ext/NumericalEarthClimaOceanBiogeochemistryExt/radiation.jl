using NumericalEarth.Radiations: apply_air_sea_biogeochemical_radiative_fluxes!

# The shortwave transmitted into the ocean is already scaled by the open-water fraction, and the interface fluxes
# are positive upward, whereas `incident_PAR` is the downwelling magnitude.
function NumericalEarth.Radiations.apply_air_sea_biogeochemical_radiative_fluxes!(coupled_model, biogeochemistry::CarbonAlkalinityNutrients)
    penetrating_shortwave = coupled_model.radiation.interface_fluxes.ocean.downwelling_shortwave
    PAR_fraction = biogeochemistry.PAR_fraction_of_incoming_solar_radiation
    set!(biogeochemistry.incident_PAR, -PAR_fraction * penetrating_shortwave)
    return nothing
end
