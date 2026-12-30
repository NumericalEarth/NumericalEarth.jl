using NumericalEarth.EarthSystemModels: sea_ice_concentration
using NumericalEarth.Oceans: apply_air_sea_biogeochemical_radiative_fluxes!

function OceanBioME.Light.PARFromShortwave(grid::AbstractGrid;
                                           photosynthetic_fraction_of_shortwave = 0.43)

    surface_PAR = Field{Center, Center, Nothing}(grid)

    return PARFromShortwave(surface_PAR; photosynthetic_fraction_of_shortwave)
end

NumericalEarth.Oceans.apply_air_sea_biogeochemical_radiative_fluxes!(coupled_model, biogeochemistry::DiscreteBiogeochemistry{<:NutrientsPlanktonDetritus}) =
    apply_air_sea_biogeochemical_radiative_fluxes!(coupled_model, biogeochemistry.light_attenuation)

function NumericalEarth.Oceans.apply_air_sea_biogeochemical_radiative_fluxes!(coupled_model, light::AbstractPhotosyntheticallyActiveRadiation{<:PARFromShortwave})
    ℐₜˢʷ = coupled_model.interfaces.atmosphere_ocean_interface.fluxes.transmitted_shortwave
    ℵˢⁱ  = sea_ice_concentration(coupled_model.sea_ice)
    PAR  = surface_PAR(light)
    # Interface fluxes are positive upward; PAR takes the downwelling magnitude over the open water.
    set!(PAR.surface_shortwave, - ℐₜˢʷ * (1 - ℵˢⁱ))
    return nothing
end
