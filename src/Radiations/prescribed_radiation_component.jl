#####
##### A prescribed radiation as a component: its downwelling radiation read lazily at its clock's time
#####

present(fts, radiation) = TimeSeriesInterpolation(fts, radiation.grid; radiation.clock)

# Downwelling radiation is presented positive downward.
EarthSystemModels.surface_state(radiation::PrescribedRadiation) =
    (downwelling_shortwave     = present(radiation.downwelling_shortwave, radiation),
     downwelling_longwave      = present(radiation.downwelling_longwave,  radiation),
     stefan_boltzmann_constant = radiation.stefan_boltzmann_constant)

EarthSystemModels.surface_radiative_properties(radiation::PrescribedRadiation, ::WaterSurface) = radiation.surface_properties.ocean
EarthSystemModels.surface_radiative_properties(radiation::PrescribedRadiation, ::IceSurface)   = radiation.surface_properties.sea_ice
EarthSystemModels.surface_radiative_properties(radiation::PrescribedRadiation, ::LandSurface)  = radiation.surface_properties.land
