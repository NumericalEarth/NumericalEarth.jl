"""
    SpeedyRadiation(atmosphere)

The radiation of a SpeedyWeather `atmosphere` (from `atmosphere_simulation(spectral_grid)`), as the radiation of an Earth
system model: Speedy's downwelling shortwave and longwave at the surface, and Speedy's albedos and emissivities for the
surfaces below. It steps nothing; the atmosphere steps Speedy. Requires SpeedyWeather.
"""
struct SpeedyRadiation{A}
    atmosphere :: A
end
