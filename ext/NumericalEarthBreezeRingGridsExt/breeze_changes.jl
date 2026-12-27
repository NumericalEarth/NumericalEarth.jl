#####
##### Definitions that belong in Breeze
#####

# The grid of Breeze's spectral dynamics: a column at each point of a SpeedyWeather ring grid
const ColumnGrid               = OrthogonalSphericalShellGrid{<:Any, Flat, Flat, Bounded}
const SpectralBreezeModel      = Breeze.AtmosphereModel{<:Any, <:Any, <:Any, <:Any, <:ColumnGrid}
const SpectralBreezeAtmosphere = Union{SpectralBreezeModel, Simulation{<:SpectralBreezeModel}}

# The ring grid of the columns of `grid`, on the architecture of `grid`: column `i` is ring point `i`
# TODO in Breeze: the column grid holds its ring grid, built here by `BreezeSpeedyWeatherExt`'s private constructor
function ring_grid(grid::ColumnGrid)
    columns = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    return columns.speedy_spectral_grid(architecture(grid), eltype(grid), grid.conformal_mapping, size(grid, 3)).grid
end
