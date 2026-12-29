#####
##### Definitions that belong in ClimaSeaIce
#####

using ClimaSeaIce: SeaIceModel
using ClimaSeaIce.SeaIceThermodynamics: ConductiveFlux, IceSnowConductiveFlux, LinearLiquidus
using Oceananigans.Grids: AbstractGrid
using Oceananigans.TimeSteppers: update_state!

# Upstream: `set!(model::SeaIceModel; …)` ends with `update_state!(model)`, as Oceananigans' `set!` of a model does, so
# that the halos and masked cells of what was set are valid before the first time step.
function Oceananigans.Fields.set!(model::SeaIceModel{<:AbstractGrid}; kwargs...)
    invoke(Oceananigans.Fields.set!, Tuple{SeaIceModel}, model; kwargs...)
    update_state!(model)
    return nothing
end

# Upstream: a liquidus and an internal heat flux are the same at every cell.
@inline Oceananigans.Utils.getvalue(liquidus::LinearLiquidus, i, j, k, grid, args...) = liquidus
@inline Oceananigans.Utils.getvalue(flux::Union{ConductiveFlux, IceSnowConductiveFlux}, i, j, k, grid, args...) = flux
