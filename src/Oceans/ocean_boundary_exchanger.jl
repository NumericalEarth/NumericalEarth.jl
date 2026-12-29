#####
##### OceanBoundaryExchanger: parent ocean → the boundary bands of a nested ocean
#####

using ..EarthSystemModels: BoundaryPrescribedComponent
using ..NestedModels: NestedModels, NestedModel, VectorComponent, roll_window!

parent_ocean_sources(ocean::PrescribedOcean) = (u = VectorComponent{:u}(ocean.velocities.u, ocean.velocities.v),
                                                v = VectorComponent{:v}(ocean.velocities.u, ocean.velocities.v),
                                                η = ocean.free_surface,
                                                T = ocean.temperature,
                                                S = ocean.salinity)

# A strip parent supplies each side from its own strip; any other parent supplies every side.
parent_ocean_sources(parent, sides) = NamedTuple{sides}(ntuple(Returns(parent_ocean_sources(parent)), length(sides)))

function parent_ocean_sources(parent::BoundaryPrescribedComponent, sides)
    for side in sides
        isnothing(getproperty(parent, side)) && throw(ArgumentError("the parent has no strip on the open $side side"))
    end
    return NamedTuple{sides}(map(side -> parent_ocean_sources(getproperty(parent, side)), sides))
end

# The parent's sources and bands on each open side, and its depth-mean normal velocity where its seafloor is known
struct OceanBoundaryExchanger{S, B, D, F}
    sources     :: S
    bands       :: B
    depth_means :: D
    floors      :: F
end

normal_velocity_name(side) = boundary_dimension(side) == 1 ? :u : :v

# The parent's seafloor at the `name` velocity points of `grid`
function boundary_floor(grid, name, parent_bottom_height)
    LX, LY, _ = typeof.(boundary_location(name))
    floor = Field{LX, LY, Nothing}(underlying_grid(grid))
    interpolate_bottom_height!(floor, parent_bottom_height, parent_bottom_height.grid)
    fill_halo_regions!(floor)
    return floor
end

# Every rank builds both floors, whatever its open sides, since the halo fill is collective.
boundary_floors(grid, sides, ::Nothing) = NamedTuple{sides}(map(Returns(nothing), sides))

function boundary_floors(grid, sides, parent_bottom_height)
    floors = (u = boundary_floor(grid, :u, parent_bottom_height),
              v = boundary_floor(grid, :v, parent_bottom_height))
    return NamedTuple{sides}(map(side -> floors[normal_velocity_name(side)], sides))
end

depth_mean_location(side) = (boundary_location(normal_velocity_name(side))[1:2]..., nothing)

depth_mean_band(grid, side, ::Nothing, time) = nothing
depth_mean_band(grid, side, floor, time) = boundary_band(grid, depth_mean_location(side), side, 1, time)

sample_depth_mean!(::Nothing, source, floor, side, time) = nothing
sample_depth_mean!(band, source, floor, side, time) =
    sample_parent_depth_mean!(band[2], depth_mean_location(side), source, floor, time)

# Sample the parent at `time` into the current level of every band
function sample_bands!(exchanger, time)
    for side in keys(exchanger.bands)
        sources = exchanger.sources[side]
        for (name, band) in pairs(exchanger.bands[side])
            sample_parent!(band[2], boundary_location(name), sources[name], time)
        end
        sample_depth_mean!(exchanger.depth_means[side], sources[normal_velocity_name(side)], exchanger.floors[side], side, time)
    end
    return nothing
end

# Every band, the depth means included
exchanger_bands(exchanger) = (Iterators.flatten(exchanger.bands)..., filter(!isnothing, Tuple(exchanger.depth_means))...)

function OceanBoundaryExchanger(parent, grid::AbstractGrid, sides::Tuple; width, time, parent_bottom_height = nothing)
    sources = parent_ocean_sources(parent, sides)

    function side_bands(side)
        names = keys(sources[side])
        band(name) = boundary_band(grid, boundary_location(name), side, name === :η ? 1 : width, time)
        return NamedTuple{names}(map(band, names))
    end

    bands = NamedTuple{sides}(map(side_bands, sides))
    floors = boundary_floors(grid, sides, parent_bottom_height)
    depth_means = NamedTuple{sides}(map(side -> depth_mean_band(grid, side, floors[side], time), sides))

    exchanger = OceanBoundaryExchanger(sources, bands, depth_means, floors)
    sample_bands!(exchanger, time)

    return exchanger
end

# Bring the bands to `time`; at a time they already hold, the prescribed parent is unchanged
function NestedModels.exchange_state!(exchanger::OceanBoundaryExchanger, time)
    bands = exchanger_bands(exchanger)
    time == last(first(bands).times) && return nothing
    foreach(band -> roll_window!(band, time), bands)
    sample_bands!(exchanger, time)
    return nothing
end
