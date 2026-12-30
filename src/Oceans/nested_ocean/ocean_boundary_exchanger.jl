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
parent_ocean_sources(parent, side) = parent_ocean_sources(parent)

function parent_ocean_sources(parent::BoundaryPrescribedComponent, side)
    side_parent = getproperty(parent, side)
    isnothing(side_parent) && throw(ArgumentError("the parent has no strip on the open $side side"))
    return parent_ocean_sources(side_parent)
end

# The parent's sources and bands on each open side, and its depth-mean normal velocity where its seafloor is known
struct OceanBoundaryExchanger{S, B, D, H}
    sources        :: S
    bands          :: B
    depth_means    :: D
    bottom_heights :: H
end

normal_velocity_name(side) = boundary_dimension(side) == 1 ? :u : :v
depth_mean_location(side) = (boundary_locations[normal_velocity_name(side)][1:2]..., nothing)

# The parent's seafloor at the points `loc` of `grid`
function interpolated_bottom_height(grid, loc, parent_bottom_height)
    LX, LY, _ = typeof.(loc)
    bottom_height = Field{LX, LY, Nothing}(underlying_grid(grid))
    interpolate_bottom_height!(bottom_height, parent_bottom_height, parent_bottom_height.grid)
    fill_halo_regions!(bottom_height)
    return bottom_height
end

function OceanBoundaryExchanger(parent, grid, sides; width, time, parent_bottom_height)
    # Built on every rank, whatever its open sides, since the halo fill is collective
    bottom_heights = isnothing(parent_bottom_height) ? nothing :
                     (u = interpolated_bottom_height(grid, boundary_locations.u, parent_bottom_height),
                      v = interpolated_bottom_height(grid, boundary_locations.v, parent_bottom_height))

    sources     = ()
    bands       = ()
    depth_means = ()

    for side in sides
        side_bands = (u = boundary_band(grid, boundary_locations.u, side, width, time),
                      v = boundary_band(grid, boundary_locations.v, side, width, time),
                      η = boundary_band(grid, boundary_locations.η, side, 1, time),
                      T = boundary_band(grid, boundary_locations.T, side, width, time),
                      S = boundary_band(grid, boundary_locations.S, side, width, time))

        depth_mean = isnothing(bottom_heights) ? nothing : boundary_band(grid, depth_mean_location(side), side, 1, time)

        sources     = (sources..., parent_ocean_sources(parent, side))
        bands       = (bands..., side_bands)
        depth_means = (depth_means..., depth_mean)
    end

    exchanger = OceanBoundaryExchanger(NamedTuple{sides}(sources), NamedTuple{sides}(bands), NamedTuple{sides}(depth_means),
                                       bottom_heights)
    NestedModels.exchange_state!(exchanger, time)

    return exchanger
end

# Bring every band to `time` and sample the parent at `time` into its current level
function NestedModels.exchange_state!(exchanger::OceanBoundaryExchanger, time)
    for side in keys(exchanger.bands)
        sources = exchanger.sources[side]
        bands = exchanger.bands[side]

        roll_window!(bands.u, time)
        sample_parent!(bands.u[2], boundary_locations.u, sources.u, time)
        roll_window!(bands.v, time)
        sample_parent!(bands.v[2], boundary_locations.v, sources.v, time)
        roll_window!(bands.η, time)
        sample_parent!(bands.η[2], boundary_locations.η, sources.η, time)
        roll_window!(bands.T, time)
        sample_parent!(bands.T[2], boundary_locations.T, sources.T, time)
        roll_window!(bands.S, time)
        sample_parent!(bands.S[2], boundary_locations.S, sources.S, time)

        depth_mean = exchanger.depth_means[side]
        if !isnothing(depth_mean)
            normal = normal_velocity_name(side)
            roll_window!(depth_mean, time)
            sample_parent_depth_mean!(depth_mean[2], depth_mean_location(side), sources[normal],
                                      exchanger.bottom_heights[normal], time)
        end
    end
    return nothing
end
