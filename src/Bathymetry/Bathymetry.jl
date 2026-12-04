module Bathymetry

export regrid_bathymetry, regrid_topography, regrid_ocean_fraction, regrid_ice_draft, smooth_topography!, connect_basins!, ORCAGrid
export Basin
export atlantic_ocean_basin, indian_ocean_basin, southern_ocean_basin, pacific_ocean_basin, arctic_ocean_basin

using Downloads: Downloads, download
using ImageMorphology: ImageMorphology
using KernelAbstractions: @kernel, @index
using Oceananigans: Oceananigans
using Oceananigans.Architectures: architecture, CPU, on_architecture
using Oceananigans.BoundaryConditions: BoundaryConditions
using Oceananigans.DistributedComputations: DistributedComputations, DistributedGrid,
                                            reconstruct_global_grid, all_reduce
using Oceananigans.Fields: Field, interior, interpolate!
using Oceananigans.Grids: x_domain, y_domain, topology, λnode, φnode, znode, Face, Center,
                          Flat, Periodic, Bounded, Sides, Closed,
                          RectilinearGrid, LatitudeLongitudeGrid, OrthogonalSphericalShellGrid,
                          λnodes, φnodes
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Utils: launch!, SIGNATURES, TYPEDSIGNATURES
using NCDatasets: NCDatasets, Dataset
using Printf: Printf

using ..DataWrangling: AbstractStaticBathymetry, Metadatum, compute_mask, is_three_dimensional, native_grid,
using ..DataWrangling: Metadatum, native_grid,
                       dataset_variable_name, validate_dataset_coverage,
                       FieldRegridding, load_field_cache, save_field_cache, retrieve_bathymetry

using ..DataWrangling.ETOPO: ETOPO2022
using ..DataWrangling.GLORYS: GLORYSStatic
using ..DataWrangling.RTopo: RTopo2

include("label_ocean_basins.jl")
include("regrid_bathymetry.jl")
include("ocean_basin.jl")
include("smooth_topography.jl")
include("connect_basins.jl")
include("bottom_height_from_mask.jl")
include("orca_grid.jl")

end # module
