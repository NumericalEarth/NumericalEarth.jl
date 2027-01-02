# [Nested regional ocean](@id nested-ocean)

A nested ocean is a regional hydrostatic ocean, the _child_, driven one-way at its open sides by a coarser _parent_: an
ocean reanalysis such as `GLORYSDaily()`, or any [`PrescribedOcean`](@ref). [`nested_ocean_simulation`](@ref) builds the
whole nest from a grid and a dataset, and [`nested_ocean_model`](@ref) builds the model alone; either goes into an
[`OceanOnlyModel`](@ref) or an [`OceanSeaIceModel`](@ref) like any other ocean. The [Bouvet Island example](@ref bouvet-nested-ocean)
shows a complete setup.

A parent can also be built in memory. Here a uniform eastward flow surrounds a smaller child domain, which is nested in
it and stepped three times:

```@example nested
using NumericalEarth
using Oceananigans
using Oceananigans.Units

parent_grid = LatitudeLongitudeGrid(size = (12, 12, 6), longitude = (-2, 2), latitude = (28, 32),
                                    z = (-1000, 0), topology = (Bounded, Bounded, Bounded))

parent_ocean = PrescribedOcean(parent_grid, [0.0, 10days])
set!(parent_ocean; T = 15, S = 35, u = 0.1, v = 0, η = 0)

child_grid = LatitudeLongitudeGrid(size = (20, 20, 6), halo = (7, 7, 7), longitude = (-1, 1), latitude = (29, 31),
                                   z = (-1000, 0), topology = (Open, Open, Bounded))

nested = nested_ocean_model(parent_ocean, child_grid)

simulation = Simulation(nested; Δt = 1minute, stop_iteration = 3, verbose = false)
run!(simulation)
nested
```

## Open boundaries

On each `Open` side of the child's grid:

| Field | Scheme | Default |
|:------|:-------|:--------|
| boundary-normal and tangential velocity | oblique radiation | nudged toward the parent over 9 hours on inflow, 360 days on outflow |
| tracers | tracer reservoir | relaxed toward the parent over 20 km on inflow |
| barotropic transport | Flather | |
| free surface | Chapman | |

## Bathymetry at the boundaries

A parent's boundary transport fits only the water column it was computed over. For this reason the child's bottom is
blended toward the parent's seafloor near the open sides, and the Flather exterior transport is the parent's depth mean
over its own column.

## Inverse barometer

Ocean reanalyses such as GLORYS have no inverse-barometer response in their sea level, while a child forced with
atmospheric pressure does. Adding the child's own response to the parent's sea level in the Flather exterior keeps the
pressure-driven sea level from reading as a jump at the open sides. The added sea level has zero mean over the child's
wet surface, so it moves no volume.

## Sea ice

[`nested_sea_ice_simulation`](@ref) builds a sea ice simulation over a nested ocean, with the parent's sea ice
([`parent_sea_ice`](@ref)) read from the same dataset and entering through the open sides ([`nested_sea_ice_boundary_conditions`](@ref)).
[`set_parent_sea_ice!`](@ref) sets the sea ice state from the parent.

## Constructors

```@docs
nested_ocean_simulation
nested_ocean_model
```
