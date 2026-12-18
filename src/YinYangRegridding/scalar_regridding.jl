#####
##### Scalars at cell centers
#####

const YinYangFields = Tuple{YinYangField, Vararg{YinYangField}}
const LatitudeLongitudeFields = Tuple{LatitudeLongitudeField, Vararg{LatitudeLongitudeField}}

regional_data(fields::Tuple, r) = map(field -> getregion(field.data, r), fields)

# Regrid the interiors of `sources` onto the interiors of `destinations`, with one launch for all the fields
# and both panels: no correction, no halo fill
function regrid_interior!(destinations::LatitudeLongitudeFields, regridder, sources::YinYangFields, operator)
    grid = first(destinations).grid
    launch!(architecture(grid), grid, :xy, _regrid_from_panels!, map(field -> field.data, destinations),
            regional_data(sources, 1), regional_data(sources, 2), tables_to_latitude_longitude(regridder), size(grid, 1))
    return nothing
end

function regrid_interior!(destinations::YinYangFields, regridder, sources::LatitudeLongitudeFields, operator)
    yin = getregion(first(destinations).grid, 1)
    launch!(architecture(yin), yin, :xy, _regrid_to_panels!, regional_data(destinations, 1), regional_data(destinations, 2),
            map(field -> field.data, sources), tables_to_yin_yang(regridder, operator), size(yin, 1))
    return nothing
end

fill_scalar_halos!(fields::YinYangFields) = fill_halo_regions!(fields)
fill_scalar_halos!(fields::LatitudeLongitudeFields) = foreach(fill_halo_regions!, fields)

# `regions` holds, for each region, the data of the fields there; element `2f - 1` and `2f` of `bounds` are the
# range of field `f`
@kernel function _clamp_within_bounds!(regions, bounds)
    i, j = @index(Global, NTuple)
    clamp_regions_within_bounds!(regions, bounds, i, j)
end

@inline clamp_regions_within_bounds!(::Tuple{}, bounds, i, j) = nothing

@inline function clamp_regions_within_bounds!(regions::Tuple, bounds, i, j)
    clamp_within_bounds!(first(regions), bounds, i, j, 1)
    return clamp_regions_within_bounds!(Base.tail(regions), bounds, i, j)
end

@inline clamp_within_bounds!(::Tuple{}, bounds, i, j, f) = nothing

@inline function clamp_within_bounds!(fields::Tuple, bounds, i, j, f)
    field = first(fields)
    @inbounds lowest, highest = convert(eltype(field), bounds[2f - 1]), convert(eltype(field), bounds[2f])
    for k in axes(field, 3)
        @inbounds field[i, j, k] = clamp(field[i, j, k], lowest, highest)
    end
    return clamp_within_bounds!(Base.tail(fields), bounds, i, j, f + 1)
end

# Fill the halos of scalars, then clamp them to the range of the interior of each. Oceananigans fills the halos
# of a Yin-Yang panel by cubic interpolation from the other panel, which is not convex: a 0/1 mask overshoots to
# [-0.13, 1.13] there. Across the poles of a latitude-longitude grid the halos hold `2 c̄ - c`, which leaves the
# range of the field as well. Physics that reads halo columns must not see a fraction outside [0, 1].
#
# The clamp holds until the next ordinary `fill_halo_regions!` of the field, which overshoots again. A kernel
# that weights with a fraction in halo cells therefore clamps it where it reads it: the net fluxes of a Breeze
# atmosphere do (`bounded_fraction` in `NumericalEarthBreezeExt`), and the radiation mosaic and the blended
# skin temperature read the interior only.
#
# The ranges stay on the architecture of the fields (`interior_bounds`), where the clamp reads them. `fields`
# share a grid: one reduction gives the ranges of all of them, and one kernel clamps them on all its regions.
function fill_bounded_halos!(fields::Tuple, regridder)
    fill_scalar_halos!(fields)
    geometries = region_geometries(regridder, first(fields))
    bounds = interior_bounds(fields, regridder)
    region = getregion(first(fields).grid, 1)
    data = ntuple(r -> regional_data(fields, r), Val(length(geometries)))
    every_column = KernelParameters(axes(first(first(data)), 1), axes(first(first(data)), 2))
    launch!(architecture(region), region, every_column, _clamp_within_bounds!, data, bounds)

    return nothing
end

# Regrid the scalars `sources` onto `destinations` with `operator`, each as it is regridded alone: the fields
# share the launches of the tables, of the halo fill and of the clamp
function regrid_scalars!(destinations, regridder, sources, operator, corrections; halos = true)
    foreach(field -> validate_centered(regridder, field), destinations)
    foreach(field -> validate_centered(regridder, field), sources)
    foreach((source, correction) -> validate_correctable(regridder, source, correction), sources, corrections)
    regrid_interior!(destinations, regridder, sources, operator)
    correct_integrals!(destinations, regridder, sources, corrections)
    halos && fill_bounded_halos!(destinations, regridder)
    return destinations
end

"""
$(SIGNATURES)

Interpolate `source`, state or boundary data on the latitude-longitude grid of `regridder`, bilinearly
onto its Yin-Yang grid, and fill the halos of `destination`. This is the operator for intensive
quantities, such as sea surface temperature, and for masks and fractions sampled at points. It conserves
nothing: fluxes take `transfer_flux!`.

`source` and `destination` are fields at (Center, Center) with one vertical level, or pairs `(u, v)` of
horizontal vector components: eastward and northward at (Center, Center) on the latitude-longitude grid,
and in each panel's basis on the Yin-Yang grid, either both at (Center, Center) or on the C-grid. Vectors
are interpolated as Cartesian 3-vectors, as in `transfer_flux!`.

Bounds
======

- Interior: every value is a convex combination of source values, so it lies within the range of the
  source. A fraction in `[0, 1]` stays in `[0, 1]`. Destination nodes that coincide with source nodes
  take the source values bit for bit.
- Halos of a scalar: filled by Oceananigans' cubic interpolation between panels, which overshoots, and
  then clamped to the range of the interior, so the same bounds hold there until the halos are filled
  again: a later `fill_halo_regions!(destination)` overshoots. Code that reads a fraction in halo cells
  must clamp it there.
- Vector components are not bounded.
"""
function interpolate_to_yin_yang!(destination::YinYangField, regridder::YinYangRegridder, source::LatitudeLongitudeField)
    regrid_scalars!((destination,), regridder, (source,), BilinearInterpolation(), (nothing,))
    return destination
end

"""
$(SIGNATURES)

Transfer the flux `source` onto `destination` with the area-weighted averages of `regridder`, and fill
the halos of `destination`. One of the two is on the Yin-Yang grid of `regridder` and the other on its
latitude-longitude grid. Both are fields at (Center, Center) with one vertical level, or both are pairs
`(u, v)` of horizontal vector components. State is not a flux: it takes `interpolate_to_yin_yang!`, or
Oceananigans' `interpolate!` from the Yin-Yang grid.

- Latitude-longitude → Yin-Yang: each cell of both panels takes the average of the source over the cell.
- Yin-Yang → latitude-longitude: each cell takes the average of the source over the part of the cell
  that each panel owns.

The averages are piecewise constant: first-order accurate.

Vectors
=======

`(u, v)` on the latitude-longitude grid are the eastward and northward components at (Center, Center).
On the Yin-Yang grid they are the components in each panel's basis, either both at (Center, Center) or on
the C-grid, at (Face, Center) and (Center, Face). The components are converted to a Cartesian 3-vector
at cell centers, each Cartesian component is averaged as a scalar, and the result is projected onto the
destination basis. C-grid sources are averaged to cell centers as a pair first, so their halos must be
filled; C-grid destinations are interpolated from the centers and then filled with
`fill_halo_regions!((u, v))`. The halos of a (Center, Center) pair on the Yin-Yang grid are not filled.

TODO: Oceananigans fills Yin-Yang halos of the C-grid pair only; a (Center, Center) pair needs
`fill_halo_regions!((u, v))` for both components at cell centers upstream.

Correction
==========

The averages are row-normalized and only approximately conservative. `correction` closes the global
integral of the result on that of `source`, in the ownership quadrature of `surface_integral`. It closes
that budget only: the transfer is not locally conservative with or without it, and the flux through the
seam between the panels is not conserved.

- `nothing`: no correction. The integral differs by the conservation residual of the averages.
- `GlobalRescaling()`: one multiplicative factor, for finite, non-negative scalars. A source with negative,
  NaN or infinite values is an error, raised before `destination` is written; `defer_validation!` raises
  it later instead, so that no transfer waits for the device.
- `UniformRedistribution()`: a uniform additive shift, for scalars of either sign and for vectors, whose
  net force and net torque are both closed. For a C-grid pair they are measured and closed at the faces,
  after the conversion from the centers; see `surface_force_and_torque`.

Bounds
======

- Interior, `correction = nothing`: convex averages, within the range of the source.
- Interior, `GlobalRescaling()`: the sign is kept; the upper bound is scaled by the correction factor.
- Interior, `UniformRedistribution()`: no bounds; a non-negative flux can become slightly negative.
- Halos of a scalar: clamped to the range of the interior, whatever the correction, until the halos are
  filled again.
- Vector components are not bounded.
"""
function transfer_flux!(destination::Field, regridder::YinYangRegridder, source::Field; correction = nothing, halos = true)
    regrid_scalars!((destination,), regridder, (source,), AreaWeightedAverage(), (correction,); halos)
    return destination
end

"""
$(SIGNATURES)

Transfer each of the fluxes `sources` onto the field of `destinations` at the same position, as
`transfer_flux!(destination, regridder, source; correction)` does one at a time with the correction of
`corrections` at that position, and with fewer kernel launches: the fields share those of the averages, of
the halo fill and of the clamp of the halos. `sources` are scalars on one grid of `regridder` and
`destinations` scalars on the other. A violation of `GlobalRescaling` is raised before any destination is written.
With `halos = false` the halos of the destinations are neither filled nor clamped: a caller that reads the interior only saves the launches.
"""
transfer_fluxes!(destinations::Tuple, regridder::YinYangRegridder, sources::Tuple;
                 corrections = map(Returns(nothing), sources), halos = true) =
    regrid_scalars!(destinations, regridder, sources, AreaWeightedAverage(), corrections; halos)

"""
$(SIGNATURES)

Interpolate each of the scalars `sources` onto the field of `destinations` at the same position, as
`interpolate_to_yin_yang!(destination, regridder, source)` does one at a time, with fewer kernel launches.
"""
interpolate_scalars_to_yin_yang!(destinations::Tuple, regridder::YinYangRegridder, sources::Tuple; halos = true) =
    regrid_scalars!(destinations, regridder, sources, BilinearInterpolation(), map(Returns(nothing), sources); halos)
