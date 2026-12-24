using Oceananigans: location
using Oceananigans.BoundaryConditions: BoundaryConditions
using Oceananigans.Fields: instantiated_location
using Oceananigans.MultiRegion: MultiRegionField
using Oceananigans.TurbulenceClosures: with_penetrative_radiation
using Oceananigans.Utils: Utils, MultiRegionObject, construct_regionally, getregion, _getregion, regions

# Surface fluxes and forcings of an ocean on a multi-region grid: each region receives its own part
@regional MultipleFluxes, FreshwaterExchange{name}, BarotropicPotentialForcing

@inline Utils.getregion(c::IMEXFlux, r)  = IMEXFlux(_getregion(c.explicit_flux, r), _getregion(c.implicit_coefficient, r))
@inline Utils._getregion(c::IMEXFlux, r) = IMEXFlux(getregion(c.explicit_flux, r), getregion(c.implicit_coefficient, r))

# CATKE carries the penetrating radiation, whose surface flux is a field
@inline Utils.getregion(c::CATKEVerticalDiffusivity, r)  = with_penetrative_radiation(c, _getregion(c.penetrative_radiation, r))
@inline Utils._getregion(c::CATKEVerticalDiffusivity, r) = with_penetrative_radiation(c, getregion(c.penetrative_radiation, r))

# The indices of a multi-region `Field` are a `MultiRegionObject`, which the method for `Field` rejects
function BoundaryConditions.regularize_boundary_condition(condition::MultiRegionField, grid, loc, dim, side, args...)
    location(condition)[dim] === Nothing ||
        throw(ArgumentError("A multi-region Field used as a boundary condition on dimension $dim must be reduced along it."))
    return condition
end

surface_level(data, k) = view(data, :, :, k:k)
surface_level(data::MultiRegionObject, k) = construct_regionally(surface_level, data, k)

"""
    top_condition_field(extract, field)

The flux `Field` that `extract` finds in the top boundary condition of `field`. The boundary conditions of a
multi-region field are stored by region, so there the regional flux fields are joined into one multi-region
`Field` that shares their memory.
"""
top_condition_field(extract, field) = extract(field.boundary_conditions.top.condition)

function top_condition_field(extract, field::MultiRegionField)
    regional_fields = map(r -> extract(getregion(field.boundary_conditions, r).top.condition), Tuple(regions(field.grid)))
    return join_regional_fields(regional_fields, field.grid)
end

join_regional_fields(regional_fields, grid) = first(regional_fields)   # `nothing` or a `ZeroField`

function join_regional_fields(regional_fields::Tuple{Field, Vararg{Field}}, grid)
    flux = first(regional_fields)
    loc = instantiated_location(flux)
    template = Field(loc, grid)
    return Field(loc, grid, MultiRegionObject(map(f -> f.data, regional_fields)), template.boundary_conditions, template.indices)
end
