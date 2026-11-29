#####
##### Ice shelf tracer flux forcing spread over the boundary layer
#####

using Oceananigans.Forcings: Forcing

# Spread the flux over the sensed boundary layer, weighted by cell thickness
@inline function ice_shelf_tracer_flux_forcing(i, j, k, grid, clock, model_fields, p)
    kt = @inbounds p.k_draft[i, j, 1]
    kt_safe = max(kt, 1)

    FT = eltype(grid)
    active = (kt > 0) & (k <= kt)

    total_weight = zero(FT)
    own_weight   = zero(FT)
    remaining    = p.boundary_layer_thickness

    if active
        for kk in kt_safe:-1:1
            immersed_cell(i, j, kk, grid) && break
            Δz = Δzᶜᶜᶜ(i, j, kk, grid)
            w = min(Δz, remaining)
            total_weight += w
            own_weight = ifelse(kk == k, w, own_weight)
            remaining -= w
            remaining > zero(FT) || break
        end
    end

    J      = - ice_shelf_tracer_flux(p.tracer, i, j, kt_safe, grid, p, model_fields)
    Δz_own = Δzᶜᶜᶜ(i, j, k, grid)

    return ifelse(own_weight > zero(FT), J * own_weight / total_weight / Δz_own, zero(grid))
end

@inline ice_shelf_tracer_flux(::Val{:T}, i, j, k, grid, p, fields) =
    @inbounds p.fluxes.interface_heat[i, j, 1] / (p.reference_density * p.heat_capacity)

# The meltwater volume enters at the interface temperature, cancelling the topmost wet cell's temperature it carries in
@inline ice_shelf_tracer_flux(::Val{:T}, i, j, k, grid::MutableGridOfSomeKind, p, fields) =
    @inbounds p.fluxes.interface_heat[i, j, 1] / (p.reference_density * p.heat_capacity) -
              p.fluxes.freshwater_heat_content[i, j, 1] + fields.T[i, j, k] * p.fluxes.freshwater[i, j, 1]

# The meltwater volume dilutes the column at the salinity of its topmost wet cell
@inline ice_shelf_tracer_flux(::Val{:S}, i, j, k, grid, p, fields) =
    @inbounds p.fluxes.salt[i, j, 1] + fields.S[i, j, k] * p.fluxes.freshwater[i, j, 1]

"""
$(TYPEDSIGNATURES)

Return a `NamedTuple` `(T = Forcing(...), S = Forcing(...))` that injects the
ice shelf melt/heat/salt fluxes computed by [`compute_ice_shelf_fluxes!`](@ref)
as an explicit tracer tendency (Losch, 2008). The tendency is spread, weighted by
cell thickness, across the same boundary layer (thickness
`interface.properties.boundary_layer_thickness`) that the ocean state is averaged
over, rather than concentrated in the topmost active cell. This avoids an amplified tendency in thin `PartialCellVerticalBoundaries` cells and
a mismatch between the sensing and forcing layers in shallow water columns. On a grid with a
`MutableVerticalDiscretization` the tuple also has an `η` entry holding the freshwater volume flux.
Merge into a model's own `forcing` `NamedTuple` before passing to the model constructor:

```jldoctest
using Oceananigans
using NumericalEarth

underlying_grid = RectilinearGrid(size = (2, 1, 4), x = (0, 2), y = (0, 1), z = (-1, 0),
                                  topology = (Bounded, Periodic, Bounded))
bottom(x, y) = -1
grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom))

interface = IceShelfOceanInterface(grid)
forcing = ice_shelf_tracer_forcing(interface)

keys(forcing)

# output
(:T, :S)
```
"""
function ice_shelf_tracer_forcing(interface::IceShelfOceanInterface)
    properties = interface.properties
    parameters = (k_draft = interface.k_draft,
                  fluxes = interface.fluxes,
                  boundary_layer_thickness = properties.boundary_layer_thickness,
                  reference_density = properties.reference_density,
                  heat_capacity = properties.heat_capacity)

    temperature_parameters = merge(parameters, (; tracer = Val(:T)))
    salinity_parameters = merge(parameters, (; tracer = Val(:S)))

    tracer_forcing = (T = Forcing(ice_shelf_tracer_flux_forcing; discrete_form = true, parameters = temperature_parameters),
                      S = Forcing(ice_shelf_tracer_flux_forcing; discrete_form = true, parameters = salinity_parameters))

    return merge(tracer_forcing, freshwater_forcing(interface.k_draft.grid, interface.fluxes.freshwater))
end

freshwater_forcing(grid, Jʷ) = NamedTuple()
freshwater_forcing(::MutableGridOfSomeKind, Jʷ) = (; η = Jʷ)
