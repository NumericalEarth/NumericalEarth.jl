#####
##### Ice shelf tracer flux and drag forcing spread over the boundary layer
#####

using Oceananigans.Forcings: Forcing

# Fraction per unit thickness of the column's interface flux that goes into cell k, spread over the sensed boundary layer
@inline function boundary_layer_weight(i, j, k, grid, H_TBL)
    kt = ice_draft_cell(i, j, grid)
    kt_safe = max(kt, 1)

    FT = eltype(grid)
    active = (kt > 0) & (k <= kt)

    total_weight = zero(FT)
    own_weight   = zero(FT)
    remaining    = H_TBL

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

    return ifelse(own_weight > zero(FT), own_weight / total_weight / Δzᶜᶜᶜ(i, j, k, grid), zero(grid))
end

@inline function ice_shelf_tracer_flux_forcing(i, j, k, grid, clock, model_fields, p)
    kt = max(ice_draft_cell(i, j, grid), 1)
    J  = - ice_shelf_tracer_flux(p.tracer, i, j, kt, p, model_fields)
    return J * boundary_layer_weight(i, j, k, grid, p.boundary_layer_thickness)
end

@inline ice_shelf_drag(i, j, k, grid, τ, H_TBL) = - @inbounds(τ[i, j, 1]) * boundary_layer_weight(i, j, k, grid, H_TBL)

@inline ice_shelf_u_drag_forcing(i, j, k, grid, clock, model_fields, p) =
    ℑxᶠᵃᵃ(i, j, k, grid, ice_shelf_drag, p.fluxes.x_stress, p.boundary_layer_thickness)

@inline ice_shelf_v_drag_forcing(i, j, k, grid, clock, model_fields, p) =
    ℑyᵃᶠᵃ(i, j, k, grid, ice_shelf_drag, p.fluxes.y_stress, p.boundary_layer_thickness)

@inline ice_shelf_tracer_flux(::Val{:T}, i, j, k, p, fields) = @inbounds p.fluxes.temperature[i, j, 1]

# The meltwater volume dilutes the column at the salinity of its topmost wet cell, as a virtual salt flux
@inline ice_shelf_tracer_flux(::Val{:S}, i, j, k, p, fields) =
    @inbounds p.fluxes.salt[i, j, 1] + fields.S[i, j, k] * p.fluxes.freshwater[i, j, 1]

"""
$(TYPEDSIGNATURES)

Return a `NamedTuple` `(T = Forcing(...), S = Forcing(...), u = Forcing(...), v = Forcing(...))`
that injects the ice shelf melt/heat/salt fluxes and the ice-ocean drag computed by
`compute_ice_shelf_fluxes!` as explicit tendencies (Losch, 2008). The tendencies are spread, weighted by
cell thickness, across the same boundary layer (thickness
`interface.properties.boundary_layer_thickness`) that the ocean state is averaged
over, rather than concentrated in the topmost active cell. This avoids an amplified tendency in thin
`PartialCellVerticalBoundaries` cells and a mismatch between the sensing and forcing layers in shallow
water columns, and makes the drag the one that sets the friction velocity, ``|\\boldsymbol{τ}| = ρ_o u_*^2``.
Merge into a model's own `forcing` `NamedTuple` before passing to the model constructor:

```jldoctest
using Oceananigans
using NumericalEarth

underlying_grid = RectilinearGrid(size = (2, 1, 4), x = (0, 2), y = (0, 1), z = (-1, 0),
                                  topology = (Bounded, Periodic, Bounded))
bottom(x, y) = -1
grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom))

interface = IceShelfOceanInterface(grid)
forcing = ice_shelf_forcing(interface)

keys(forcing)

# output
(:T, :S, :u, :v)
```
"""
function ice_shelf_forcing(interface::IceShelfOceanInterface)
    parameters = (fluxes = interface.fluxes,
                  boundary_layer_thickness = interface.properties.boundary_layer_thickness)

    return (T = Forcing(ice_shelf_tracer_flux_forcing; discrete_form = true, parameters = merge(parameters, (; tracer = Val(:T)))),
            S = Forcing(ice_shelf_tracer_flux_forcing; discrete_form = true, parameters = merge(parameters, (; tracer = Val(:S)))),
            u = Forcing(ice_shelf_u_drag_forcing; discrete_form = true, parameters),
            v = Forcing(ice_shelf_v_drag_forcing; discrete_form = true, parameters))
end
