#####
##### Ice shelf tracer flux and drag forcing spread over the boundary layer
#####

using Oceananigans.Forcings: Forcing

# Fraction per unit thickness of column (i, j)'s interface flux that goes into cell k, spread over the sensed boundary layer
@inline function boundary_layer_weight(i, j, k, grid, k_draft, H)
    kt = @inbounds k_draft[i, j, 1]
    kt_safe = max(kt, 1)

    FT = eltype(grid)
    active = (kt > 0) & (k <= kt)

    total_weight = zero(FT)
    own_weight   = zero(FT)
    remaining    = H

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
    kt = max(@inbounds(p.k_draft[i, j, 1]), 1)
    J  = - ice_shelf_tracer_flux(p.tracer, i, j, kt, grid, p, model_fields)
    return J * boundary_layer_weight(i, j, k, grid, p.k_draft, p.boundary_layer_thickness)
end

@inline ice_shelf_drag(i, j, k, grid, τ, p) =
    - @inbounds(τ[i, j, 1]) * boundary_layer_weight(i, j, k, grid, p.k_draft, p.boundary_layer_thickness)

@inline ice_shelf_u_drag_forcing(i, j, k, grid, clock, model_fields, p) = ℑxᶠᵃᵃ(i, j, k, grid, ice_shelf_drag, p.fluxes.x_stress, p)
@inline ice_shelf_v_drag_forcing(i, j, k, grid, clock, model_fields, p) = ℑyᵃᶠᵃ(i, j, k, grid, ice_shelf_drag, p.fluxes.y_stress, p)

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

Return a `NamedTuple` `(T = Forcing(...), S = Forcing(...), u = Forcing(...), v = Forcing(...))`
that injects the ice shelf melt/heat/salt fluxes and the ice-ocean drag computed by
[`compute_ice_shelf_fluxes!`](@ref) as explicit tendencies (Losch, 2008). The tendencies are spread,
weighted by cell thickness, across the same boundary layer (thickness
`interface.properties.boundary_layer_thickness`) that the ocean state is averaged
over, rather than concentrated in the topmost active cell. This avoids an amplified tendency in thin
`PartialCellVerticalBoundaries` cells and a mismatch between the sensing and forcing layers in shallow
water columns, and makes the drag the one that sets the friction velocity, ``|\\boldsymbol{τ}| = ρ_o u_*^2``.
On a grid with a `MutableVerticalDiscretization` the tuple also has an `η` entry holding
the freshwater volume flux. Merge into a model's own `forcing` `NamedTuple` before passing to the model constructor:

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
    properties = interface.properties
    parameters = (k_draft = interface.k_draft,
                  fluxes = interface.fluxes,
                  boundary_layer_thickness = properties.boundary_layer_thickness,
                  reference_density = properties.reference_density,
                  heat_capacity = properties.heat_capacity)

    temperature_parameters = merge(parameters, (; tracer = Val(:T)))
    salinity_parameters = merge(parameters, (; tracer = Val(:S)))

    forcing = (T = Forcing(ice_shelf_tracer_flux_forcing; discrete_form = true, parameters = temperature_parameters),
               S = Forcing(ice_shelf_tracer_flux_forcing; discrete_form = true, parameters = salinity_parameters),
               u = Forcing(ice_shelf_u_drag_forcing; discrete_form = true, parameters),
               v = Forcing(ice_shelf_v_drag_forcing; discrete_form = true, parameters))

    return merge(forcing, freshwater_forcing(interface.k_draft.grid, interface.fluxes.freshwater))
end

freshwater_forcing(grid, Jʷ) = NamedTuple()
freshwater_forcing(::MutableGridOfSomeKind, Jʷ) = (; η = Jʷ)
