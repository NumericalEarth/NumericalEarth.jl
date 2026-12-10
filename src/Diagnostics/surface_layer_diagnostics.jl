#####
##### Surface-layer profiles of a coupling with the atmosphere, from the scales it stored
#####

# The formulation profiled and the outputs it reads: the coupling's, or one tile's of a tiled land.
profiled(formulation, outputs, ::Nothing) = (formulation, outputs)

function profiled(interface::TiledLandInterface, outputs, tile::Symbol)
    tile === :vegetated && return (interface.vegetated, tile_profile_states(Val(vegetated_state_names), outputs))
    tile === :bare      && return (interface.bare,      tile_profile_states(Val(bare_state_names),      outputs))
    throw(ArgumentError("tile must be :vegetated or :bare, found :$tile"))
end

"""
$(SIGNATURES)

Return `(; u, v, T, q)`, lazy operations on the exchange grid evaluating the Monin–Obukhov profile of the coupling
`name` of `model` at heights above its interface: the wind at `velocity_height`, the in-situ temperature at
`temperature_height` and the specific humidity at `specific_humidity_height`, in meters (the WMO observation heights
by default). For a tiled land, each is the cover-weighted mean of the tiles' profiles, or one tile's with
`tile = :vegetated` or `tile = :bare`.

Each variable is the similarity profile evaluated with the scales the coupling stored at its last solve,

```math
φ(z) = φₛ + \\frac{φ_★}{ϰ} Π(z - d, ℓ_φ, L_★) ,
```

with the wind direction taken from the stored stress and, over the ocean, the surface current added back. The
profiles are `NaN` inside the roughness sublayer `z - d ≤ ℓ_φ`, and evaluating them at or below the zero-plane
displacement `d` is an error. The temperature is in situ: `θ_★` scales a potential temperature referenced to `z = 0`,
so the adiabatic increment `g z / cᵖᵐ` is subtracted at the geometric height `z`.

Where the flux solve enhances the bulk velocity with subgrid velocities (convective gustiness, a mesoscale scale),
that enhancement is carried by `u_★`. By default the wind leaves it out, scaling the atmosphere's velocity difference
`(Δu, Δv)` at the surface-layer height `Δh`,

```math
(u, v)(z) = (uₛ, vₛ) + (Δu, Δv) \\frac{Π(z - d)}{Π(Δh - d)} .
```

With `include_subgrid_velocities = true` the wind is built from the stored `u_★` and exceeds the profile of the
atmosphere wind alone. `T` and `q` are unaffected: their scales are built from the resolved increments.
"""
function surface_layer_diagnostics(model::EarthSystemModel, name::Symbol = :atmosphere_land;
                                   tile = nothing,
                                   velocity_height = 10,
                                   temperature_height = 2,
                                   specific_humidity_height = 2,
                                   include_subgrid_velocities = false)

    haskey(model.couplings, name) ||
        throw(ArgumentError("the model makes no coupling named $name, only $(keys(model.couplings))"))

    coupling            = model.couplings[name]
    formulation, stored = profiled(coupling.formulation, model.exchange.fluxes[name], tile)
    heights             = (velocity_height, temperature_height, specific_humidity_height)
    for z in heights
        validate_surface_layer_profile(formulation, z)
    end

    inputs    = partner_values(coupling.partners, model.exchange.values, coupling.formulation)
    grid      = model.exchange.grid
    FT        = eltype(grid)
    subgrid   = Val(include_subgrid_velocities)
    variables = (u = velocity_height, v = velocity_height, T = temperature_height, q = specific_humidity_height)

    return NamedTuple{keys(variables)}(Tuple(KernelFunctionOperation{Center, Center, Nothing}(surface_layer_value, grid, formulation,
                                                                                              inputs, stored, model.clock, Val(variable),
                                                                                              convert(FT, z), subgrid)
                                             for (variable, z) in pairs(variables)))
end

@inline function surface_layer_value(i, j, k, grid, formulation, inputs, stored, clock, variable, z, subgrid)
    local_formulation = local_interface_formulation(formulation, i, j, grid, Time(clock.time))
    return surface_layer_profile(local_formulation, getvalue(inputs, i, j, 1, grid), getvalue(stored, i, j, 1, grid), variable, z, subgrid)
end
