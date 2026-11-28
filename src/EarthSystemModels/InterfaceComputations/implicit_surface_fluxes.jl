#####
##### Implicit (backward-Euler) surface fluxes, realized once on the exchange grid
#####

"""
$(TYPEDSIGNATURES)

Whether `atmosphere` takes the surface fluxes implicitly in its lowest layer: `false`, the default, leaves the similarity
fluxes as they are (explicit); an atmosphere that applies the fluxes as operator-split sources into thin lowest layers
returns `true`. The implicit step is the coupling step of the Earth system model (its clock's `last_Δt`), not the
atmosphere's own `Δt`, which a coupled atmosphere need not set.
"""
implicit_surface_fluxes(atmosphere) = false

# The step of the implicit update: the coupling step, zero (explicit) before the first one is known
function implicit_flux_step(coupled_model)
    implicit_surface_fluxes(coupled_model.atmosphere) || return 0
    Δt = coupled_model.clock.last_Δt
    return isfinite(Δt) && Δt > 0 ? Δt : 0
end

"""
$(TYPEDSIGNATURES)

Replace the fluxes of `interface` by the fluxes realized by a backward-Euler step of the lowest atmospheric
layer. With the surface state and the exchange conductance `G` of the similarity solve held over the step `Δt`,
a flux `F = G (φˢ - φ)` into a layer of capacity `C` per unit area realizes

    C (φ⁺ - φ) = Δt G (φˢ - φ⁺)   ⟹   F⁺ = F / (1 + Δt G / C),

which cannot overshoot the surface value for any `Δt` (a wind cannot reverse, a layer cannot be heated past
the surface) and tends to `F` as `Δt → 0`. The layer's mass per unit area is `2 ρ z`, the layer centered at the
exchange height `z`; its heat capacity is `cᵖᵐ` times that. One coefficient scales both stress components.

The realized fluxes overwrite the interface fluxes before they are assembled into the net fluxes, so the
atmosphere, the ocean, the sea ice and the land all exchange the same flux: what the atmosphere gains, the
surface loses.
"""
function realize_implicit_surface_fluxes!(coupled_model, interface)
    isnothing(interface) && return nothing
    Δt = implicit_flux_step(coupled_model)
    iszero(Δt) && return nothing

    exchanger = coupled_model.interfaces.exchanger
    grid = exchanger.grid
    FT = eltype(grid)
    atmosphere_data = merge(exchanger.atmosphere.state, (; h_bℓ = boundary_layer_height(coupled_model.atmosphere)))
    atmosphere_properties = (thermodynamics_parameters = thermodynamics_parameters(coupled_model.atmosphere),
                             surface_layer_height = coupled_model.interfaces.properties.surface_layer_height)

    # Over the same range as the flux kernels, the first halo included, from which face fluxes are interpolated
    launch!(architecture(grid), grid, interface_kernel_parameters(grid), _realize_implicit_surface_fluxes!,
            computed_fluxes(interface), atmosphere_data, atmosphere_properties, convert(FT, Δt))

    return nothing
end

# One (explicit) unless `Δt G / C` is finite and positive: cells without an atmosphere state, such as the halos and
# inactive cells of the exchange grid, have no layer capacity, and a NaN there would spread through the conservative regrid
@inline function implicit_flux_factor(G, C, Δt)
    a = Δt * G / C
    return ifelse(isfinite(a) & (a > 0), 1 / (1 + a), one(a))
end

@kernel function _realize_implicit_surface_fluxes!(fluxes, atmosphere_state, atmosphere_properties, Δt)
    i, j = @index(Global, NTuple)

    ℂᵃᵗ = atmosphere_properties.thermodynamics_parameters
    Ψₐ = local_atmosphere_state(i, j, atmosphere_state, atmosphere_properties)
    ρᵃᵗ = AtmosphericThermodynamics.air_density(ℂᵃᵗ, Ψₐ.T, Ψₐ.p, Ψₐ.q)
    cᵖᵐ = AtmosphericThermodynamics.cp_m(ℂᵃᵗ, Ψₐ.q)
    M = 2 * ρᵃᵗ * Ψₐ.z

    @inbounds begin
        rᵘ = implicit_flux_factor(fluxes.momentum_conductance[i, j, 1], M, Δt)
        rᵀ = implicit_flux_factor(fluxes.heat_conductance[i, j, 1], cᵖᵐ * M, Δt)
        rᵛ = implicit_flux_factor(fluxes.vapor_conductance[i, j, 1], M, Δt)

        fluxes.x_momentum[i, j, 1]    *= rᵘ
        fluxes.y_momentum[i, j, 1]    *= rᵘ
        fluxes.sensible_heat[i, j, 1] *= rᵀ
        fluxes.water_vapor[i, j, 1]   *= rᵛ
        fluxes.latent_heat[i, j, 1]   *= rᵛ
    end
end
