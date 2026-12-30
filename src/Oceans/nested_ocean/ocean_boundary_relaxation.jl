#####
##### Boundary relaxation of a regional ocean toward its boundary bands
#####

using Oceananigans: fields
using Oceananigans.Architectures: CPU, on_architecture
using Oceananigans.Forcings: Forcing, InflowOutflowRate, evaluate_rate
using Oceananigans.Operators: σⁿ

# The baroclinic anomaly, which leaves the barotropic flow to Flather
@inline function velocity_relaxation_tendency(i, j, k, grid, clock, fields, p)
    t = Time(clock.time)

    # The wet-column means of the child field `ψ` and of the parent's band `ψᵦ`
    H = zero(grid)
    ∫ψ = zero(grid)
    ∫ψᵦ = zero(grid)
    for n in 1:size(grid, 3)
        w = ifelse(peripheral_node(i, j, n, grid, p.location...), zero(grid), Δz(i, j, n, grid, p.location...))
        H += w
        ∫ψ  += w * @inbounds p.field[i, j, n]
        ∫ψᵦ += w * @inbounds p.band[i, j, n, t]
    end
    H = max(H, eps(H))
    ψ̄ = ∫ψ / H
    ψ̄ᵦ = ∫ψᵦ / H

    δψ = (@inbounds(p.band[i, j, k, t]) - ψ̄ᵦ) - (@inbounds(p.field[i, j, k]) - ψ̄)
    μ = @inbounds p.mask[i, j, 1]
    return μ * p.rate * δψ
end

# A tracer's tendency on a z★ grid is that of σ times the tracer
@inline function tracer_relaxation_tendency(i, j, k, grid, clock, fields, p)
    t = Time(clock.time)
    σ = σⁿ(i, j, k, grid, p.location...)
    δψ = @inbounds p.band[i, j, k, t] - p.field[i, j, k]
    r = evaluate_rate(i, j, k, grid, p.rate, p.transport_velocities, p.location) # the velocities that advect the tracers
    μ = @inbounds p.mask[i, j, 1]
    return μ * r * (σ * δψ)
end

# Taper `mask_complement`, ordered inward from an open side, up to the first land cell
function taper_inward!(mask_complement, wet, width)
    FT = eltype(mask_complement)
    for n in 1:width
        wet[n] || break
        mask_complement[n] *= 1 - cos(convert(FT, π) * (n - 1/2) / 2width)^2
    end
    return mask_complement
end

@kernel function _interpolate_relaxation_mask!(face_mask, grid, ℑ, center_mask)
    i, j = @index(Global, NTuple)
    @inbounds face_mask[i, j, 1] = ℑ(i, j, 1, grid, center_mask)
end

function relaxation_masks(grid, sides, width)
    Nx, Ny, _ = size(grid)
    wet = on_architecture(CPU(), interior(compute_wet_surface_area(grid), :, :, 1)) .> 0

    mask_complement = ones(eltype(grid), Nx, Ny)   # ∏(1 - mₛ)

    for j in 1:Ny
        :west in sides && taper_inward!(view(mask_complement, 1:width, j),         view(wet, 1:width, j),         width)
        :east in sides && taper_inward!(view(mask_complement, Nx:-1:Nx-width+1, j), view(wet, Nx:-1:Nx-width+1, j), width)
    end
    for i in 1:Nx
        :south in sides && taper_inward!(view(mask_complement, i, 1:width),         view(wet, i, 1:width),         width)
        :north in sides && taper_inward!(view(mask_complement, i, Ny:-1:Ny-width+1), view(wet, i, Ny:-1:Ny-width+1), width)
    end

    μᶜ = Field{Center, Center, Nothing}(grid)
    interior(μᶜ) .= on_architecture(architecture(grid), 1 .- mask_complement)

    # The halos hold the neighboring rank's mask on a distributed grid, and the boundary cell's mask at a wall.
    fill_halo_regions!(μᶜ)

    μᵘ = Field{Face, Center, Nothing}(grid)
    μᵛ = Field{Center, Face, Nothing}(grid)
    launch!(architecture(grid), grid, size(μᵘ)[1:2], _interpolate_relaxation_mask!, μᵘ, grid, ℑxᶠᵃᵃ, μᶜ)
    launch!(architecture(grid), grid, size(μᵛ)[1:2], _interpolate_relaxation_mask!, μᵛ, grid, ℑyᵃᶠᵃ, μᶜ)

    return (u = μᵘ, v = μᵛ, T = μᶜ, S = μᶜ)
end

function boundary_relaxation_strip(model, name, band, mask, tendency, rate, side, width, sides)
    grid = model.grid
    loc = boundary_locations[name]
    normal_range = band_range(grid, loc[boundary_dimension(side)], side, width)

    if boundary_dimension(side) == 1
        # a west or east band spans the whole side
        irange = normal_range
        jrange = 1:length(loc[2], topology(grid, 2)(), size(grid, 2))
    else
        # a south or north band stops at the west and east bands
        Nx = length(loc[1], topology(grid, 1)(), size(grid, 1))
        i₁ = :west in sides ? width + 1 : 1
        i₂ = :east in sides ? Nx - width : Nx
        irange = i₁:i₂
        jrange = normal_range
    end

    parameters = (; field = fields(model)[name], band, mask, location = loc, rate, model.transport_velocities)
    forcing = Forcing(tendency; discrete_form = true, parameters)
    return (forcings = NamedTuple{(name,)}((forcing,)), region = KernelParameters(irange, jrange, 1:size(grid, 3)))
end
