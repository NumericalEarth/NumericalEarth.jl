#####
##### Frazil: the ocean below its freezing point warms back to it, its heat going to the ice that forms
#####

struct Frazil{L, F}
    liquidus :: L
    heat     :: F
end

"""
$(TYPEDSIGNATURES)

Frazil formation, an option of `ocean_simulation`. At the end of each ocean step, ocean
below its freezing point (the melting temperature given by `liquidus`) is warmed back to
it. The heat drawn, `heat` (W m⁻², ≤ 0), goes to the sea ice when one is coupled, whose
liquidus must then match `liquidus`; otherwise it is discarded. Columns under an ice shelf
form no frazil.

```jldoctest
using NumericalEarth
using Oceananigans

grid = RectilinearGrid(size=(6, 6, 6), halo=(6, 6, 5), extent=(100e3, 100e3, 10), topology=(Periodic, Periodic, Bounded))
ocean = ocean_simulation(grid; frazil = Frazil(), warn = false)
ocean.callbacks[:frazil]

# output

Callback of Frazil with LinearLiquidus on IterationInterval(1)
```
"""
Frazil(FT = Oceananigans.defaults.FloatType; liquidus = LinearLiquidus(FT)) = Frazil(liquidus, nothing)

Base.summary(frazil::Frazil) = string("Frazil with ", nameof(typeof(frazil.liquidus)))

add_frazil!(ocean, ::Nothing) = ocean

function add_frazil!(ocean, frazil)
    grid = ocean.model.grid
    heat = Field{Center, Center, Nothing}(grid)
    ocean.callbacks[:frazil] = Callback(Frazil(frazil.liquidus, heat), IterationInterval(1);
                                        callsite = TimeStepCallsite())
    return ocean
end

function (frazil::Frazil)(simulation)
    model = simulation.model
    grid  = model.grid
    ρᵒᶜ   = EarthSystemModels.reference_density(simulation)
    cᵒᶜ   = heat_capacity(simulation)
    Δt    = convert(eltype(grid), model.clock.last_Δt)

    @apply_regionally launch!(architecture(grid), grid, :xy, _frazil!,
                              frazil.heat, model.tracers.T, model.tracers.S, frazil.liquidus, grid, ρᵒᶜ, cᵒᶜ, Δt)

    return nothing
end

@kernel function _frazil!(𝒬ᶠʳᶻ, Tᵒᶜ, Sᵒᶜ, liquidus, grid, ρᵒᶜ, cᵒᶜ, Δt)
    i, j  = @index(Global, NTuple)
    Nz    = size(grid, 3)
    δ𝒬ᶠʳᶻ = zero(grid)

    # No frazil under an ice shelf, where the surface liquidus is wrong
    covered = inactive_node(i, j, Nz, grid, Center(), Center(), Center()) |
              (immersed_top_height(i, j, grid) < rnode(i, j, Nz+1, grid, Center(), Center(), Face()))

    for k = Nz:-1:1
        @inbounds begin
            Δz = Δzᶜᶜᶜ(i, j, k, grid)
            Tᵏ = Tᵒᶜ[i, j, k]
            Sᵏ = Sᵒᶜ[i, j, k]
        end
        z        = znode(i, j, k, grid, Center(), Center(), Center())
        Tₘ       = melting_temperature(liquidus, Sᵏ, z)
        freezing = !covered & (Tᵏ < Tₘ)
        δE       = freezing * ρᵒᶜ * cᵒᶜ * (Tₘ - Tᵏ)
        @inbounds Tᵒᶜ[i, j, k] = ifelse(freezing, Tₘ, Tᵏ)
        δ𝒬ᶠʳᶻ -= δE * Δz / Δt
    end

    @inbounds 𝒬ᶠʳᶻ[i, j, 1] = δ𝒬ᶠʳᶻ
end

function frazil(ocean::Simulation)
    if haskey(ocean.callbacks, :frazil)
        return ocean.callbacks[:frazil].func
    else
        return nothing
    end
end

EarthSystemModels.frazil_heat(ocean::Simulation) = EarthSystemModels.frazil_heat(frazil(ocean))
EarthSystemModels.frazil_heat(frazil::Frazil) = frazil.heat

# The frazil heat is read at the coupling point after the ocean's step, so a restart carries it.
Oceananigans.prognostic_state(frazil::Frazil) = (; heat = Oceananigans.prognostic_state(frazil.heat))

function Oceananigans.restore_prognostic_state!(frazil::Frazil, state)
    Oceananigans.restore_prognostic_state!(frazil.heat, state.heat)
    return frazil
end
