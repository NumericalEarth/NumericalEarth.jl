#####
##### The inverse-barometer sea level of a nested ocean's Flather exterior
#####

using Oceananigans: UpdateStateCallsite
using Oceananigans.TimeSteppers: reconcile_state!
using Oceananigans.Operators: Azᶜᶜᶜ
using Oceananigans.Simulations: Callback

# The child's inverse-barometer sea level along one open side, a term of the Flather exterior sea level
struct InverseBarometerSeaLevel{Dim, I}
    inverse_barometer :: I
    index             :: Int
    along             :: NTuple{2, Int}
end

InverseBarometerSeaLevel{Dim}(inverse_barometer::I, index, along) where {Dim, I} =
    InverseBarometerSeaLevel{Dim, I}(inverse_barometer, index, along)

Adapt.adapt_structure(to, η::InverseBarometerSeaLevel{Dim}) where Dim =
    InverseBarometerSeaLevel{Dim}(adapt(to, η.inverse_barometer), η.index, η.along)

Oceananigans.Architectures.on_architecture(to, η::InverseBarometerSeaLevel{Dim}) where Dim =
    InverseBarometerSeaLevel{Dim}(on_architecture(to, η.inverse_barometer), η.index, η.along)

@inline function BoundaryConditions.getbc(η::InverseBarometerSeaLevel{Dim}, s::Integer, k::Integer, grid::AbstractGrid,
                                          args...) where Dim
    i, j = horizontal_indices(Val(Dim), η.index, clamp(s, η.along...))
    return @inbounds η.inverse_barometer[i, j, 1]
end

side_inverse_barometer(sea_level, ::Nothing) = nothing
side_inverse_barometer(sea_level::BoundaryTimeSeries{Dim}, inverse_barometer::Field) where Dim =
    InverseBarometerSeaLevel{Dim}(inverse_barometer, sea_level.index, sea_level.along)

# ηᴵᴮ = -(pᵃ / ρ₀ - ⟨pᵃ / ρ₀⟩) / g, with ⟨⟩ the mean over the child's wet surface, so that ηᴵᴮ moves no volume
struct InverseBarometer{S, P, A, FT}
    sea_level                  :: S
    potential                  :: P
    wet_surface_area           :: A
    initial_sea_level          :: S
    total_wet_surface_area     :: FT
    gravitational_acceleration :: FT
end

@kernel function _compute_wet_surface_area!(area, grid, Nz)
    i, j = @index(Global, NTuple)
    @inbounds area[i, j, 1] = ifelse(inactive_cell(i, j, Nz, grid), zero(grid), Azᶜᶜᶜ(i, j, Nz, grid))
end

function InverseBarometer(child, sea_level)
    grid = child.grid
    potential = forcing_barotropic_potential(child)

    isnothing(potential) &&
        throw(ArgumentError("the inverse-barometer sea level needs a child with an atmospheric pressure potential; " *
                            "pass `parent_includes_inverse_barometer = true` to leave it out."))

    area = Field{Center, Center, Nothing}(grid)
    launch!(architecture(grid), grid, :xy, _compute_wet_surface_area!, area, grid, size(grid, 3))
    total_area = all_reduce(+, sum(interior(area)), architecture(grid))
    g = convert(eltype(grid), child.free_surface.gravitational_acceleration)

    initial_sea_level = Field{Center, Center, Nothing}(grid)

    return InverseBarometer(sea_level, potential, area, initial_sea_level, convert(eltype(grid), total_area), g)
end

function update_inverse_barometer!(model, ib::InverseBarometer)
    ηᴵᴮ = parent(ib.sea_level)
    ηᴵᴮ .= parent(ib.potential)

    Σ = mapreduce(*, +, interior(ib.sea_level), interior(ib.wet_surface_area))
    mean_potential = all_reduce(+, Σ, architecture(model.grid)) / ib.total_wet_surface_area

    ηᴵᴮ .= (mean_potential .- ηᴵᴮ) ./ ib.gravitational_acceleration

    model.clock.iteration == 0 && add_initial_inverse_barometer!(model, ib)

    return nothing
end

# Before the first time step, the child's free surface takes ηᴵᴮ too, so it starts in balance with the pressure
function add_initial_inverse_barometer!(model, ib)
    ηᴵᴮ = interior(ib.sea_level)
    η₀ᴵᴮ = interior(ib.initial_sea_level)

    change = mapreduce((a, b) -> abs(a - b), max, ηᴵᴮ, η₀ᴵᴮ)
    all_reduce(max, change, architecture(model.grid)) > 0 || return nothing

    η = interior(model.free_surface.displacement)
    η .+= (ηᴵᴮ .- η₀ᴵᴮ) .* (interior(ib.wet_surface_area) .> 0)
    η₀ᴵᴮ .= ηᴵᴮ

    reconcile_state!(model)
    update_state!(model)

    return nothing
end

inverse_barometer_callbacks(child, ::Nothing) = ()
inverse_barometer_callbacks(child, sea_level) =
    (Callback(update_inverse_barometer!; callsite = UpdateStateCallsite(), parameters = InverseBarometer(child, sea_level)),)
