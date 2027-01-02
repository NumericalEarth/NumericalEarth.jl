#####
##### The inverse-barometer sea level of a nested ocean's Flather exterior
#####

using Oceananigans.BoundaryConditions: initialize_boundary_conditions!
using Oceananigans.Operators: Azᶜᶜᶜ
using Oceananigans.TimeSteppers: reconcile_state!

@kernel function _compute_wet_surface_area!(area, grid, Nz)
    i, j = @index(Global, NTuple)
    @inbounds area[i, j, 1] = ifelse(inactive_cell(i, j, Nz, grid), zero(grid), Azᶜᶜᶜ(i, j, Nz, grid))
end

function compute_wet_surface_area(grid)
    area = Field{Center, Center, Nothing}(grid)
    launch!(architecture(grid), grid, :xy, _compute_wet_surface_area!, area, grid, size(grid, 3))
    return area
end

# The sea level -(pᵃ / ρ₀ - ⟨pᵃ / ρ₀⟩) / g, with ⟨⟩ the mean over the child's wet surface, so that it moves no volume
struct InverseBarometer{S, A, FT}
    sea_level              :: S
    wet_surface_area       :: A
    initial_sea_level      :: S
    total_wet_surface_area :: FT
end

function InverseBarometer(child, sea_level)
    grid = child.grid
    area = compute_wet_surface_area(grid)
    total_area = all_reduce(+, sum(interior(area)), architecture(grid))
    initial_sea_level = Field{Center, Center, Nothing}(grid)
    return InverseBarometer(sea_level, area, initial_sea_level, convert(eltype(grid), total_area))
end

function update_inverse_barometer!(model, ib::InverseBarometer)
    sea_level = parent(ib.sea_level)
    sea_level .= parent(forcing_barotropic_potential(model))

    Σ = mapreduce(*, +, interior(ib.sea_level), interior(ib.wet_surface_area))
    mean_potential = all_reduce(+, Σ, architecture(model.grid)) / ib.total_wet_surface_area

    sea_level .= (mean_potential .- sea_level) ./ model.free_surface.gravitational_acceleration

    # Before the first time step the child's free surface takes the inverse-barometer sea level too, in balance with the pressure
    if model.clock.iteration == 0
        new_sea_level = interior(ib.sea_level)
        initial_sea_level = interior(ib.initial_sea_level)
        change = maximum(abs, new_sea_level .- initial_sea_level)

        if all_reduce(max, change, architecture(model.grid)) > 0
            η = interior(model.free_surface.displacement)
            η .+= (new_sea_level .- initial_sea_level) .* (interior(ib.wet_surface_area) .> 0)
            initial_sea_level .= new_sea_level

            reconcile_state!(model)
            initialize_boundary_conditions!(model)
            update_state!(model)
        end
    end

    return nothing
end
