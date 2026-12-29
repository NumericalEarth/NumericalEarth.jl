#####
##### A component's values on the exchange grid
#####

# The `x` component of each horizontal vector names its `y` component.
const vector_pairs = (x_velocity               = :y_velocity, 
                      surface_layer_x_velocity = :surface_layer_y_velocity, 
                      x_wind_stress            = :y_wind_stress,
                      x_ice_stress             = :y_ice_stress)

const cell_centers = (Center(), Center(), nothing)

"""
$(SIGNATURES)

The values of a component's `state` on the exchange `grid`, with its numbers in the exchange grid's float type. With no
`interpolation_indices` (the component's grid is the exchange grid) its fields are read in place at cell centers.
Otherwise each field gets a field on the exchange grid, and `interpolation_state` holds each field with its source, a
vector's two fields with its two components and the component's grid; both are kept in the values. Vectors are in the
exchange grid's directions.
"""
function component_values(state, own_grid, grid, interpolation_indices)
    paired = ()
    for (x, y) in pairs(vector_pairs)
        if haskey(state, x) && haskey(state, y)
            paired = (paired..., x, y)
        end
    end

    exchanged           = NamedTuple()
    interpolation_state = NamedTuple()

    for name in keys(state)
        value = state[name]

        if value isa Number
            exchanged = merge(exchanged, (; name => convert(eltype(grid), value)))

        elseif !(value isa AbstractArray) || value isa ZeroField
            exchanged = merge(exchanged, (; name => value))

        elseif isnothing(interpolation_indices)
            exchanged = merge(exchanged, (; name => interpolate_operation(cell_centers, value)))

        elseif name in paired
            exchanged = merge(exchanged, (; name => Field{Center, Center, Nothing}(grid)))

        else
            field               = Field{Center, Center, Nothing}(grid)
            exchanged           = merge(exchanged, (; name => field))
            interpolation_state = merge(interpolation_state, (; name => (field, interpolate_operation(cell_centers, value))))
        end
    end

    for (x, y) in pairs(vector_pairs)
        if x in paired && !isnothing(interpolation_indices)
            u                   = interpolate_operation(cell_centers, state[x])
            v                   = interpolate_operation(cell_centers, state[y])
            interpolation_state = merge(interpolation_state, (; x => ((exchanged[x], exchanged[y]), (u, v), own_grid)))
        end
    end

    return merge(exchanged[keys(state)], (; interpolation_indices, interpolation_state))
end

"""
$(SIGNATURES)

The `FractionalIndices` on `own_grid` of the center of every cell of the exchange `grid` that `surface_kernel_parameters`
covers, held over the whole parent array of a surface field. A halo cell's index is clamped into `own_grid`'s halos in a
bounded direction, so that its interpolation reads within the array.
"""
function fractional_indices(grid, own_grid)
    FT      = eltype(own_grid)
    # A direction in which the component's grid is Flat has no fractional index.
    I       = topology(own_grid, 1) === Flat ? Nothing : FT
    J       = topology(own_grid, 2) === Flat ? Nothing : FT
    Tx, Ty  = total_size(grid, cell_centers)[1:2]
    Hx, Hy  = halo_size(grid)[1:2]
    data    = Array{FractionalIndices{I, J, Nothing}}(undef, Tx, Ty)
    indices = OffsetArray(on_architecture(architecture(grid), data), -Hx, -Hy)
    launch!(architecture(grid), grid, surface_kernel_parameters(grid), _fractional_indices!, indices, grid, own_grid)
    return indices
end

@kernel function _fractional_indices!(indices, grid, own_grid)
    i, j      = @index(Global, NTuple)
    λ         = ξnode(i, j, 1, grid, Center(), Center(), Center())
    φ         = ηnode(i, j, 1, grid, Center(), Center(), Center())
    index     = FractionalIndices((λ, φ, nothing), own_grid, Center(), Center(), nothing)
    halo      = (i < 1) | (i > size(grid, 1)) | (j < 1) | (j > size(grid, 2))
    TX, TY, _ = topology(own_grid)
    Nx, Ny, _ = size(own_grid)
    Hx, Hy, _ = halo_size(own_grid)
    fi        = clamp_fractional_index(index.i, TX(), Nx, Hx, halo)
    fj        = clamp_fractional_index(index.j, TY(), Ny, Hy, halo)
    @inbounds indices[i, j] = FractionalIndices(fi, fj, nothing)
end

# A halo cell's index is held where the interpolation can reach: ⌊f⌋ and ⌊f⌋ + 1 within 1 - H and N + H, in a periodic
# direction at the interior cell the halo copies.
@inline clamp_fractional_index(::Nothing, topology, N, H, halo) = nothing

@inline function clamp_fractional_index(fractional_index, topology, N, H, halo)
    FT      = typeof(fractional_index)
    lowest  = convert(FT, 1 - H)
    highest = prevfloat(convert(FT, N + H))
    return ifelse(halo, clamp(fractional_index, lowest, highest), fractional_index)
end

@inline function clamp_fractional_index(fractional_index, ::Periodic, N, H, halo)
    FT = typeof(fractional_index)
    return ifelse(halo, mod(fractional_index - 1, convert(FT, N)) + 1, fractional_index)
end

"""
$(SIGNATURES)

Fill each field on the exchange grid of a component's `values` from its source in `interpolation_state`, at the
`interpolation_indices`.
"""
function interpolate_values!(values)
    interpolation_indices = values.interpolation_indices
    foreach_element(Tuple(values.interpolation_state)) do entry
        interpolate_value!(entry..., interpolation_indices)
    end
    return nothing
end

interpolate_value!(dst, src, indices) = launch!(architecture(dst.grid), dst.grid, surface_kernel_parameters(dst.grid), _interpolate_value!, dst, src, indices)
interpolate_value!((u, v)::Tuple, (own_u, own_v)::Tuple, own_grid, indices) = launch!(architecture(u.grid), u.grid, surface_kernel_parameters(u.grid), _interpolate_vector!, u, v, own_u, own_v, own_grid, indices, u.grid)

@kernel function _interpolate_value!(dst, src, indices)
    i, j = @index(Global, NTuple)
    @inbounds dst[i, j, 1] = value_at_indices(src, indices[i, j])
end

@inline function value_at_indices(src, (i, j)::Tuple{Int, Int})
    ψ = @inbounds src[max(i, 1), max(j, 1), 1]
    return ifelse(i > 0, ψ, zero(ψ))
end

@inline value_at_indices(src, indices::FractionalIndices) = interpolate(indices, src)

@kernel function _interpolate_vector!(u, v, own_u, own_v, own_grid, indices, grid)
    i, j   = @index(Global, NTuple)
    ij     = @inbounds indices[i, j]
    uₑ, vₑ = vector_at_indices(own_u, own_v, ij, own_grid)
    uᵢ, vᵢ = intrinsic_vector(i, j, 1, grid, uₑ, vₑ)
    @inbounds u[i, j, 1] = uᵢ
    @inbounds v[i, j, 1] = vᵢ
end

# The vector at a cell of the component's grid, turned to geographic directions; zero outside the grid.
@inline function vector_at_indices(u, v, (i, j)::Tuple{Int, Int}, grid)
    uₑ, vₑ = extrinsic_vector(max(i, 1), max(j, 1), 1, grid, u, v)
    return ifelse(i > 0, uₑ, zero(uₑ)), ifelse(i > 0, vₑ, zero(vₑ))
end

# Bilinear at fractional indices, which exist only on grids whose directions are geographic.
@inline vector_at_indices(u, v, indices::FractionalIndices, grid) = (interpolate(indices, u), interpolate(indices, v))

#####
##### A component's boundaries, regridded from the exchange grid
#####

"""
$(SIGNATURES)

Compute the boundaries of the component `name`:
First we compute any computed fields. Then, when the component grid is not the interfaces' grid,
each boundary from an origin on another grid than the component's (an interface, or a component on another grid),
is regridded from the field of the same origin and name on the interfaces' grid. A vector's two boundaries are then
turned to the component's directions.
"""
function compute_boundaries!(model, ::Val{name}) where name
    boundaries = model.exchanger.boundaries[name]
    regridders = model.exchanger.regridders
    regridder  = regridders[name]
    compute!(boundaries)

    # On the interfaces' own grid, the boundaries are the interfaces' and the values' fields themselves.
    if isnothing(regridder)
        return nothing
    end

    for (origin, dst) in pairs(boundaries)

        if haskey(interfaces(model), origin)
            src = interfaces(model)[origin].state
        elseif !haskey(model.exchanger.values, origin) # An absent interface or component: nothing reaches its fields
            continue
        elseif regridders[origin] === regridder # A component on the receiver's grid: its values are read in place
            continue
        else
            src = model.exchanger.values[origin]
        end

        for (field_name, field) in pairs(dst)
            if haskey(src, field_name)
                regrid!(field, regridder, src[field_name])
            end
        end

        # Rotate a vector on geographic coordinates
        for (x, y) in pairs(vector_pairs)
            if haskey(src, x) && haskey(dst, x) && !intrinsic_frame_is_extrinsic(dst[x].grid)
                grid = dst[x].grid
                launch!(architecture(grid), grid, surface_kernel_parameters(grid), _turn_vector!, dst[x], dst[y], grid)
            end
        end
    end

    return nothing
end

@kernel function _turn_vector!(u, v, grid)
    i, j   = @index(Global, NTuple)
    uᵢ, vᵢ = intrinsic_vector(i, j, 1, grid, u, v)
    @inbounds u[i, j, 1] = uᵢ
    @inbounds v[i, j, 1] = vᵢ
end
