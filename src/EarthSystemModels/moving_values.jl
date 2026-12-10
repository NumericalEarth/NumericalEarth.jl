#####
##### A component's values on the exchange grid
#####

# The `x` component of each horizontal vector names its `y` component.
const vector_pairs = (x_velocity               = :y_velocity, 
                      surface_layer_x_velocity = :surface_layer_y_velocity, 
                      x_momentum               = :y_momentum)

const cell_centers = (Center(), Center(), nothing)

@inline turned_component(i, j, k, grid, turn, u, v, n) = @inbounds turn(i, j, k, grid, u[i, j, k], v[i, j, k])[n]

"""
$(SIGNATURES)

The vector `(u, v)` at the cell centers of `grid`, turned lazily by `turn`: `extrinsic_vector` from the grid's directions
to geographic ones, `intrinsic_vector` back. Unturned on a grid whose directions are geographic.
"""
function turned(grid, turn, u, v)
    if intrinsic_frame_is_extrinsic(grid)
        return u, v
    else
        return (KernelFunctionOperation{Center, Center, Nothing}(turned_component, grid, turn, u, v, 1),
                KernelFunctionOperation{Center, Center, Nothing}(turned_component, grid, turn, u, v, 2))
    end
end

"""
$(SIGNATURES)

The values of a component's `state` on the exchange `grid`, with its numbers in the exchange grid's float type. With no
`interpolation_indices` (the component's grid is the exchange grid) its fields are read in place at cell centers.
Otherwise each field gets a field on the exchange grid, and `interpolation_state` holds each field with its source, a
vector's two fields with its two components in geographic directions; both are kept in the values. Vectors are in the
exchange grid's directions.
"""
function onto_exchange_grid(state, own_grid, grid, interpolation_indices)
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
            eastward, northward = turned(own_grid, extrinsic_vector, u, v)
            interpolation_state = merge(interpolation_state, (; x => ((exchanged[x], exchanged[y]), (eastward, northward))))
        end
    end

    if isnothing(interpolation_indices)
        return exchanged[keys(state)]
    else
        return merge(exchanged[keys(state)], (; interpolation_indices, interpolation_state))
    end
end

"""
$(SIGNATURES)

The `FractionalIndices` on `own_grid` of the center of every cell of the exchange `grid` where the couplings compute,
halos included.
"""
function fractional_indices(grid, own_grid)
    extended_interior       = horizontally_extended_interior_kernel_parameters(underlying_grid(grid))
    x_indices, y_indices, _ = contiguousrange(extended_interior)
    FT                      = eltype(own_grid)
    data                    = Array{FractionalIndices{FT, FT, Nothing}}(undef, length(x_indices), length(y_indices))
    indices                 = OffsetArray(on_architecture(architecture(grid), data), x_indices, y_indices)
    launch!(architecture(grid), grid, KernelParameters(x_indices, y_indices), _fractional_indices!, indices, grid, own_grid)
    return indices
end

@kernel function _fractional_indices!(indices, grid, own_grid)
    i, j = @index(Global, NTuple)
    λ    = ξnode(i, j, 1, grid, Center(), Center(), Center())
    φ    = ηnode(i, j, 1, grid, Center(), Center(), Center())
    @inbounds indices[i, j] = FractionalIndices((λ, φ, nothing), own_grid, Center(), Center(), nothing)
end

"""
$(SIGNATURES)

Fill each field on the exchange `grid` of a component's `values` from its source in `interpolation_state`, at the
`interpolation_indices`.
"""
function interpolate_values!(values, grid)
    interpolation_indices = values.interpolation_indices
    foreach_element(Tuple(values.interpolation_state)) do (value, source)
        interpolate_value!(value, source, interpolation_indices, grid)
    end
    return nothing
end

function interpolate_value!(value, source, interpolation_indices, grid)
    x_indices, y_indices, _ = contiguousrange(horizontally_extended_interior_kernel_parameters(underlying_grid(grid)))
    launch!(architecture(grid), grid, KernelParameters(x_indices, y_indices), _interpolate_value!, value, source, interpolation_indices)
    return nothing
end

# A vector: its two components, turned to the exchange grid's directions.
function interpolate_value!((u, v)::Tuple, (uₑ, vₑ)::Tuple, interpolation_indices, grid)
    x_indices, y_indices, _ = contiguousrange(horizontally_extended_interior_kernel_parameters(underlying_grid(grid)))
    launch!(architecture(grid), grid, KernelParameters(x_indices, y_indices), _interpolate_vector!, u, v, uₑ, vₑ, interpolation_indices, grid)
    return nothing
end

@inline function value_at_indices(source, (i, j)::Tuple{Int, Int})
    ψ = @inbounds source[max(i, 1), max(j, 1), 1]
    return ifelse(i > 0, ψ, zero(ψ))
end

@inline value_at_indices(source, indices::FractionalIndices) = interpolate(indices, source, cell_centers, nothing)

@kernel function _interpolate_value!(value, source, interpolation_indices)
    i, j = @index(Global, NTuple)
    @inbounds value[i, j, 1] = value_at_indices(source, interpolation_indices[i, j])
end

@kernel function _interpolate_vector!(u, v, uₑ, vₑ, interpolation_indices, grid)
    i, j    = @index(Global, NTuple)
    indices = @inbounds interpolation_indices[i, j]
    uᵢ, vᵢ  = intrinsic_vector(i, j, 1, grid, value_at_indices(uₑ, indices), value_at_indices(vₑ, indices))
    @inbounds u[i, j, 1] = uᵢ
    @inbounds v[i, j, 1] = vᵢ
end

#####
##### A receiver's boundaries, regridded from the exchange grid
#####

"""
$(SIGNATURES)

Fill each field of a receiver's `boundaries` from the exchange `grid`: its fluxes, weighted and summed there, regridded
onto the receiver's grid; a vector's two fields then turned to the receiver's directions.
"""
function regrid_boundaries!(boundaries, grid)
    regridder = boundaries.regridder
    foreach_element(Tuple(boundaries.regridding_state)) do (field, fluxes, weights)
        regrid_boundary!(field, fluxes, weights, regridder, grid)
    end
    return nothing
end

function regrid_boundary!(field, fluxes, weights, regridder, grid)
    launch!(architecture(grid), grid, :xy, _sum_fluxes!, regridder.src_temp, fluxes, weights, grid)
    regrid!(field, regridder, regridder.src_temp)
    return nothing
end

# A vector: its two components, turned to the receiver's directions.
function regrid_boundary!((x_field, y_field)::Tuple, (x_fluxes, y_fluxes), (x_weights, y_weights), regridder, grid)
    regrid_boundary!(x_field, x_fluxes, x_weights, regridder, grid)
    regrid_boundary!(y_field, y_fluxes, y_weights, regridder, grid)
    own_grid = x_field.grid
    if !intrinsic_frame_is_extrinsic(own_grid)
        x_indices, y_indices, _ = contiguousrange(horizontally_extended_interior_kernel_parameters(underlying_grid(own_grid)))
        launch!(architecture(own_grid), own_grid, KernelParameters(x_indices, y_indices), _turn_vector!, x_field, y_field, own_grid)
    end
    return nothing
end

@kernel function _sum_fluxes!(J, fluxes, weights, grid)
    i, j = @index(Global, NTuple)
    @inbounds J[i] = sum(getvalue(fluxes, i, j, 1, grid) .* getvalue(weights, i, j, 1, grid))
end

@kernel function _turn_vector!(u, v, grid)
    i, j   = @index(Global, NTuple)
    uᵢ, vᵢ = intrinsic_vector(i, j, 1, grid, u, v)
    @inbounds u[i, j, 1] = uᵢ
    @inbounds v[i, j, 1] = vᵢ
end
