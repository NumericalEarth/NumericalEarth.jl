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
    intrinsic_frame_is_extrinsic(grid) && return u, v
    return (KernelFunctionOperation{Center, Center, Nothing}(turned_component, grid, turn, u, v, 1),
            KernelFunctionOperation{Center, Center, Nothing}(turned_component, grid, turn, u, v, 2))
end

"""
$(SIGNATURES)

The values of a component's `state` on the exchange `grid`, with its numbers in the exchange grid's float type. With no
`regridder` (the component's grid is the exchange grid) its fields are read in place at cell centers. Otherwise each
field is moved by `regridder` into a field on the exchange grid: a participant moves all its fields (zero outside its
grid), a provider those with a location; vectors move in geographic directions and are turned to the exchange grid's.
"""
function onto_exchange_grid(state, own_grid, grid, regridder, participant)
    paired    = Tuple(name for (x, y) in pairs(vector_pairs) if haskey(state, x) && haskey(state, y) for name in (x, y))
    exchanged = NamedTuple()

    for name in keys(state)
        value = state[name]

        if value isa Number
            exchanged = merge(exchanged, (; name => convert(eltype(grid), value)))

        elseif !(value isa AbstractField) || value isa ZeroField
            exchanged = merge(exchanged, (; name => value))

        elseif isnothing(regridder)
            exchanged = merge(exchanged, (; name => interpolate_operation(cell_centers, value)))

        elseif value isa AbstractField{Nothing, Nothing, Nothing}
            if participant
                source = Field{Center, Center, Nothing}(own_grid)
                fill!(source, value[1, 1, 1])
                exchanged = merge(exchanged, (; name => RegriddedOperation(Field(cell_centers, grid), regridder, source)))
            else
                exchanged = merge(exchanged, (; name => value))
            end

        elseif !(name in paired)
            source    = Field(interpolate_operation(cell_centers, value))
            exchanged = merge(exchanged, (; name => RegriddedOperation(Field(cell_centers, grid), regridder, source)))
        end
    end

    for (x, y) in pairs(vector_pairs)
        if x in paired && !isnothing(regridder)
            u, v                = interpolate_operation(cell_centers, state[x]), interpolate_operation(cell_centers, state[y])
            eastward, northward = turned(own_grid, extrinsic_vector, u, v)
            moved_eastward      = RegriddedOperation(Field(cell_centers, grid), regridder, Field(eastward))
            moved_northward     = RegriddedOperation(Field(cell_centers, grid), regridder, Field(northward))
            grid_x, grid_y      = turned(grid, intrinsic_vector, moved_eastward, moved_northward)
            exchanged           = merge(exchanged, (; x => grid_x, y => grid_y))
        end
    end

    return exchanged[keys(state)]
end
