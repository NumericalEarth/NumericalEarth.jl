"""
$(TYPEDEF)

A function of longitude, latitude, height and time, `func(λ, φ, z, t)`, that
`Oceananigans.Utils.getvalue` evaluates at the `(LX, LY, LZ)` node of index `(i, j, k)` and
at the time of the clock, `Time` or number it is given. Inputs that accept such a function
wrap it with [`space_time_function`](@ref) when they are built, so that `getvalue` does not
mistake it for a discrete `func(i, j, k, grid, args...)`.

$(TYPEDFIELDS)

```jldoctest
using NumericalEarth
using NumericalEarth.DataWrangling: space_time_function
using Oceananigans
using Oceananigans.Utils: getvalue

grid = LatitudeLongitudeGrid(size=(2, 2, 2), longitude=(0, 20), latitude=(0, 20), z=(-10, 0))
temperature = space_time_function((λ, φ, z, t) -> λ + φ + z + t)

getvalue(temperature, 2, 1, 1, grid, Clock(time=100))

# output

112.5
```
"""
struct SpaceTimeFunction{LX, LY, LZ, F}
    "function of `(λ, φ, z, t)`"
    func :: F
end

"""
$(TYPEDSIGNATURES)

Wrap `func`, a function of `(λ, φ, z, t)`, in a [`SpaceTimeFunction`](@ref) evaluated at
location `(LX, LY, LZ)`. Anything that is not a `Function` is returned unchanged.
"""
space_time_function(func::Function, LX=Center, LY=Center, LZ=Center) = SpaceTimeFunction{LX, LY, LZ, typeof(func)}(func)
space_time_function(a, args...) = a

@inline function Utils.getvalue(f::SpaceTimeFunction{LX, LY, LZ}, i, j, k, grid, clock, args...) where {LX, LY, LZ}
    λ, φ, z = _node(i, j, k, grid, LX(), LY(), LZ())
    return f.func(λ, φ, z, evaluation_time(clock))
end

@inline evaluation_time(clock) = clock.time
@inline evaluation_time(time::Time) = time.time
@inline evaluation_time(time::Number) = time

Adapt.adapt_structure(to, f::SpaceTimeFunction{LX, LY, LZ}) where {LX, LY, LZ} =
    space_time_function(Adapt.adapt(to, f.func), LX, LY, LZ)
