#####
##### Open lateral boundary conditions for a regional ocean, read from its boundary bands
#####

using Oceananigans.BoundaryConditions: BoundaryConditions, GravityWaveRadiationBoundaryCondition, NormalFlowBoundaryCondition,
                                       ValueBoundaryCondition
using Oceananigans.Operators: Δzᶠᶜᶜ, Δzᶜᶠᶜ

# The band's boundary row or column, clamped along the boundary to `along` for halo fills that reach past the band
struct BoundaryTimeSeries{Dim, S}
    series :: S
    index  :: Int
    along  :: NTuple{2, Int}
end

BoundaryTimeSeries{Dim}(series::S, index, along) where {Dim, S} = BoundaryTimeSeries{Dim, S}(series, index, along)

Adapt.adapt_structure(to, b::BoundaryTimeSeries{Dim}) where Dim =
    BoundaryTimeSeries{Dim}(adapt(to, b.series), b.index, b.along)

Oceananigans.Architectures.on_architecture(to, b::BoundaryTimeSeries{Dim}) where Dim =
    BoundaryTimeSeries{Dim}(on_architecture(to, b.series), b.index, b.along)

# Halo fills without a clock (e.g. during `set!`) evaluate the boundary at t = 0.
@inline boundary_time(clock) = Time(clock.time)
@inline boundary_time(::Nothing) = Time(0)

@inline band_value_at(dim, band, normal, along, k, t) = @inbounds band[horizontal_indices(dim, normal, along)..., k, t]

@inline BoundaryConditions.getbc(b::BoundaryTimeSeries{Dim}, s::Integer, k::Integer, grid::AbstractGrid,
                                 clock=nothing, args...) where Dim =
    band_value_at(Val(Dim), b.series, b.index, clamp(s, b.along...), k, boundary_time(clock))

@inline boundary_face_thickness(::Val{1}, face, s, k, grid) = Δzᶠᶜᶜ(face, s, k, grid)
@inline boundary_face_thickness(::Val{2}, face, s, k, grid) = Δzᶜᶠᶜ(s, face, k, grid)

# The wet depth of the child's column at boundary `face`, and the integral over it of the boundary-normal velocity `series`
@inline function wet_column_integral(dim, series, face, cell, s, sᵇ, grid, t)
    H = zero(grid)
    U = zero(grid)
    for k in 1:size(grid, 3)
        inactive = inactive_cell(horizontal_indices(dim, cell, s)..., k, grid)
        Δ = ifelse(inactive, zero(grid), boundary_face_thickness(dim, face, s, k, grid))
        H += Δ
        U += Δ * band_value_at(dim, series, face, sᵇ, k, t)
    end
    return U, H
end

# The exterior transport: the parent's depth mean times the child's wet depth, or the series summed over it.
@inline exterior_transport(dim, ::Nothing, U, H, face, sᵇ, t) = U
@inline exterior_transport(dim, depth_mean, U, H, face, sᵇ, t) = band_value_at(dim, depth_mean, face, sᵇ, 1, t) * H

# Flather's exterior state of one open side: the transport `ū H` with the parent's depth mean `ū`, or `Σₖ uₖ Δzₖ` over the
# child's wet column, and the parent's sea level plus the child's inverse-barometer response
@inline function flather_exterior(s, k, grid, clock, fields, p)
    t = boundary_time(clock)
    sᵇ = clamp(s, p.along...)
    Σ, H = wet_column_integral(p.dim, p.velocity, p.face, p.cell, s, sᵇ, grid, t)
    U = exterior_transport(p.dim, p.depth_mean, Σ, H, p.face, sᵇ, t)
    i, j = horizontal_indices(p.dim, p.cell, sᵇ)
    η = band_value_at(p.dim, p.sea_level, p.cell, sᵇ, 1, t) + @inbounds p.inverse_barometer[i, j, 1]
    return U, η
end

const velocity_locations = (u = (Face(), Center(), Center()), v = (Center(), Face(), Center()))
const tracer_location = (Center(), Center(), Center())
const free_surface_location = (Center(), Center(), nothing)

boundary_location(name) = name ∈ keys(velocity_locations) ? velocity_locations[name] :
                          name === :η ? free_surface_location : tracer_location

# The indices along `side` of `data`, at location `loc` on `grid`, that hold the parent
function along_bounds(grid, data, loc, side)
    dim = 3 - boundary_dimension(side)
    return parent_index_bounds(loc[dim], topology(grid, dim), size(grid, dim), axes(data, dim))
end

side_scheme(scheme, side) = scheme

side_scheme(schemes::NamedTuple, side) = schemes[side]

function ocean_open_boundary_conditions(grid, bands;
                                        depth_means,
                                        inverse_barometer,
                                        normal_velocity_scheme, tangential_velocity_scheme, tracer_scheme)

    sides = keys(bands)
    tracer_names = isempty(sides) ? () : filter(name -> name ∉ (:u, :v, :η), keys(first(bands)))

    function boundary_value(band, name, side)
        dim = boundary_dimension(side)
        loc = boundary_location(name)
        index = boundary_index(loc[dim], side, size(grid, dim))
        return BoundaryTimeSeries{dim}(band, index, along_bounds(grid, band.data, loc, side))
    end

    u_bcs = Pair{Symbol, Any}[]
    v_bcs = Pair{Symbol, Any}[]
    U_bcs = Pair{Symbol, Any}[]
    V_bcs = Pair{Symbol, Any}[]
    tracer_bcs = Dict(name => Pair{Symbol, Any}[] for name in tracer_names)

    for side in sides
        side_bands = bands[side]
        dim = boundary_dimension(side)
        N = size(grid, dim)
        normal, tangential = dim == 1 ? (:u, :v) : (:v, :u)
        normal_bcs, tangential_bcs, transport_bcs = dim == 1 ? (u_bcs, v_bcs, U_bcs) : (v_bcs, u_bcs, V_bcs)

        face = boundary_index(Face(), side, N)
        cell = boundary_index(Center(), side, N)
        depth_mean = depth_means[side]
        along = along_bounds(grid, side_bands[normal].data, boundary_location(normal), side)

        push!(normal_bcs, side => NormalFlowBoundaryCondition(boundary_value(side_bands[normal], normal, side);
                                                              scheme = side_scheme(normal_velocity_scheme, side)))
        push!(tangential_bcs, side => ValueBoundaryCondition(boundary_value(side_bands[tangential], tangential, side);
                                                             scheme = side_scheme(tangential_velocity_scheme, side)))

        # Flather is the only route by which the parent's η reaches the child: Chapman on η only radiates.
        exterior = (; dim = Val(dim), velocity = side_bands[normal], depth_mean, sea_level = side_bands.η,
                    inverse_barometer = something(inverse_barometer, ZeroField(eltype(grid))), face, cell, along)
        push!(transport_bcs, side => GravityWaveRadiationBoundaryCondition(flather_exterior; discrete_form = true,
                                                                           parameters = exterior))

        for name in tracer_names
            push!(tracer_bcs[name], side => ValueBoundaryCondition(boundary_value(side_bands[name], name, side); scheme = side_scheme(tracer_scheme, side)))
        end
    end

    velocity_bcs = (u = FieldBoundaryConditions(; u_bcs...),
                    v = FieldBoundaryConditions(; v_bcs...),
                    U = FieldBoundaryConditions(grid, (Face(), Center(), nothing); U_bcs...),
                    V = FieldBoundaryConditions(grid, (Center(), Face(), nothing); V_bcs...))

    tracer_conditions = NamedTuple(name => FieldBoundaryConditions(; tracer_bcs[name]...) for name in tracer_names)

    return merge(velocity_bcs, tracer_conditions)
end
