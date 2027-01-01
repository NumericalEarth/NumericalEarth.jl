# A temporary monkey patch for the Reactant tests, standing in for an upstream fix that has not landed.
# It names what retires it: when that lands, delete this file and rerun the tests on a GPU.

using Reactant: Reactant
using Oceananigans: Oceananigans
using Oceananigans.Grids: Face, Center, λnodes, φnodes, hack_cosd, OffsetArrays
using Oceananigans.Architectures: ReactantState

# The Reactant extension builds a lat-lon grid on the CPU and moves every coordinate array to the
# device. The plural node accessors are host conveniences built on views of those arrays: `xnodes`
# broadcasts `R deg2rad(λ') cos(φ)` and `ynodes` `R deg2rad(φ)`, element by element on the host, which the
# GPU refuses ("Scalar indexing is disallowed", e.g. Oceananigans's `Relaxation` checking its target's
# extent while a nested model is built). Here they work from host copies of the node arrays, one transfer
# each; traced arrays are left alone, so inside a program the broadcast traces.
# Retire when: OceananigansReactantExt's host coordinates (CliMA/Oceananigans.jl#6435) also cover the
# `StaticStridesOffsetArray` that a grid of Oceananigans 0.119 holds its coordinates in; as of 0.119.0 they
# cover a plain `OffsetArray` only, so the accessors still index the device arrays.
if !(@isdefined ReactantLatLonGrid)
    const ReactantLatLonGrid = Base.get_extension(Oceananigans, :OceananigansReactantExt).Grids.ReactantStateLatitudeLongitudeGrid
end

host_nodes(a) = a
host_nodes(a::Reactant.AbstractConcreteArray) = Array(a)
# Any offset wrapper (`OffsetArray`, Oceananigans's `StaticStridesOffsetArray`); the host copy is a plain `OffsetArray`
host_nodes(a::OffsetArrays.AbstractOffsetArray) = OffsetArrays.OffsetArray(host_nodes(parent(a)), OffsetArrays.offsets(a)...)
host_nodes(v::SubArray) = view(host_nodes(parent(v)), v.indices...)

function Oceananigans.Grids.xnodes(grid::ReactantLatLonGrid, ℓx::Union{Face, Center}, ℓy::Union{Face, Center}; with_halos = false)
    λ = host_nodes(λnodes(grid, ℓx; with_halos))'
    φ = host_nodes(φnodes(grid, ℓy; with_halos))
    R = grid.radius
    return @. R * deg2rad(λ) * hack_cosd(φ)
end

function Oceananigans.Grids.ynodes(grid::ReactantLatLonGrid, ℓy::Union{Face, Center}; with_halos = false)
    φ = host_nodes(φnodes(grid, ℓy; with_halos))
    R = grid.radius
    return @. R * deg2rad(φ)
end
