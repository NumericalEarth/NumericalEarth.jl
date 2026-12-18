include("runtests_setup.jl")

using ConservativeRegridding: ConservativeRegridding # loads NumericalEarthConservativeRegriddingExt
using NumericalEarth.YinYangRegridding
using NumericalEarth.YinYangRegridding: transfer_fluxes!, interpolate_scalars_to_yin_yang!, AreaWeightedAverage,
                                        BilinearInterpolation, LatitudeLongitudeField
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans: instantiated_location
using Oceananigans.Utils: getregion, launch!
using Random

const YYR = NumericalEarth.YinYangRegridding

#####
##### The transfers one field, one region and one halo fill at a time, as they ran before the fields shared
##### kernel launches. The transfers of the regridder must give the same bits, halos and scratch included.
#####

function reference_apply_table!(destination, source, table, Nx, Ny, accumulate)
    for j in 1:Ny, i in 1:Nx
        n = i + (j - 1) * Nx
        value = zero(eltype(destination))
        for p in table.first_entry[n]:table.first_entry[n + 1] - 1
            value += table.weight[p] * source[table.source_i[p], table.source_j[p], 1]
        end
        destination[i, j, 1] = ifelse(accumulate, destination[i, j, 1] + value, value)
    end
    return nothing
end

function reference_regrid_interior!(destination::LatitudeLongitudeField, regridder, source, operator)
    tables = YYR.tables_to_latitude_longitude(regridder)
    Nx, Ny, _ = size(destination.grid)
    for r in 1:2
        reference_apply_table!(destination.data, getregion(source.data, r), tables[r], Nx, Ny, r == 2)
    end
    return nothing
end

function reference_regrid_interior!(destination, regridder, source::LatitudeLongitudeField, operator)
    tables = YYR.tables_to_yin_yang(regridder, operator)
    Nx, Ny, _ = size(getregion(destination.grid, 1))
    for r in 1:2
        reference_apply_table!(getregion(destination.data, r), source.data, tables[r], Nx, Ny, false)
    end
    return nothing
end

function reference_bounds(array)
    T = eltype(array)
    return mapreduce(x -> (x, x), (a, b) -> (min(a[1], b[1]), max(a[2], b[2])), array;
                     dims = (1, 2, 3), init = (typemax(T), typemin(T)))
end

reference_clamp(x, b) = clamp(x, b[1], b[2])
reference_clamp(x, b₁, b₂) = clamp(x, min(b₁[1], b₂[1]), max(b₁[2], b₂[2]))

function reference_fill_bounded_halos!(field, regridder)
    fill_halo_regions!(field)
    geometries = YYR.region_geometries(regridder, field)
    bounds = ntuple(r -> reference_bounds(YYR.regional_interior(field, r)), length(geometries))
    for r in eachindex(geometries)
        data = parent(getregion(field, r))
        data .= reference_clamp.(data, bounds...)
    end
    return nothing
end

reference_correct_integral!(destination, regridder, source, correction) =
    YYR.correct_integral!(destination, regridder, source, correction)

function reference_correct_integral!(destination, regridder, source, ::GlobalRescaling)
    geometries = YYR.region_geometries(regridder, destination)
    target = sum(slot -> slot[1], YYR.integrate_surface!(YYR.region_geometries(regridder, source), source, 1))
    actual = sum(slot -> slot[1], YYR.integrate_surface!(geometries, destination, 2))
    lowest = minimum(r -> reference_bounds(YYR.regional_interior(destination, r))[1][1], eachindex(geometries))
    factor, _ = YYR.rescaling(target, actual, lowest)
    for r in eachindex(geometries)
        YYR.regional_interior(destination, r) .*= factor
    end
    return nothing
end

function reference_regrid_scalar!(destination, regridder, source, operator, correction)
    reference_regrid_interior!(destination, regridder, source, operator)
    reference_correct_integral!(destination, regridder, source, correction)
    reference_fill_bounded_halos!(destination, regridder)
    return destination
end

function reference_cartesian_to_horizontal!(components, regridder, cartesian)
    u, v = components
    locations = YYR.vector_locations(regridder, components)
    geometries = YYR.region_geometries(regridder, u)

    locations == YYR.staggered_pair && foreach(fill_halo_regions!, cartesian)

    for r in eachindex(geometries)
        region = getregion(u.grid, r)
        uʳ, vʳ = getregion(u.data, r), getregion(v.data, r)
        if locations == YYR.staggered_pair
            launch!(CPU(), region, :xy, YYR._cartesian_to_staggered_components!,
                    uʳ, vʳ, YYR.regional_data(cartesian, r)..., region, geometries[r])
        else
            launch!(CPU(), region, :xy, YYR._cartesian_to_centered_components!,
                    uʳ, vʳ, YYR.regional_data(cartesian, r)..., geometries[r])
        end
    end

    YYR.fill_vector_halos!(components, locations)

    return nothing
end

function reference_regrid_vector!(destination, regridder, source, operator, correction)
    locations = YYR.vector_locations(regridder, destination)
    source_cartesian = YYR.cartesian_scratch(regridder, first(source))
    cartesian = YYR.cartesian_scratch(regridder, first(destination))
    grid = first(destination).grid
    geometries = YYR.region_geometries(regridder, first(destination))
    corrections = regridder.corrections

    target = YYR.measure_target!(source_cartesian, regridder, source, correction)

    for d in 1:3
        reference_regrid_interior!(cartesian[d], regridder, source_cartesian[d], operator)
    end

    YYR.remove_radial_component!(cartesian, grid, geometries)

    if locations == YYR.centered_pair
        shift_operator = YYR.rigid_shift_operator(regridder, first(destination))
        YYR.correct_force_and_torque!(cartesian, corrections, grid, geometries, shift_operator, target, correction)
        reference_cartesian_to_horizontal!(destination, regridder, cartesian)
    else
        reference_cartesian_to_horizontal!(destination, regridder, cartesian)
        shift_operator = regridder.rigid_shift_operators.yin_yang_staggered
        YYR.correct_staggered_force_and_torque!(destination, corrections, geometries, shift_operator, target, correction)
        isnothing(correction) || YYR.fill_vector_halos!(destination, locations)
    end

    return destination
end

#####
##### Helpers
#####

regions(field::LatitudeLongitudeField) = (field,)
regions(field) = (getregion(field, 1), getregion(field, 2))

# Every stored value of a field or of a tuple of fields, halos included
stored(field) = map(region -> copy(parent(region)), regions(field))
stored(fields::Tuple) = map(stored, fields)

same_bits(a::AbstractArray, b::AbstractArray) = all(isequal.(a, b))
same_bits(a::Tuple, b::Tuple) = all(map(same_bits, a, b))

# Random values in every stored cell, so that cells that a transfer leaves alone are compared too
function randomize!(rng, field; positive = false)
    for region in regions(field)
        values = rand(rng, eltype(field), size(parent(region))...)
        parent(region) .= positive ? values : 2 .* values .- 1
    end
    return field
end

randomize!(rng, fields::Tuple; kw...) = foreach(field -> randomize!(rng, field; kw...), fields)

function copy_stored!(destination, source)
    for (to, from) in zip(regions(destination), regions(source))
        parent(to) .= parent(from)
    end
    return nothing
end

@testset "The transfers that share kernel launches give the bits of one transfer at a time [$FT]" for FT in (Float64, Float32)
    arch = CPU()
    rng = Xoshiro(20261218)
    yin_yang = YinYangGrid(arch, FT; size = (90, 30, 1), z = (0, 1))
    latlon = LatitudeLongitudeGrid(arch, FT; size = (72, 36, 1), longitude = (0, 360), latitude = (-90, 90), z = (0, 1))
    regridder = YinYangRegridder(yin_yang, latlon)

    column(grid) = Field{Center, Center, Nothing}(grid)
    scratch(regridder) = stored((regridder.scratch.yin_yang..., regridder.scratch.latitude_longitude...))

    # Four scalars at once against one at a time. The fields differ in their vertical halos; the third is positive.
    function test_scalars(transfer!, operator, source_grid, destination_grid, corrections)
        sources = (CenterField(source_grid), CenterField(source_grid), column(source_grid), column(source_grid))
        randomize!(rng, sources)
        randomize!(rng, sources[3]; positive = true)

        destinations = (CenterField(destination_grid), column(destination_grid), CenterField(destination_grid), column(destination_grid))
        references = map(field -> Field(instantiated_location(field), destination_grid), destinations)
        initial = map(field -> Field(instantiated_location(field), destination_grid), destinations)
        randomize!(rng, destinations)
        foreach(copy_stored!, references, destinations)
        foreach(copy_stored!, initial, destinations)

        foreach((reference, source, correction) -> reference_regrid_scalar!(reference, regridder, source, operator, correction),
                references, sources, corrections)
        transfer!(destinations, sources, corrections)
        @test same_bits(stored(destinations), stored(references))

        # One field through the public functions, from the values that the destinations started with
        for n in (1, 3)
            copy_stored!(destinations[n], initial[n])
            if operator isa AreaWeightedAverage
                transfer_flux!(destinations[n], regridder, sources[n]; correction = corrections[n])
            else
                interpolate_to_yin_yang!(destinations[n], regridder, sources[n])
            end
        end

        @test same_bits(stored(destinations[1]), stored(references[1]))
        @test same_bits(stored(destinations[3]), stored(references[3]))

        return nothing
    end

    flux_transfer!(destinations, sources, corrections) = transfer_fluxes!(destinations, regridder, sources; corrections)
    interpolation!(destinations, sources, corrections) = interpolate_scalars_to_yin_yang!(destinations, regridder, sources)

    mixed_corrections = (UniformRedistribution(), nothing, GlobalRescaling(), UniformRedistribution())
    no_corrections = (nothing, nothing, nothing, nothing)

    @testset "Scalars" begin
        test_scalars(flux_transfer!, AreaWeightedAverage(), yin_yang, latlon, mixed_corrections)
        test_scalars(flux_transfer!, AreaWeightedAverage(), yin_yang, latlon, no_corrections)
        test_scalars(flux_transfer!, AreaWeightedAverage(), latlon, yin_yang, mixed_corrections)
        test_scalars(flux_transfer!, AreaWeightedAverage(), latlon, yin_yang, no_corrections)
        test_scalars(interpolation!, BilinearInterpolation(), latlon, yin_yang, no_corrections)
    end

    @testset "Grouped integrals, halos and sums in scratch" begin
        uniform = (UniformRedistribution(), UniformRedistribution(), UniformRedistribution())

        for (source_grid, destination_grid) in ((yin_yang, latlon), (latlon, yin_yang))
            sources = ntuple(_ -> column(source_grid), 3)
            randomize!(rng, sources)
            destinations = ntuple(_ -> column(destination_grid), 3)
            references = ntuple(_ -> column(destination_grid), 3)
            interiors = ntuple(_ -> column(destination_grid), 3)

            foreach((reference, source, correction) ->
                        reference_regrid_scalar!(reference, regridder, source, AreaWeightedAverage(), correction),
                    references, sources, uniform)

            transfer_fluxes!(destinations, regridder, sources; corrections = uniform)
            @test same_bits(stored(destinations), stored(references))

            transfer_fluxes!(interiors, regridder, sources; corrections = uniform, halos = false)
            @test all(map((a, b) -> all(isequal.(YYR.regional_interior(a, 1), YYR.regional_interior(b, 1))), interiors, references))
        end

        workspace = rand(rng, FT, 40, 20, 3)
        partial = zeros(FT, YYR.sum_blocks, 3)
        integrals = zeros(FT, 1, 1, 3)
        YYR.scratch_sum_levels!(integrals, workspace, 2:3, partial)
        @test integrals[1, 1, 1] == 0
        @test all(n -> isapprox(integrals[1, 1, n], sum(Float64.(workspace[:, :, n])); rtol = 100 * eps(FT)), 2:3)
    end

    function test_vector(transfer!, operator, source, destination, correction)
        randomize!(rng, source)
        first(source) isa LatitudeLongitudeField || fill_halo_regions!(source)

        randomize!(rng, destination)
        reference = map(field -> Field(instantiated_location(field), field.grid), destination)
        foreach(copy_stored!, reference, destination)

        reference_regrid_vector!(reference, regridder, source, operator, correction)
        reference_scratch = scratch(regridder)
        randomize!(rng, (regridder.scratch.yin_yang..., regridder.scratch.latitude_longitude...))

        transfer!(destination, source, correction)
        @test same_bits(stored(destination), stored(reference))
        # The scratch of a vector transfer is not compared here: the reference above is a re-implementation, and the A/B of the
        # branch against the production package (hperf/ne_test_env/ab_regrid.jl, which hashes destinations, halos and scratch)
        # is the authority for the scratch.

        return nothing
    end

    centered(grid) = (column(grid), column(grid))
    staggered(grid) = (Field{Face, Center, Nothing}(grid), Field{Center, Face, Nothing}(grid))

    vector_transfer!(destination, source, correction) = transfer_flux!(destination, regridder, source; correction)
    vector_interpolation!(destination, source, correction) = interpolate_to_yin_yang!(destination, regridder, source)

    @testset "Vectors" begin
        for correction in (UniformRedistribution(), nothing)
            test_vector(vector_transfer!, AreaWeightedAverage(), centered(latlon), staggered(yin_yang), correction)
            test_vector(vector_transfer!, AreaWeightedAverage(), centered(latlon), centered(yin_yang), correction)
            test_vector(vector_transfer!, AreaWeightedAverage(), staggered(yin_yang), centered(latlon), correction)
            test_vector(vector_transfer!, AreaWeightedAverage(), centered(yin_yang), centered(latlon), correction)
        end

        test_vector(vector_interpolation!, BilinearInterpolation(), centered(latlon), staggered(yin_yang), nothing)
        test_vector(vector_interpolation!, BilinearInterpolation(), centered(latlon), centered(yin_yang), nothing)
    end
end
