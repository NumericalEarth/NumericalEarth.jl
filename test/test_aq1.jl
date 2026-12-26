include("runtests_setup.jl")

using NumericalEarth.DataWrangling: x_interfaces, y_interfaces, dataset_variable_name, validate_dataset_coverage,
                                    default_inpainting, is_three_dimensional, native_grid, projected_window,
                                    projected_window_centers
using NumericalEarth.DataWrangling.Aq1: Aq1Antarctica_url, window_to_netcdf
using Oceananigans.Grids: xnodes, ynodes, topology, Bounded, Flat
using NCDatasets: NCDataset, defDim, defVar

# A synthetic file on the real 20 km lattice stands in for the Aq1 file; it carries the real file name,
# so the cached download finds it.

dataset = Aq1Antarctica()
x₁, x₂ = x_interfaces(dataset)
Δ = (x₂ - x₁) / 280

linear_heat_flux(x, y) = 0.06 + 1e-8 * x - 2e-8 * y

function write_synthetic_aq1(path; spacing = Δ)
    X = Float32[-2.8e6 + (i - 1) * spacing for i in 1:280]
    Y = X
    Q = [linear_heat_flux(x, y) for x in X, y in Y]
    Q[141, 101] = NaN
    NCDataset(path, "c") do ds
        defDim(ds, "X", 280)
        defDim(ds, "Y", 280)
        defVar(ds, "X", X, ("X",))
        defVar(ds, "Y", Y, ("Y",))
        defVar(ds, "Q", Q, ("X", "Y"))
        defVar(ds, "U", fill(0.01, 280, 280), ("X", "Y"))
    end
    return path
end

region = ProjectedBoundingBox(x = (-1e5, 2e5), y = (-8e5, -5e5))

@testset "Aq1Antarctica metadata interfaces" begin
    metadatum = Metadatum(:geothermal_heat_flux; dataset, region)
    @test dataset_variable_name(metadatum) == "Q"
    @test dataset_variable_name(Metadatum(:geothermal_heat_flux_error; dataset, region)) == "U"
    @test !is_three_dimensional(metadatum)
    @test isnothing(default_inpainting(metadatum))

    @test_throws ErrorException validate_dataset_coverage(nothing, Metadatum(:geothermal_heat_flux; dataset))
    outside = ProjectedBoundingBox(x = (4e6, 4.1e6), y = (0, 1e5))
    @test_throws ErrorException validate_dataset_coverage(nothing, Metadatum(:geothermal_heat_flux; dataset, region = outside))
end

@testset "Aq1Antarctica window matches the native grid" begin
    grid = native_grid(Metadatum(:geothermal_heat_flux; dataset, region))
    x, y = projected_window_centers(dataset, projected_window(dataset, region))

    @test topology(grid) == (Bounded, Bounded, Flat)
    @test xnodes(grid, Center()) ≈ x
    @test ynodes(grid, Center()) ≈ y
    @test first(x) ≤ -1e5 && last(x) ≥ 2e5
    @test first(y) ≤ -8e5 && last(y) ≥ -5e5
end

@testset "Aq1Antarctica rejects a source off the lattice" begin
    dir = mktempdir()
    source = write_synthetic_aq1(joinpath(dir, "coarse_source.nc"); spacing = 2Δ)
    @test_throws ErrorException window_to_netcdf(source, joinpath(dir, "coarse.nc"), :geothermal_heat_flux, dataset, region)
end

@testset "Aq1Antarctica native and regridded fields on $arch" for arch in test_architectures
    dir = mktempdir()
    write_synthetic_aq1(joinpath(dir, basename(Aq1Antarctica_url)))

    native = Field(Metadatum(:geothermal_heat_flux; dataset, region, dir), arch)
    x = xnodes(native.grid, Center())
    y = ynodes(native.grid, Center())
    values = Array(interior(native, :, :, 1))
    expected = Float32[linear_heat_flux(xᵢ, yⱼ) for xᵢ in x, yⱼ in y]

    # Only the fill cell, the 141st column and 101st row of the lattice, is NaN.
    missing_cells = findall(isnan, values)
    @test length(missing_cells) == 1
    @test x[missing_cells[1][1]] ≈ -2.8e6 + 140Δ atol = 1
    @test y[missing_cells[1][2]] ≈ -2.8e6 + 100Δ atol = 1
    @test all(isapprox.(values[isfinite.(values)], expected[isfinite.(values)]; rtol = 1e-5))

    error = Array(interior(Field(Metadatum(:geothermal_heat_flux_error; dataset, region, dir), arch), :, :, 1))
    @test all(error .≈ 0.01f0)

    target_grid = RectilinearGrid(arch; size = (8, 6), x = (-5e4, 1e5), y = (-7.5e5, -6e5),
                                  topology = (Bounded, Bounded, Flat))
    regridded = Field(Metadatum(:geothermal_heat_flux_error; dataset, region, dir), target_grid)
    @test all(Array(interior(regridded, :, :, 1)) .≈ 0.01f0)
end
