include("runtests_setup.jl")

using NumericalEarth.DataWrangling: class_fractions, valid_area_mean!

# Class maps on a projected grid in metres, for example a polar stereographic surface-type mask.

@testset "Class fractions and valid-area means on projected grids on $arch" for arch in test_architectures
    Δ = 500
    source_grid = RectilinearGrid(arch; size = (8, 6), x = (0, 8Δ), y = (0, 6Δ), topology = (Bounded, Bounded, Flat))
    classes = Field{Center, Center, Nothing}(source_grid)
    codes = [ifelse(i ≤ 3, 2, 3) for i in 1:8, j in 1:6]
    codes[:, 6] .= 0
    set!(classes, codes)

    # Each target cell covers two by two source cells.
    target_grid = RectilinearGrid(arch; size = (4, 3), x = (0, 8Δ), y = (0, 6Δ), topology = (Bounded, Bounded, Flat))
    grounded, floating = map(f -> Array(interior(f, :, :, 1)), class_fractions(target_grid, classes, (2, 3)))
    @test grounded[:, 1] ≈ [1, 1/2, 0, 0]
    @test floating[:, 1] ≈ [0, 1/2, 1, 1]
    @test grounded[:, 3] .+ floating[:, 3] ≈ fill(1/2, 4)

    # A three-dimensional target takes the fractions in each of its columns.
    column_grid = RectilinearGrid(arch; size = (4, 3, 2), x = (0, 8Δ), y = (0, 6Δ), z = (-1, 0), topology = (Bounded, Bounded, Bounded))
    grounded_column = Array(interior(first(class_fractions(column_grid, classes, (2,))), :, :, 1))
    @test grounded_column ≈ grounded

    source = Field{Center, Center, Nothing}(source_grid)
    set!(source, [ifelse(j == 6, NaN, Float64(i)) for i in 1:8, j in 1:6])
    mean_x = Array(interior(valid_area_mean!(Field{Center, Center, Nothing}(target_grid), source), :, :, 1))
    @test mean_x[:, 1] ≈ [1.5, 3.5, 5.5, 7.5]
    @test mean_x[:, 3] ≈ [1.5, 3.5, 5.5, 7.5]
end
