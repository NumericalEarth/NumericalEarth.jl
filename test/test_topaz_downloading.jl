include("runtests_setup.jl")
include("download_utils.jl")

using CopernicusMarine

using Dates: DateTime
using NumericalEarth.DataWrangling: BoundingBox, is_three_dimensional, z_interfaces, metadata_path, dataset_variable_name
using NumericalEarth.DataWrangling.TOPAZ: TOPAZ, TOPAZ4bDaily, TOPAZ4bMonthly, TOPAZECOSMOMonthly
using Oceananigans.Fields: location

fram_strait = BoundingBox(longitude=(0, 2), latitude=(78, 79))

@testset "TOPAZ and ECOSMO CopernicusMarine fetch padding" begin
    CMExt = Base.get_extension(NumericalEarth, :NumericalEarthCopernicusMarineExt)

    for (dataset, Δ) in ((TOPAZ4bDaily(), 1/8), (TOPAZ4bMonthly(), 1/8), (TOPAZECOSMOMonthly(), 1/4))
        lon = CMExt.longitude_bounds_kw(fram_strait, dataset)
        lat = CMExt.latitude_bounds_kw(fram_strait, dataset)
        @test lon.minimum_longitude ≈ 0 - 2Δ
        @test lon.maximum_longitude ≈ 2 + 2Δ
        @test lat.minimum_latitude  ≈ 78 - 2Δ
        @test lat.maximum_latitude  ≈ 79 + 2Δ
    end
end

@testset "TOPAZ and ECOSMO depth interfaces" begin
    @test TOPAZ.depth_interfaces([0.0, 2.0, 6.0]) == [0.0, 1.0, 4.0, 8.0]
    @test TOPAZ.depth_interfaces([1000.0]) == [0.0, 2000.0]
    @test TOPAZ.depth_interfaces([0.0]) == [0.0, 1.0]
end

@testset "TOPAZ and ECOSMO native cells are centred on the file's points" begin
    date = DateTime(2010, 1, 1)
    for (dataset, variable) in ((TOPAZ4bDaily(), :temperature), (TOPAZ4bMonthly(), :salinity), (TOPAZECOSMOMonthly(), :nitrate))
        md = Metadatum(variable; dataset, date, region=fram_strait)
        download(md)
        @test isfile(metadata_path(md))

        field = Field(md; inpainting=nothing)
        grid = field.grid

        λf, φf, depth, data = NumericalEarth.DataWrangling.NCDatasets.Dataset(metadata_path(md)) do ds
            Float64.(ds["longitude"][:]), Float64.(ds["latitude"][:]), Float64.(ds["depth"][:]),
            Float64.(coalesce.(ds[dataset_variable_name(md)][:, :, :, 1], NaN))
        end

        # The shallowest level is at the surface, which bounds the top cell
        @test first(depth) == 0
        @test last(z_interfaces(md)) == 0

        λn = Array(λnodes(grid, Center()))
        φn = Array(φnodes(grid, Center()))
        file_i = [findfirst(λ -> abs(mod(λ - λᵢ + 180, 360) - 180) < 1e-4, λf) for λᵢ in λn]
        file_j = [findfirst(φ -> abs(φ - φⱼ) < 1e-4, φf) for φⱼ in φn]
        @test all(!isnothing, file_i)
        @test all(!isnothing, file_j)

        Nz = size(grid, 3)
        @test Nz == length(depth)
        native = Array(interior(field))
        same = [isnan(data[file_i[i], file_j[j], k]) ? isnan(native[i, j, Nz+1-k]) :
                                                       native[i, j, Nz+1-k] ≈ data[file_i[i], file_j[j], k]
                for i in eachindex(λn), j in eachindex(φn), k in (1, Nz ÷ 2)]
        @test all(same)
    end
end

@testset "Set TOPAZ and ECOSMO fields onto an Arctic grid" begin
    date = DateTime(2010, 1, 1)
    for arch in test_architectures
        target_grid = LatitudeLongitudeGrid(arch;
                                            size = (4, 4, 3),
                                            longitude = (0.5, 1.5),
                                            latitude = (78.25, 78.75),
                                            z = (-500, 0))

        for (dataset, variable) in ((TOPAZ4bDaily(), :temperature),
                                    (TOPAZ4bDaily(), :u_velocity),
                                    (TOPAZECOSMOMonthly(), :nitrate))
            md = Metadatum(variable; dataset, date, region=fram_strait)
            target = CenterField(target_grid)
            set!(target, md)
            @test all(isfinite, Array(interior(target)))
        end

        md = Metadatum(:free_surface; dataset=TOPAZ4bDaily(), date, region=fram_strait)
        @test !is_three_dimensional(md)
        @test location(md) === (Center, Center, Nothing)
        @test z_interfaces(md) === (-1.0, 0.0)

        η = CenterField(target_grid)
        set!(η, md; inpainting=nothing)
        @test all(isfinite, Array(interior(η)))
    end
end
