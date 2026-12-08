include("runtests_setup.jl")

using NumericalEarth.DataWrangling: dataset_variable_name, conversion_units, convert_units,
                                    default_inpainting, is_three_dimensional, metadata_filename
using NumericalEarth.DataWrangling.RACMO: MonthlyTotal
using NCDatasets: NCDataset, defDim, defVar

rlon = range(-32.75, 32.5, length = 262)
rlat = range(-30, 29.75, length = 240)
Ntime = 3

# Linear in the rotated coordinates, so bilinear interpolation recovers it exactly.
synthetic_value(rλ, rφ, n) = rλ + 2rφ + n

function write_synthetic_racmo(dir, name)
    path = joinpath(dir, metadata_filename(RACMOAntarcticaMonthly(), name, nothing, nothing))
    variable = NumericalEarth.DataWrangling.RACMO.RACMO_variable_names[name]
    NCDataset(path, "c") do ds
        defDim(ds, "rlon", length(rlon))
        defDim(ds, "rlat", length(rlat))
        defDim(ds, "height", 1)
        defDim(ds, "time", Ntime)
        defVar(ds, "rlon", collect(rlon), ("rlon",))
        defVar(ds, "rlat", collect(rlat), ("rlat",))
        data = [Float32(synthetic_value(rλ, rφ, n)) for rλ in rlon, rφ in rlat, _ in 1:1, n in 1:Ntime]
        defVar(ds, variable, data, ("rlon", "rlat", "height", "time"); fillvalue = -9999f0)
    end
    return path
end

# Cell centers and their geographic coordinates, as stored in the RACMO2.3p2 files.
reference_cells = ((rλ = -22.75, rφ = 20.0,   λ = -36.73515703367664, φ = -60.0642387332823),
                   (rλ = 24.75,  rφ = -23.75, λ = 146.42436319343722, φ = -56.225695593644204))

# Forward Antarctic polar stereographic projection (EPSG:3031).
function polar_stereographic_xy(λ, φ)
    a, ε, φᶜ = 6378137.0, 0.0818191908426, deg2rad(71.0)
    t(φ) = tan(π/4 - φ/2) / ((1 - ε * sin(φ)) / (1 + ε * sin(φ)))^(ε/2)
    mᶜ = cos(φᶜ) / sqrt(1 - ε^2 * sin(φᶜ)^2)
    ρ = a * mᶜ * t(-deg2rad(φ)) / t(φᶜ)
    return ρ * sind(λ), ρ * cosd(λ)
end

dir = mktempdir()
write_synthetic_racmo(dir, :surface_mass_balance)
write_synthetic_racmo(dir, :temperature)

@testset "RACMOAntarcticaMonthly metadata" begin
    dataset = RACMOAntarcticaMonthly()
    metadatum = Metadatum(:surface_mass_balance; dataset, date = DateTime(1979, 2, 1), dir)

    @test size(metadatum) == (262, 240, 1, 1)
    @test dataset_variable_name(metadatum) == "smb"
    @test !is_three_dimensional(metadatum)
    @test isnothing(default_inpainting(metadatum))
    @test conversion_units(metadatum) == MonthlyTotal(28 * 86400)
    @test convert_units(86400f0, MonthlyTotal(86400)) == 1
    @test isnothing(conversion_units(Metadatum(:temperature; dataset, date = DateTime(1979, 2, 1), dir)))

    metadata = Metadata(:surface_mass_balance; dataset, start_date = DateTime(1995, 1, 1), end_date = DateTime(2014, 12, 1))
    @test length(metadata) == 240
end

for arch in test_architectures
    @testset "RACMOAntarcticaMonthly native fields on $arch" begin
        dataset = RACMOAntarcticaMonthly()
        expected = [synthetic_value(rλ, rφ, 2) for rλ in rlon, rφ in rlat]

        temperature = Field(Metadatum(:temperature; dataset, date = DateTime(1979, 2, 1), dir), arch)
        @test Array(interior(temperature))[:, :, 1] ≈ expected

        smb = Field(Metadatum(:surface_mass_balance; dataset, date = DateTime(1979, 2, 1), dir), arch)
        @test Array(interior(smb))[:, :, 1] ≈ expected ./ (28 * 86400)
    end

    @testset "RACMOAntarcticaMonthly regridding on $arch" begin
        dataset = RACMOAntarcticaMonthly()
        metadatum = Metadatum(:temperature; dataset, date = DateTime(1979, 3, 1), dir)

        for cell in reference_cells
            expected = synthetic_value(cell.rλ, cell.rφ, 3)

            grid = LatitudeLongitudeGrid(arch; size = (1, 1), longitude = cell.λ .+ (-0.01, 0.01),
                                         latitude = cell.φ .+ (-0.01, 0.01), halo = (1, 1), topology = (Bounded, Bounded, Flat))
            @test Array(interior(Field(metadatum, grid)))[1, 1, 1] ≈ expected atol = 1e-3

            x, y = polar_stereographic_xy(cell.λ, cell.φ)
            grid = RectilinearGrid(arch; size = (1, 1), x = x .+ (-100, 100), y = y .+ (-100, 100), halo = (1, 1),
                                   topology = (Bounded, Bounded, Flat))
            @test Array(interior(Field(metadatum, grid)))[1, 1, 1] ≈ expected atol = 1e-3
        end

        # The South Pole is at the rotated origin.
        grid = RectilinearGrid(arch; size = (1, 1), x = (-100, 100), y = (-100, 100), halo = (1, 1),
                               topology = (Bounded, Bounded, Flat))
        @test Array(interior(Field(metadatum, grid)))[1, 1, 1] ≈ synthetic_value(0, 0, 3) atol = 1e-3

        grid = RectilinearGrid(arch; size = (60, 60), x = (-3e6, 3e6), y = (-3e6, 3e6), topology = (Bounded, Bounded, Flat))
        smb = CenterField(grid)
        set!(smb, Metadatum(:surface_mass_balance; dataset, date = DateTime(1979, 1, 1), dir))
        values = Array(interior(smb))
        @test all(isfinite, values)
        @test all(abs.(values) .< 100 / (31 * 86400))

        # Outside the domain, the nearest edge: due north of the rotated domain's top edge at rlon = 0.
        grid = LatitudeLongitudeGrid(arch; size = (1, 1), longitude = (9.99, 10.01), latitude = (-20.01, -19.99),
                                     halo = (1, 1), topology = (Bounded, Bounded, Flat))
        @test Array(interior(Field(metadatum, grid)))[1, 1, 1] ≈ synthetic_value(0, last(rlat), 3) atol = 1e-3
    end
end
