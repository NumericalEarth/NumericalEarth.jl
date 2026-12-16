include("runtests_setup.jl")
include("download_utils.jl")

using Oceananigans
using Oceananigans.Architectures: CPU
using Oceananigans.Grids: Sides, Closed
using Oceananigans.OrthogonalSphericalShellGrids: TripolarGrid, fold_topology
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using NCDatasets
using NumericalEarth
using NumericalEarth.Bathymetry: haversine
using NumericalEarth.DataWrangling: metadata_path
using NumericalEarth.DataWrangling.ORCA: default_south_rows_to_remove, periodic_overlap
using Statistics
using Test

# Pre-download ORCAOne and ORCATwo mesh_mask and bathymetry through the artifacts fallback so
# subsequent ORCAGrid(...) calls find the files locally even when Zenodo is down.
for dataset in (ORCAOne(), ORCATwo()), name in (:mesh_mask, :bottom_height)
    md = Metadatum(name; dataset)
    download_dataset_with_fallback(metadata_path(md); dataset_name="$(nameof(typeof(dataset))) $name") do
        download(md)
    end
end

@testset "ORCAOne Metadatum construction" begin
    bathy_meta = Metadatum(:bottom_height; dataset=ORCAOne())
    @test bathy_meta.name == :bottom_height
    @test bathy_meta.dataset isa ORCAOne

    mesh_meta = Metadatum(:mesh_mask; dataset=ORCAOne())
    @test mesh_meta.name == :mesh_mask
    @test mesh_meta.dataset isa ORCAOne
end

@testset "ORCATwo Metadatum construction" begin
    bathy_meta = Metadatum(:bottom_height; dataset=ORCATwo())
    mesh_meta  = Metadatum(:mesh_mask; dataset=ORCATwo())
    @test bathy_meta.dataset isa ORCATwo
    @test mesh_meta.dataset isa ORCATwo

    # ORCA2's domain_cfg holds both the mesh and the bathymetry
    @test metadata_path(mesh_meta) == metadata_path(bathy_meta)
end

@testset "ORCATwelfth Metadatum construction" begin
    bathy_meta = Metadatum(:bottom_height; dataset=ORCATwelfth())
    @test bathy_meta.name == :bottom_height
    @test bathy_meta.dataset isa ORCATwelfth

    mesh_meta = Metadatum(:mesh_mask; dataset=ORCATwelfth())
    @test mesh_meta.name == :mesh_mask
    @test mesh_meta.dataset isa ORCATwelfth

    @test default_south_rows_to_remove(ORCATwelfth()) == 460
    @test occursin("eORCA12", metadata_path(mesh_meta))
    @test occursin("eORCA12", metadata_path(bathy_meta))
end

@testset "ORCAQuarter Metadatum construction" begin
    bathy_meta = Metadatum(:bottom_height; dataset=ORCAQuarter())
    @test bathy_meta.name == :bottom_height
    @test bathy_meta.dataset isa ORCAQuarter

    mesh_meta = Metadatum(:mesh_mask; dataset=ORCAQuarter())
    @test mesh_meta.name == :mesh_mask
    @test mesh_meta.dataset isa ORCAQuarter

    @test default_south_rows_to_remove(ORCAQuarter()) == 155
    @test occursin("eORCA025", metadata_path(mesh_meta))
    @test occursin("eORCA025", metadata_path(bathy_meta))
end

@testset "ORCAGrid with ORCAOne dataset on $(arch)" for arch in test_architectures
    south_rows_to_remove = 43
    grid = ORCAGrid(arch; dataset=ORCAOne(), Nz=5, z=(-5000, 0), halo=(4, 4, 4), south_rows_to_remove)
    @test grid.underlying_grid.Ny == 331 - south_rows_to_remove

    grid = ORCAGrid(arch; dataset=ORCAOne(), Nz=5, z=(-5000, 0), halo=(4, 4, 4), south_rows_to_remove=0)

    # Default returns ImmersedBoundaryGrid with bathymetry
    @test grid isa ImmersedBoundaryGrid
    underlying = grid.underlying_grid
    @test underlying isa Oceananigans.Grids.OrthogonalSphericalShellGrid
    @test underlying isa TripolarGrid
    @test underlying.Nx == 360
    @test underlying.Ny == 331
    @test underlying.Nz == 5

    # Coordinates span near-global domain
    @test minimum(underlying.λᶜᶜᵃ.parent) < -179
    @test maximum(underlying.λᶜᶜᵃ.parent) > 179
    @test minimum(underlying.φᶜᶜᵃ.parent) < -80
    @test maximum(underlying.φᶜᶜᵃ.parent) > 80

    # The conformal mapping describes the mesh it was read from: the fold the grid is folded on, and a north
    # singularity that lies on the fold row in the northern hemisphere.
    mapping = underlying.conformal_mapping
    @test Sides{Closed, fold_topology(mapping)} === Oceananigans.Grids.topology(underlying, 2)
    @test 0 < mapping.north_poles_latitude < 90
end

# The ORCA2 file stores no NEMO halos: the grid keeps every cell, and the T pivots lie on its top row
@testset "ORCAGrid with ORCATwo dataset on $(arch)" for arch in test_architectures
    grid = ORCAGrid(arch; dataset=ORCATwo(), Nz=5, z=(-5000, 0), halo=(4, 4, 4))

    @test grid isa ImmersedBoundaryGrid
    underlying = grid.underlying_grid
    @test underlying isa TripolarGrid
    @test Oceananigans.Grids.topology(underlying, 2) === Oceananigans.Grids.RightCenterFolded
    @test underlying.Nx == 180
    @test underlying.Ny == 148
    @test all(isfinite, Oceananigans.on_architecture(CPU(), underlying.Δxᶜᶜᵃ))

    # The halo row across the fold lies one grid step north of the top row
    Nx, Ny = underlying.Nx, underlying.Ny
    λ  = Oceananigans.on_architecture(CPU(), underlying.λᶜᶜᵃ)
    φ  = Oceananigans.on_architecture(CPU(), underlying.φᶜᶜᵃ)
    Δy = Oceananigans.on_architecture(CPU(), underlying.Δyᶜᶜᵃ)
    fold_steps = [haversine((λ[i, Ny], φ[i, Ny]), (λ[i, Ny+1], φ[i, Ny+1]), underlying.radius) / Δy[i, Ny] for i in 1:Nx]
    @test 0.9 < minimum(fold_steps)
    @test maximum(fold_steps) < 1.1

    bottom_height = Oceananigans.on_architecture(CPU(), grid.immersed_boundary.bottom_height)
    @test minimum(bottom_height) ≈ -5000
end

@testset "ORCAGrid without bathymetry on $(arch)" for arch in test_architectures
    grid = ORCAGrid(arch; dataset=ORCAOne(), Nz=5, z=(-5000, 0), halo=(4, 4, 4),
                    with_bathymetry=false)

    @test grid isa Oceananigans.Grids.OrthogonalSphericalShellGrid
    @test grid isa TripolarGrid
    @test !(grid isa ImmersedBoundaryGrid)
    @test grid.Nx == 360
    @test grid.Ny == 331 - default_south_rows_to_remove(ORCAOne())
    @test grid.Nz == 5
end

@testset "ORCAGrid deepens wet columns to minimum_depth on $(arch)" for arch in test_architectures
    z = [-5000, -1000, -100, -20, -10, 0]
    grid = ORCAGrid(arch; dataset=ORCAOne(), Nz=5, z, halo=(4, 4, 4), minimum_depth=20)
    Nx, Ny, _ = size(grid)
    bottom_height = on_architecture(CPU(), grid.immersed_boundary.bottom_height)[1:Nx, 1:Ny, 1]
    wet = bottom_height .< 0

    @test any(wet)
    @test maximum(bottom_height[wet]) ≤ -20
end

@testset "ORCAGrid validates z against Nz on $(arch)" for arch in test_architectures
    for z in (ExponentialDiscretization(7, -5000, 0; scale = 1000, mutable = true), collect(range(-5000, 0, length = 8)))
        @test ORCAGrid(arch; dataset=ORCAOne(), Nz=7, z, with_bathymetry=false).Nz == 7
        @test_throws ArgumentError ORCAGrid(arch; dataset=ORCAOne(), Nz=5, z, with_bathymetry=false)
    end
end

@testset "ORCAGrid with south_rows_to_remove on $(arch)" for arch in test_architectures
    Nremove = 40
    grid = ORCAGrid(arch; dataset=ORCAOne(), Nz=5, z=(-5000, 0), halo=(4, 4, 4), south_rows_to_remove=Nremove)

    @test grid isa ImmersedBoundaryGrid
    underlying = grid.underlying_grid
    @test underlying.Nx == 360
    @test underlying.Ny == 331 - Nremove
    @test underlying.Nz == 5
end

@testset "ORCAGrid metric consistency" begin
    grid = ORCAGrid(CPU(); dataset=ORCAOne(), Nz=5, z=(-5000, 0), halo=(4, 4, 4), with_bathymetry=false)

    Nx, Ny = grid.Nx, grid.Ny
    Hx, Hy = grid.Hx, grid.Hy

    # No NaNs or Infs in any grid data
    for name in (:λᶜᶜᵃ, :λᶠᶜᵃ, :λᶜᶠᵃ, :λᶠᶠᵃ,
                 :φᶜᶜᵃ, :φᶠᶜᵃ, :φᶜᶠᵃ, :φᶠᶠᵃ,
                 :Δxᶜᶜᵃ, :Δxᶠᶜᵃ, :Δxᶜᶠᵃ, :Δxᶠᶠᵃ,
                 :Δyᶜᶜᵃ, :Δyᶠᶜᵃ, :Δyᶜᶠᵃ, :Δyᶠᶠᵃ,
                 :Azᶜᶜᵃ, :Azᶠᶜᵃ, :Azᶜᶠᵃ, :Azᶠᶠᵃ)
        data = getproperty(grid, name)
        @test all(isfinite, Oceananigans.on_architecture(CPU(), data)) == true
    end

    # Metrics strictly positive over the full interior. Face-y fields on
    # RightFaceFolded have Ny+1 interior rows; the fold row Ny+1 must be checked.
    LYs = Dict(:Δxᶜᶜᵃ => Center, :Δxᶠᶜᵃ => Center, :Δxᶜᶠᵃ => Face, :Δxᶠᶠᵃ => Face,
               :Δyᶜᶜᵃ => Center, :Δyᶠᶜᵃ => Center, :Δyᶜᶠᵃ => Face, :Δyᶠᶠᵃ => Face,
               :Azᶜᶜᵃ => Center, :Azᶠᶜᵃ => Center, :Azᶜᶠᵃ => Face, :Azᶠᶠᵃ => Face)
    for (name, LY) in LYs
        data = getproperty(grid, name)
        Njf = Base.length(LY(), Oceananigans.Grids.RightFaceFolded(), Ny)
        interior = Oceananigans.on_architecture(CPU(), data)[1:Nx, 1:Njf]
        @test all(x -> x > 0, interior) == true
    end

    for name in (:Δxᶜᶠᵃ, :Δxᶠᶠᵃ, :Δyᶜᶠᵃ, :Δyᶠᶠᵃ, :Azᶜᶠᵃ, :Azᶠᶠᵃ)
        data = Oceananigans.on_architecture(CPU(), getproperty(grid, name))
        @test all(x -> x > 0, data[1:Nx, Ny+1])
    end

    # Face-x longitude is west of Center-x longitude (stagger check)
    # At mid-latitudes (away from poles), Face[i] should be ≤ Center[i] in longitude.
    # Check a mid-latitude row (away from fold and south boundary).
    jmid = Ny ÷ 2
    λF   = grid.λᶠᶜᵃ[1:Nx, jmid]
    λC   = grid.λᶜᶜᵃ[1:Nx, jmid]
    # Most Face longitudes should be less than the corresponding Center longitude
    # (allowing for wraparound near ±180°). Count how many satisfy Face < Center.
    n_west = count(i -> begin
        δ = λC[i] - λF[i]
        # Handle wraparound: if δ < -180, add 360
        δ < -180 && (δ += 360)
        δ > 180 && (δ -= 360)
        δ > 0
    end, 1:Nx)

    @test n_west / Nx > 0.95  # vast majority should satisfy this

    # Face-y latitude is south of Center-y latitude (stagger check)
    # At interior points, Face[j] should be < Center[j] in latitude.
    imid = Nx ÷ 2
    φF   = grid.φᶜᶠᵃ[imid, 1:Ny]
    φC   = grid.φᶜᶜᵃ[imid, 1:Ny]
    nsouth = count(j -> φF[j] < φC[j], 1:Ny)
    @test nsouth / length(φC) > 0.95

    # The zonal seam: the interior columns are the distinct ones, and the step from the last of them to the
    # first is one grid step forward, so a Periodic wrap continues the mesh instead of repeating its start.
    jmid = Ny ÷ 2
    λ = grid.λᶜᶜᵃ[1:Nx, jmid]
    zonal_step(λ₁, λ₂) = mod(λ₂ - λ₁ + 180, 360) - 180

    @test allunique(λ)
    @test zonal_step(λ[Nx], λ[1]) ≈ zonal_step(λ[Nx-1], λ[Nx]) rtol=1e-3
end

# The eORCA1 mesh_mask ships both the staggered metrics and the T/F coordinates, so reconstructing it
# from `glamt/gphit/glamf/gphif` alone and comparing against the shipped `e1`/`e2` exercises the path
# taken by any mesh that stores coordinates only (eORCA025, eORCA12).
@testset "ORCA mesh reconstruction agrees with the staggered mesh" begin
    Bathymetry = NumericalEarth.Bathymetry
    path = metadata_path(Metadatum(:mesh_mask; dataset=ORCAOne()))

    ds = Dataset(path)
    overlap = periodic_overlap(ORCAOne())
    staggered = Bathymetry.read_orca_staggered_mesh(ds, overlap)
    Nx, Ny = size(Bathymetry.read_2d_nemo_variable(ds, "glamt"))
    read_coordinate(name) = Bathymetry.orient_xy(Bathymetry.read_2d_nemo_variable(ds, name), Nx, Ny; name)
    λCC, φCC = read_coordinate("glamt"), read_coordinate("gphit")
    λFF, φFF = read_coordinate("glamf"), read_coordinate("gphif")
    close(ds)

    reconstructed = Bathymetry.reconstruct_orca_mesh_from_CC_FF_points(λCC, φCC, λFF, φFF, overlap; radius = Oceananigans.defaults.planet_radius)

    for name in (:e1t, :e2t, :e1u, :e2u, :e1v, :e2v, :e1f, :e2f, :λFC, :λCF, :λFF, :φFF)
        @test size(getproperty(reconstructed, name)) == size(getproperty(staggered, name))
    end

    south = default_south_rows_to_remove(ORCAOne()) + 1
    for name in (:e1t, :e2t, :e1u, :e2u, :e1v, :e2v, :e1f, :e2f)
        reference = getproperty(staggered, name)[:, south:end]
        computed  = getproperty(reconstructed, name)[:, south:end]
        error     = abs.(computed .- reference) ./ max.(abs.(reference), 1e-6)

        @test median(error) < 1e-3
        @test count(>(0.01), error) / length(error) < 0.02
    end

    for name in (:e1t, :e2t, :e1u, :e2u, :e2v)
        @test count(==(0), getproperty(reconstructed, name)) == 0
    end
end

# eORCA1 narrows 14 wet velocity faces to the width of the straits behind them, in pairs around seven
# tracer cells: Lombok, 119.5ᵒE, Ombai and East and West Halmahera (e1v), Gibraltar and the Dardanelles (e2u).
@testset "ORCA narrowed straits have consistent cell geometry" begin
    Bathymetry = NumericalEarth.Bathymetry
    path = metadata_path(Metadatum(:mesh_mask; dataset=ORCAOne()))

    ds = Dataset(path)
    overlap = periodic_overlap(ORCAOne())
    mesh = Bathymetry.read_orca_staggered_mesh(ds, overlap)
    Nx, Ny = size(Bathymetry.read_2d_nemo_variable(ds, "glamt"))
    read_metric(name) = Bathymetry.orient_xy(Bathymetry.read_2d_nemo_variable(ds, name), Nx, Ny; name)
    e1t, e2t, e1u, e2u, e1v, e2v = read_metric("e1t"), read_metric("e2t"), read_metric("e1u"),
                                   read_metric("e2u"), read_metric("e1v"), read_metric("e2v")
    close(ds)

    shift_x(data) = Bathymetry.shift_face_x(data, overlap)

    # Only the seven channel cells' widths change, and the face widths not at all
    channels = findall(mesh.e1t .!= e1t) ∪ findall(mesh.e2t .!= e2t)
    @test length(channels) == 7
    @test mesh.e1v == e1v
    @test mesh.e2u == shift_x(e2u)

    # Lombok, at NEMO's (44, 165): the channel cell takes the 13 km width of its faces,
    # and each face's v cell is its narrowed face times its length, which closes the kinetic energy budget
    @test mesh.e1t[44, 165] == e1v[44, 165] == 13e3
    @test mesh.AzCC[44, 165] ≈ 13e3 * e2t[44, 165]
    for j in (164, 165)
        @test mesh.AzCF[44, j] == 13e3 * e2v[44, j]
    end

    # Only the channel cells' areas change; this mesh has no `e1e2u`/`e1e2v`, so the velocity cells already
    # carry the products of their narrowed metrics
    @test Set(findall(mesh.AzCC .!= e1t .* e2t)) == Set(channels)
    @test mesh.AzCF == e1v .* e2v
    @test mesh.AzFC == shift_x(e1u .* e2u)
end

@testset "ORCA narrowed strait widths and depths can be set" begin
    Bathymetry = NumericalEarth.Bathymetry
    path = metadata_path(Metadatum(:mesh_mask; dataset=ORCAOne()))

    ds = Dataset(path)
    overlap = periodic_overlap(ORCAOne())
    Nx, Ny = size(Bathymetry.read_2d_nemo_variable(ds, "glamt"))
    read_metric(name) = Bathymetry.orient_xy(Bathymetry.read_2d_nemo_variable(ds, name), Nx, Ny; name)
    e1t, e2t, e1v, e2v = read_metric("e1t"), read_metric("e2t"), read_metric("e1v"), read_metric("e2v")

    straits = (lombok = (longitude = 115.5, latitude = -8.5, width = 49e3, depth = 240),
               ombai  = (longitude = 124.5, latitude = -8.5, width = Inf),
               gibraltar = (longitude = -5.4, latitude = 36.2, width = 13e3))

    mesh = Bathymetry.read_orca_staggered_mesh(ds, overlap; straits)

    # Lombok, at NEMO's (44, 165): faces, channel cell and velocity cells all take the new width
    @test mesh.e1t[44, 165] == 49e3
    @test mesh.AzCC[44, 165] ≈ 49e3 * e2t[44, 165]
    for j in (164, 165)
        @test mesh.e1v[44, j] == 49e3
        @test mesh.AzCF[44, j] == 49e3 * e2v[44, j]
    end

    # Ombai is no longer narrowed: its faces open to their corner distance and its channel cell keeps its size
    for j in (164, 165)
        @test mesh.e1v[53, j] > 100e3
        @test mesh.AzCF[53, j] == mesh.e1v[53, j] * e2v[53, j]
    end
    @test mesh.e1t[53, 165] == e1t[53, 165]

    # Gibraltar's e2u faces, shifted by one into Oceananigans' u convention; a strait left out keeps its width
    @test mesh.e2u[283, 241] == mesh.e2u[284, 241] == 13e3
    @test mesh.e1v[55, 181] == e1v[55, 181] == 30e3

    # The depth is carried with its channel for the bathymetry
    @test [(s.i, s.j, s.depth) for s in mesh.straits if !isnothing(s.depth)] == [(44, 165, 240)]

    # A location with no narrowed strait nearby, or two entries for one strait, is an error
    @test_throws ArgumentError Bathymetry.read_orca_staggered_mesh(ds, overlap;
                                   straits = ((longitude = 0, latitude = 0, width = 1e3),))
    @test_throws ArgumentError Bathymetry.read_orca_staggered_mesh(ds, overlap;
                                   straits = ((longitude = 115.5, latitude = -8.5, width = 2e4),
                                              (longitude = 115.6, latitude = -8.4, width = 3e4)))
    close(ds)

    # The depth reaches the bottom height, at NEMO T(44, 165) = Oceananigans (43, 130); GridFittedBottom snaps
    # it to the 50 m faces, so the file's 166 m becomes 150 m and 240 m becomes 250 m
    z = collect(-5500:50:0)
    grid    = ORCAGrid(CPU(); dataset=ORCAOne(), Nz=length(z)-1, z, straits)
    default = ORCAGrid(CPU(); dataset=ORCAOne(), Nz=length(z)-1, z)
    @test grid.immersed_boundary.bottom_height[43, 130, 1] ≈ -250
    @test default.immersed_boundary.bottom_height[43, 130, 1] ≈ -150
    @test grid.underlying_grid.Δxᶜᶠᵃ[43, 130] == grid.underlying_grid.Δxᶜᶠᵃ[43, 131] == 49e3
end

@testset "ORCAOne bathymetry retrieval" begin
    bathy_md = Metadatum(:bottom_height; dataset=ORCAOne())
    download(bathy_md)
    path = metadata_path(bathy_md)
    @test isfile(path)

    ds = Dataset(path)
    bathy = ds["Bathymetry"][:, :]
    close(ds)

    @test size(bathy) == (362, 332)
    @test maximum(bathy) > 5000  # Deep ocean
end
