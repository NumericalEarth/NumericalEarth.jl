#####
##### Global integrals in the ownership quadrature, and the corrections that close them
#####

"""
    GlobalRescaling()

Correction that multiplies a transferred scalar flux by one factor so that its global integral equals
the source's. It is defined for finite, non-negative fields only, such as precipitation and downwelling
radiation, whose sign it keeps. A source with negative, NaN or infinite values is an error, raised before
the destination is written; so is a transferred field with zero integral when the source's is not. Signed fluxes, such as net radiation and turbulent heat fluxes,
and vectors take `UniformRedistribution()`.

Like `UniformRedistribution`, it closes the budget integrated over the sphere with the ownership weights
and nothing else: it does not make the transfer locally conservative.
"""
struct GlobalRescaling end

"""
    UniformRedistribution()

Correction that spreads the difference between the global integrals of the source and of the transferred
flux uniformly over the sphere: additive, weighted by the owned areas, and defined for fields of either
sign, including fields whose integral vanishes. A scalar is shifted by a constant. A horizontal vector is
shifted by `P a + b × r̂`, the tangential part of a uniform vector `a` plus a rigid rotation `b`, chosen so
that both the net force `∫ τ dA` and the net torque `∫ r × τ dA` equal the source's, measured where the
components live: at cell centers, or at the C-grid faces with the lumped owned areas there.

It closes the budget integrated over the sphere with the ownership weights and nothing else: it does not
make the transfer locally conservative, nor conserve the flux through the seam between the panels. A
shifted field is not bounded by the bounds of its source.
"""
struct UniformRedistribution end

#####
##### Integrals and bounds that stay on the architecture of the fields
#####
##### A reduction to a number on the host waits for the device and copies from it. The corrections therefore
##### keep their integrals, bounds, shifts and factors in one-element arrays on the architecture of the fields:
##### written by the reductions of `sum_levels!` and `interior_bounds`, combined by broadcasts over those
##### arrays, and read by the broadcasts and kernels that apply them. Only `surface_integral`,
##### `surface_force_and_torque` and the reading of a `DeferredValidation` copy to the host.
#####

integrand(geometry, n) = view(geometry.workspace, :, :, n:n)
integral(geometry, n) = view(geometry.integrals, :, :, n:n)

# Σ f(arrays...) over the cells of a region, left in level `n` of `geometry.integrals`. The integrand is stored
# and then summed, so that the sum is not sequential: a sequential sum of 1e5 terms is accurate to 1e-13 only,
# which is the level of closure asked of the corrections.
function integrate!(geometry, n, f, arrays...)
    integrand(geometry, n) .= f.(arrays...)
    sum_levels!(geometry.integrals, geometry.workspace, n:n, geometry.partial)
    return nothing
end

integrate_total_area!(geometry) = sum_levels!(geometry.total_area, geometry.area, 1:1)

# The sum over the regions of one-element arrays, as the argument of a broadcast
over_regions(slots::Tuple{Any}) = slots[1]
over_regions(slots::Tuple{Any, Any}) = Broadcast.broadcasted(+, slots[1], slots[2])

host_value(slot) = @inbounds Array(slot)[1]

regional_interior(field, r) = interior(getregion(field, r))

# On the host, when the regridder is built
total_area(geometries) = sum(geometry -> sum(geometry.area), geometries)

# Σ A c over each region, left in integral `n` of its geometry. A correction holds the integral of its source
# in the first and that of its destination in the second, so that both may be on the same grid.
function integrate_surface!(geometries::Tuple, field, n)
    for r in eachindex(geometries)
        integrate!(geometries[r], n, *, geometries[r].area, regional_interior(field, r))
    end
    return map(geometry -> integral(geometry, n), geometries)
end

surface_integral(geometries::Tuple, field) = sum(host_value, integrate_surface!(geometries, field, 1))

"""
$(SIGNATURES)

Return the integral over the sphere of `field`, a field at cell centers on either grid of `regridder`.
On the Yin-Yang grid this is the ownership quadrature `Σ w Az c` over both panels, in which every point
of the sphere counts once; on the latitude-longitude grid it is `Σ Az c`. The owned areas `w Az` are scaled
by one factor, within 1e-13 of one, so that they sum to the area of the latitude-longitude grid.
"""
surface_integral(regridder::YinYangRegridder, field) = surface_integral(region_geometries(regridder, field), field)

#####
##### What the checks of `GlobalRescaling` find
#####

# (code, lowest value, source integral) of the first violation since the last reading; code 0 is none
const no_violation = (0.0, 0.0, 0.0)

"""
    DeferredValidation

What the checks of `GlobalRescaling` found, held on the architecture of the regridder, and when it is read.
The checks themselves run on the architecture in every transfer. With `interval == 1`, the default, their
result is read at once and a violation is an error raised before the destination is written. Reading it
copies from the device, which waits for it; with `interval > 1` the result is read once in `interval`
checks, or by `check_validation!`, and the first violation since the last reading is raised then, with the
values of the transfer that failed. A failed transfer does not rescale its destination. See
`defer_validation!`.
"""
mutable struct DeferredValidation{S}
    const status :: S   # one-element array of (code, lowest value, source integral)
    interval :: Int     # checks between two readings
    pending :: Int      # checks since the last reading
end

DeferredValidation(arch) = DeferredValidation(on_architecture(arch, fill(no_violation, 1, 1, 1)), 1, 0)

Base.summary(validation::DeferredValidation) = string("DeferredValidation(interval = ", validation.interval, ")")
Base.show(io::IO, validation::DeferredValidation) = print(io, summary(validation))

"""
$(SIGNATURES)

Read what the checks of `GlobalRescaling` found once in `interval` of them, instead of in every transfer.
A violation is then raised up to `interval` checks after the transfer that failed, which did not rescale
its destination: later transfers and what they feed have run on an uncorrected field by then.
`interval = 1` restores the default. Returns `regridder`.
"""
function defer_validation!(regridder::YinYangRegridder, interval::Integer)
    interval ≥ 1 || throw(ArgumentError("The validation interval must be at least 1; got $interval."))
    regridder.validation.interval = interval
    return regridder
end

validation_interval(regridder::YinYangRegridder) = regridder.validation.interval

@inline keep_first_violation(status, violation) = ifelse(status[1] == 0, violation, status)

function record_violation!(validation::DeferredValidation, violation)
    validation.status .= keep_first_violation.(validation.status, violation)
    return nothing
end

function violation_error(code, lowest, target)
    code == 1 && return ArgumentError("GlobalRescaling requires a finite flux; the source has NaN or infinite values.")
    code == 2 && return ArgumentError("GlobalRescaling is defined for non-negative fluxes only; the source has minimum " *
                                      "$lowest. Use UniformRedistribution for signed fluxes.")
    code == 3 && return ArgumentError("GlobalRescaling is defined for non-negative fluxes only; the transferred field has " *
                                      "minimum $lowest and the source integrates to $target. Use UniformRedistribution " *
                                      "for signed fluxes.")
    return ArgumentError("GlobalRescaling cannot close a source integral of $target on a transferred field " *
                         "that integrates to zero. Use UniformRedistribution.")
end

"""
$(SIGNATURES)

Read what the checks of `GlobalRescaling` found since the last reading and raise the first violation, if
any. `FT` is the float type that the lowest value is quoted in. A driver that defers the validation
(`defer_validation!`) calls this before it writes output or a checkpoint.
"""
function check_validation!(regridder::YinYangRegridder, FT = Float64)
    validation = regridder.validation
    validation.pending = 0
    code, lowest, target = host_value(validation.status)
    code == 0 && return nothing
    fill!(validation.status, no_violation)
    throw(violation_error(code, convert(FT, lowest), target))
end

# Count a check, and read the result when the interval is reached
function settle_validation!(regridder, FT)
    validation = regridder.validation
    validation.pending += 1
    validation.pending ≥ validation.interval && check_validation!(regridder, FT)
    return nothing
end

# What a correction requires of the source, checked before the destination is written
validate_correctable(regridder, source, correction) = nothing

# A source with negative values can average to a non-negative field with a positive integral
@inline function source_violation(lowest, highest)
    isfinite(lowest) & isfinite(highest) || return (1.0, 0.0, 0.0)
    lowest ≥ 0 || return (2.0, Float64(lowest), 0.0)
    return no_violation
end

function validate_correctable(regridder, source, ::GlobalRescaling)
    bounds = interior_bounds((source,), regridder)
    record_violation!(regridder.validation, Broadcast.broadcasted(source_violation, view(bounds, :, :, 1:1), view(bounds, :, :, 2:2)))
    settle_validation!(regridder, eltype(source))
    return nothing
end

correct_integral!(destination, regridder, source, ::Nothing) = nothing

# The factor that closes `target` on a field that integrates to `actual` with lowest value `lowest`, and the
# violation that forbids it, in which case the factor is one: the field is left as it is
@inline function rescaling(target, actual, lowest)
    lowest ≥ 0 && target ≥ 0 || return (one(target), (3.0, Float64(lowest), target))

    # An identically zero field needs no correction
    actual == 0 && target == 0 && return (one(target), no_violation)

    actual > 0 || return (one(target), (4.0, 0.0, target))

    return (target / actual, no_violation)
end

function correct_integral!(destination, regridder, source, ::GlobalRescaling)
    geometries = region_geometries(regridder, destination)
    target = integrate_surface!(region_geometries(regridder, source), source, 1)
    actual = integrate_surface!(geometries, destination, 2)
    lowest = view(interior_bounds((destination,), regridder), :, :, 1:1)

    outcome = regridder.corrections.rescaling
    outcome .= rescaling.(over_regions(target), over_regions(actual), lowest)
    record_violation!(regridder.validation, Broadcast.broadcasted(last, outcome))
    settle_validation!(regridder, eltype(destination))

    for r in eachindex(geometries)
        regional_interior(destination, r) .*= first.(outcome)
    end

    return nothing
end

function correct_integral!(destination, regridder, source, ::UniformRedistribution)
    geometries = region_geometries(regridder, destination)
    target = integrate_surface!(region_geometries(regridder, source), source, 1)
    actual = integrate_surface!(geometries, destination, 2)
    area = map(geometry -> geometry.total_area, geometries)

    shift = view(regridder.corrections.shift, :, :, 1:1)
    shift .= (over_regions(target) .- over_regions(actual)) ./ over_regions(area)

    for r in eachindex(geometries)
        regional_interior(destination, r) .+= shift
    end

    return nothing
end

# Σ A c of each of `fields` over each region, left in levels `levels` of the integrals of its geometry: the
# integrands of all the fields, then one reduction
@kernel function _scalar_integrands!(workspace, area, fields, first_level)
    i, j = @index(Global, NTuple)
    scalar_integrands!(workspace, area, fields, i, j, first_level)
end

@inline scalar_integrands!(workspace, area, ::Tuple{}, i, j, level) = nothing

@inline function scalar_integrands!(workspace, area, fields::Tuple, i, j, level)
    @inbounds workspace[i, j, level] = area[i, j, 1] * first(fields)[i, j, 1]
    return scalar_integrands!(workspace, area, Base.tail(fields), i, j, level + 1)
end

function integrate_surfaces!(geometries::Tuple, fields::Tuple, first_level)
    for r in eachindex(geometries)
        region = getregion(first(fields).grid, r)
        launch!(architecture(region), region, :xy, _scalar_integrands!, geometries[r].workspace, geometries[r].area,
                regional_data(fields, r), first_level)
        levels = first_level:first_level + length(fields) - 1
        sum_levels!(geometries[r].integrals, geometries[r].workspace, levels, geometries[r].partial)
    end

    levels = first_level:first_level + length(fields) - 1
    return map(geometry -> view(geometry.integrals, :, :, levels), geometries)
end

@kernel function _add_shifts!(regions, shift)
    i, j = @index(Global, NTuple)
    add_shifts!(regions, shift, i, j)
end

@inline add_shifts!(::Tuple{}, shift, i, j) = nothing

@inline function add_shifts!(regions::Tuple, shift, i, j)
    add_regional_shifts!(first(regions), shift, i, j, 1)
    return add_shifts!(Base.tail(regions), shift, i, j)
end

@inline add_regional_shifts!(::Tuple{}, shift, i, j, f) = nothing

@inline function add_regional_shifts!(fields::Tuple, shift, i, j, f)
    @inbounds first(fields)[i, j, 1] += shift[f]
    return add_regional_shifts!(Base.tail(fields), shift, i, j, f + 1)
end

# The corrections of several scalars to a destination of the same grid: the shifts of all of them from
# one reduction of their sources' integrals and one of their destinations'. A correction is each field's own.
correct_integrals!(destinations, regridder, sources, corrections) =
    foreach((destination, source, correction) -> correct_integral!(destination, regridder, source, correction),
            destinations, sources, corrections)

const GroupedCorrections = Tuple{UniformRedistribution, UniformRedistribution, Vararg{UniformRedistribution}}

function correct_integrals!(destinations::Tuple, regridder, sources::Tuple, corrections::GroupedCorrections)
    count = length(destinations)

    if count > grouped_integral_capacity
        foreach((destination, source, correction) -> correct_integral!(destination, regridder, source, correction),
                destinations, sources, corrections)
        return nothing
    end

    geometries = region_geometries(regridder, first(destinations))
    target = integrate_surfaces!(region_geometries(regridder, first(sources)), sources, 1)
    actual = integrate_surfaces!(geometries, destinations, count + 1)
    area = map(geometry -> geometry.total_area, geometries)

    shift = view(regridder.corrections.shift, :, :, 1:count)
    shift .= (over_regions(target) .- over_regions(actual)) ./ over_regions(area)

    grid = first(destinations).grid
    region = getregion(grid, 1)
    regions = ntuple(r -> regional_data(destinations, r), Val(length(geometries)))
    launch!(architecture(region), region, :xy, _add_shifts!, regions, shift)

    return nothing
end

#####
##### Force and torque of a tangent vector field held as Cartesian components (X, Y, Z)
#####

@inline torque_x(A, y, z, Y, Z) = A * (y * Z - z * Y)

# Where the components of a vector live, which decides the integrals that measure its force and torque
struct CenteredComponents end
struct StaggeredComponents end

@kernel function _force_and_torque_integrands!(geometry, X, Y, Z)
    i, j = @index(Global, NTuple)
    w = geometry.workspace
    @inbounds begin
        A = geometry.area[i, j, 1]
        x, y, z = geometry.radial[1][i, j, 1], geometry.radial[2][i, j, 1], geometry.radial[3][i, j, 1]
        Xᵢ, Yᵢ, Zᵢ = X[i, j, 1], Y[i, j, 1], Z[i, j, 1]

        w[i, j, 1] = A * Xᵢ
        w[i, j, 2] = A * Yᵢ
        w[i, j, 3] = A * Zᵢ
        w[i, j, 4] = torque_x(A, y, z, Yᵢ, Zᵢ)
        w[i, j, 5] = torque_x(A, z, x, Zᵢ, Xᵢ)
        w[i, j, 6] = torque_x(A, x, y, Xᵢ, Yᵢ)
    end
end

# Leave the integrals of the net force Σ A τ and of the net torque per unit radius Σ A r̂ × τ of `cartesian`
# on `grid` in the geometries
function integrate_force_and_torque!(geometries, grid, cartesian)
    for r in eachindex(geometries)
        region = getregion(grid, r)
        launch!(architecture(region), region, :xy, _force_and_torque_integrands!, geometries[r],
                map(component -> getregion(component.data, r), cartesian)...)
        sum_levels!(geometries[r].integrals, geometries[r].workspace, 1:6, geometries[r].partial)
    end
    return CenteredComponents()
end

@inline regional_force_and_torque(I, ::CenteredComponents) =
    @inbounds (SVector(I[1], I[2], I[3]), SVector(I[4], I[5], I[6]))

@inline regional_force_and_torque(I, ::StaggeredComponents) =
    @inbounds (SVector(I[1], I[2], I[3]) + SVector(I[4], I[5], I[6]),
               SVector(I[7], I[8], I[9]) - SVector(I[10], I[11], I[12]))

@inline function add_region(force, torque, I, components)
    regional_force, regional_torque = regional_force_and_torque(I, components)
    return force + regional_force, torque + regional_torque
end

# The net force and torque from the integrals of each region: a tuple, over the regions, of their arrays. Called on the host and in the kernel that solves for the rigid shift.
@inline net_force_and_torque(integrals::Tuple{Any}, components) =
    add_region(zero(SVector{3, Float64}), zero(SVector{3, Float64}), integrals[1], components)

@inline net_force_and_torque(integrals::Tuple{Any, Any}, components) =
    add_region(net_force_and_torque((integrals[1],), components)..., integrals[2], components)

host_integrals(geometries) = map(geometry -> Array(geometry.integrals), geometries)

# The 6 × 6 matrix that maps the parameters (a, b) of the rigid shift δ = P a + b × r̂, with P = I - r̂ r̂ᵀ the
# tangential projection, to its net force and net torque per unit radius:
#
#     Σ A δ      = M a - C b,
#     Σ A r̂ × δ = C a + M b,     M = Σ A P,   C = Σ A [r̂]ₓ.
#
# On the sphere M = (8π/3) R² I and C = 0, so the matrix is well conditioned.
function rigid_shift_operator(geometries)
    M = zero(SMatrix{3, 3, Float64})
    C = zero(SMatrix{3, 3, Float64})
    identity_matrix = SMatrix{3, 3, Float64}(1, 0, 0, 0, 1, 0, 0, 0, 1)

    for geometry in geometries
        A = Array(geometry.area)
        x, y, z = map(Array, geometry.radial)
        for n in eachindex(A)
            r̂ = SVector{3, Float64}(x[n], y[n], z[n])
            M += A[n] * (identity_matrix - r̂ * r̂')
            C += A[n] * SMatrix{3, 3, Float64}(0, r̂[3], -r̂[2], -r̂[3], 0, r̂[1], r̂[2], -r̂[1], 0)
        end
    end

    return SMatrix{6, 6, Float64}([M -C; C M])
end

# `a * b`, rounded before it is used. The compiler of a GPU contracts a product and the sum or difference it
# enters into one fused operation, which rounds once: the host does not, and the solve below must give what
# `operator \ residual` gives on the host. `zero_bits` is read from the device, so the compiler cannot see
# that it changes nothing, and the product reaches the difference as a rounded number.
@inline unfused_product(a::Float64, b::Float64, zero_bits::UInt64) =
    reinterpret(Float64, reinterpret(UInt64, a * b) ⊻ zero_bits)

# `U \ (L \ b)` as StaticArrays computes it for triangular matrices (`_A_ldiv_B`: column by column, each
# unknown divided by its pivot and then eliminated from the others), with unfused products
@inline function lower_triangular_solve(L, x::NTuple{6, Float64}, zero_bits)
    for j in 1:6
        xⱼ = @inbounds L[j, j] \ x[j]
        x = Base.setindex(x, xⱼ, j)
        for i in j+1:6
            x = @inbounds Base.setindex(x, x[i] - unfused_product(L[i, j], xⱼ, zero_bits), i)
        end
    end
    return x
end

@inline function upper_triangular_solve(U, x::NTuple{6, Float64}, zero_bits)
    for j in 6:-1:1
        xⱼ = @inbounds U[j, j] \ x[j]
        x = Base.setindex(x, xⱼ, j)
        for i in j-1:-1:1
            x = @inbounds Base.setindex(x, x[i] - unfused_product(U[i, j], xⱼ, zero_bits), i)
        end
    end
    return x
end

# The parameters (a, b) of the rigid shift that closes the force and torque held in `integrals`, measured as
# `components`, on those held in `target_integrals`: one work item, which reads the integrals where they are.
# `L`, `U` and `p` are the LU factors of the shift operator, so that the solve is the one of
# `operator \ residual`, bit for bit.
@kernel function _solve_rigid_shift!(parameters, L, U, p, zero_bits, target_integrals, target_components, integrals, components)
    target_force, target_torque = net_force_and_torque(target_integrals, target_components)
    force, torque = net_force_and_torque(integrals, components)
    ΔF = target_force - force
    ΔL = target_torque - torque
    residual = (ΔF[1], ΔF[2], ΔF[3], ΔL[1], ΔL[2], ΔL[3])
    permuted = @inbounds (residual[p[1]], residual[p[2]], residual[p[3]], residual[p[4]], residual[p[5]], residual[p[6]])
    z = @inbounds zero_bits[1]
    solution = upper_triangular_solve(U, lower_triangular_solve(L, permuted, z), z)
    @inbounds begin
        parameters[1] = solution[1]
        parameters[2] = solution[2]
        parameters[3] = solution[3]
        parameters[4] = solution[4]
        parameters[5] = solution[5]
        parameters[6] = solution[6]
    end
end

function solve_rigid_shift!(corrections, arch, operator, target_geometries, target_components, geometries, components)
    factors = lu(operator)
    kernel! = _solve_rigid_shift!(device(arch), 1, 1)
    kernel!(corrections.rigid_shift, parent(factors.L), parent(factors.U), factors.p, corrections.zero_bits,
            map(geometry -> geometry.integrals, target_geometries), target_components,
            map(geometry -> geometry.integrals, geometries), components)
    return nothing
end

@kernel function _add_rigid_shift!(X, Y, Z, parameters, geometry)
    i, j = @index(Global, NTuple)
    @inbounds begin
        a = SVector(parameters[1], parameters[2], parameters[3])
        b = SVector(parameters[4], parameters[5], parameters[6])
        r̂ = SVector(geometry.radial[1][i, j, 1], geometry.radial[2][i, j, 1], geometry.radial[3][i, j, 1])
        radial_part = a[1] * r̂[1] + a[2] * r̂[2] + a[3] * r̂[3]
        δ = a - radial_part * r̂ + cross_product(b, r̂)
        X[i, j, 1] += δ[1]
        Y[i, j, 1] += δ[2]
        Z[i, j, 1] += δ[3]
    end
end

correct_force_and_torque!(cartesian, corrections, grid, geometries, operator, target, ::Nothing) = nothing

correct_force_and_torque!(cartesian, corrections, grid, geometries, operator, target, ::GlobalRescaling) =
    throw(ArgumentError("GlobalRescaling is not defined for vectors: use UniformRedistribution."))

# Shift the tangent vector `cartesian` on `grid` rigidly so that its force and torque equal those that
# `target = (geometries, components)` holds in its integrals. `corrections` is the scratch of the regridder.
function correct_force_and_torque!(cartesian, corrections, grid, geometries, operator, target, ::UniformRedistribution)
    components = integrate_force_and_torque!(geometries, grid, cartesian)
    arch = architecture(getregion(grid, 1))
    solve_rigid_shift!(corrections, arch, operator, target..., geometries, components)

    for r in eachindex(geometries)
        region = getregion(grid, r)
        X, Y, Z = map(component -> getregion(component.data, r), cartesian)
        launch!(architecture(region), region, :xy, _add_rigid_shift!, X, Y, Z, corrections.rigid_shift, geometries[r])
    end

    return nothing
end

#####
##### Force and torque of C-grid components, measured at the faces where they live
#####
##### With q = (e; r̂ × e) the 6-vector of a unit component along e at a face, the force and torque of the
##### components (u, v) with owned face areas (Aᵘ, Aᵛ) are Σ Aᵘ u qᵘ + Σ Aᵛ v qᵛ, and the rigid shift with
##### parameters p = (a; b) changes the components by δu = qᵘ ⋅ p and δv = qᵛ ⋅ p. At an x-face r̂ × e is the
##### y-direction unit vector there, and at a y-face r̂ × n is minus the x-direction unit vector.
#####

@inline triple_product(a, b, c) = a * b * c

@kernel function _staggered_force_and_torque_integrands!(geometry, u, v)
    i, j = @index(Global, NTuple)
    w = geometry.workspace
    @inbounds begin
        Aᵘ, Aᵛ = geometry.x_face_area[i, j, 1], geometry.y_face_area[i, j, 1]
        uᵢ, vᵢ = u[i, j, 1], v[i, j, 1]
        eᵘ, nᵘ, eᵛ, nᵛ = geometry.x_face_east, geometry.x_face_north, geometry.y_face_east, geometry.y_face_north

        # force: Σ Aᵘ u eᵘ + Σ Aᵛ v nᵛ
        w[i, j, 1] = triple_product(Aᵘ, uᵢ, eᵘ[1][i, j, 1])
        w[i, j, 2] = triple_product(Aᵘ, uᵢ, eᵘ[2][i, j, 1])
        w[i, j, 3] = triple_product(Aᵘ, uᵢ, eᵘ[3][i, j, 1])
        w[i, j, 4] = triple_product(Aᵛ, vᵢ, nᵛ[1][i, j, 1])
        w[i, j, 5] = triple_product(Aᵛ, vᵢ, nᵛ[2][i, j, 1])
        w[i, j, 6] = triple_product(Aᵛ, vᵢ, nᵛ[3][i, j, 1])

        # torque: Σ Aᵘ u nᵘ - Σ Aᵛ v eᵛ
        w[i, j, 7] = triple_product(Aᵘ, uᵢ, nᵘ[1][i, j, 1])
        w[i, j, 8] = triple_product(Aᵘ, uᵢ, nᵘ[2][i, j, 1])
        w[i, j, 9] = triple_product(Aᵘ, uᵢ, nᵘ[3][i, j, 1])
        w[i, j, 10] = triple_product(Aᵛ, vᵢ, eᵛ[1][i, j, 1])
        w[i, j, 11] = triple_product(Aᵛ, vᵢ, eᵛ[2][i, j, 1])
        w[i, j, 12] = triple_product(Aᵛ, vᵢ, eᵛ[3][i, j, 1])
    end
end

# Leave the integrals of the force and torque of the C-grid components `(u, v)` in the geometries
function integrate_staggered_force_and_torque!(geometries, (u, v))
    for r in eachindex(geometries)
        region = getregion(u.grid, r)
        launch!(architecture(region), region, :xy, _staggered_force_and_torque_integrands!,
                geometries[r], getregion(u.data, r), getregion(v.data, r))
        sum_levels!(geometries[r].integrals, geometries[r].workspace, 1:12, geometries[r].partial)
    end
    return StaggeredComponents()
end

# The symmetric 6 × 6 matrix Σ Aᵘ qᵘ qᵘᵀ + Σ Aᵛ qᵛ qᵛᵀ that maps the parameters of a rigid shift of C-grid
# components to its force and torque
function staggered_rigid_shift_operator(geometries)
    operator = zero(SMatrix{6, 6, Float64})

    for geometry in geometries
        Aᵘ, Aᵛ = Array(geometry.x_face_area), Array(geometry.y_face_area)
        eᵘ, nᵘ = map(Array, geometry.x_face_east), map(Array, geometry.x_face_north)
        eᵛ, nᵛ = map(Array, geometry.y_face_east), map(Array, geometry.y_face_north)
        for m in eachindex(Aᵘ)
            qᵘ = SVector{6, Float64}(eᵘ[1][m], eᵘ[2][m], eᵘ[3][m], nᵘ[1][m], nᵘ[2][m], nᵘ[3][m])
            qᵛ = SVector{6, Float64}(nᵛ[1][m], nᵛ[2][m], nᵛ[3][m], -eᵛ[1][m], -eᵛ[2][m], -eᵛ[3][m])
            operator += Aᵘ[m] * qᵘ * qᵘ' + Aᵛ[m] * qᵛ * qᵛ'
        end
    end

    return operator
end

@kernel function _add_staggered_rigid_shift!(u, v, parameters, geometry)
    i, j = @index(Global, NTuple)
    @inbounds begin
        a = SVector(parameters[1], parameters[2], parameters[3])
        b = SVector(parameters[4], parameters[5], parameters[6])
        eᵘ, nᵘ, eᵛ, nᵛ = geometry.x_face_east, geometry.x_face_north, geometry.y_face_east, geometry.y_face_north
        u[i, j, 1] += a[1] * eᵘ[1][i, j, 1] + a[2] * eᵘ[2][i, j, 1] + a[3] * eᵘ[3][i, j, 1] +
                      b[1] * nᵘ[1][i, j, 1] + b[2] * nᵘ[2][i, j, 1] + b[3] * nᵘ[3][i, j, 1]
        v[i, j, 1] += a[1] * nᵛ[1][i, j, 1] + a[2] * nᵛ[2][i, j, 1] + a[3] * nᵛ[3][i, j, 1] -
                      b[1] * eᵛ[1][i, j, 1] - b[2] * eᵛ[2][i, j, 1] - b[3] * eᵛ[3][i, j, 1]
    end
end

correct_staggered_force_and_torque!(components, corrections, geometries, operator, target, ::Nothing) = nothing

correct_staggered_force_and_torque!(components, corrections, geometries, operator, target, ::GlobalRescaling) =
    throw(ArgumentError("GlobalRescaling is not defined for vectors: use UniformRedistribution."))

# Shift the C-grid `components` rigidly so that their force and torque, measured at the faces, equal those
# that `target = (geometries, components)` holds in its integrals
function correct_staggered_force_and_torque!(components, corrections, geometries, operator, target, ::UniformRedistribution)
    u, v = components
    staggered = integrate_staggered_force_and_torque!(geometries, components)
    arch = architecture(getregion(u.grid, 1))
    solve_rigid_shift!(corrections, arch, operator, target..., geometries, staggered)

    for r in eachindex(geometries)
        region = getregion(u.grid, r)
        launch!(architecture(region), region, :xy, _add_staggered_rigid_shift!,
                getregion(u.data, r), getregion(v.data, r), corrections.rigid_shift, geometries[r])
    end

    return nothing
end
