module InterfaceComputations

using Adapt: Adapt
using KernelAbstractions: @kernel, @index
using Oceananigans: Oceananigans, location, prognostic_state, restore_prognostic_state!
using Oceananigans.Architectures: architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Fields: AbstractField, Field, Face, Center, FractionalIndices, ZeroField
using Oceananigans.Grids: Flat, Periodic, halo_size, topology, _node, znode
using Oceananigans.MultiRegion: ConformalCubedSphereGridOfSomeKind
using Oceananigans.OutputReaders: FieldTimeSeries, cpu_interpolating_time_indices, update_field_time_series!
using Oceananigans.Simulations: Simulation
using Oceananigans.Utils: KernelParameters, worksize, @apply_regionally
using Oceananigans.Utils: SIGNATURES, TYPEDSIGNATURES

export
    ComponentInterfaces,
    ZeroHeatContentMeltwater,
    InterfaceTemperatureMeltwater,
    SurfacePartition,
    SimilarityTheoryFluxes,
    FixedIterations,
    ConvergenceStopCriteria,
    FixedPointSolver,
    NestedFrictionVelocitySolver,
    DefaultInterfaceSolver,
    MomentumRoughnessLength,
    ScalarRoughnessLength,
    CoefficientBasedFluxes,
    SimilarityScales,
    PolynomialNeutralDragCoefficient,
    LargeYeagerTransferCoefficients,
    LinearStableStabilityFunction,
    FreeConvectionMomentumStabilityFunction,
    FreeConvectionScalarStabilityFunction,
    SkinTemperature,
    BulkTemperature,
    DiffusiveFlux,
    SoilConductiveFlux,
    EnergyBalanceTemperature,
    SoilSkinTemperature,
    InteriorDiffusivity,
    ConvectiveGustiness,
    SubgridVelocityCorrection,
    mahrt_sun_subgrid_velocity,
    atmosphere_ocean_stability_functions,
    atmosphere_land_stability_functions,
    atmosphere_sea_ice_stability_functions,
    large_yeager_stability_functions,
    compute_atmosphere_ocean_fluxes!,
    compute_atmosphere_sea_ice_fluxes!,
    compute_atmosphere_land_fluxes!,
    compute_sea_ice_ocean_fluxes!,
    BulkHumidity,
    SkinHumidity,
    FractionalHumidity,
    CriticalSaturation,
    PlantAvailableWaterStress,
    DryLayerHumidity,
    StorageBasedDryLayerDepth,
    DryLayerVaporPistonVelocity,
    ConstantTortuosity,
    PowerLawTortuosity,
    CanopyConductanceHumidity,
    CanopyInterface,
    AreaIndexUndercanopyVelocity,
    FrictionVelocityUndercanopyVelocity,
    ExponentialSoilResistance,
    GroundSurfaceResistance,
    TiledLandInterface,
    JarvisConductance,
    AbsorbedPhotosyntheticallyActiveRadiation,
    AltitudeCorrection,
    atmosphere_land_interface,
    AboveDisplacement,
    surface_layer_diagnostics,
    # Sea ice-ocean heat flux formulations
    IceBathHeatFlux,
    ThreeEquationHeatFlux,
    # Friction velocity formulations
    MomentumBasedFrictionVelocity

@static if isdefined(Oceananigans.Utils, Symbol("@regional"))
    using Oceananigans.Utils: @regional
else
    using NumericalEarth: @regional
end

using ...NumericalEarth: NumericalEarth
using ..EarthSystemModels: EarthSystemModels,
                           default_gravitational_acceleration,
                           default_freshwater_density,
                           celsius_to_kelvin,
                           default_latent_heat_of_fusion,
                           thermodynamics_parameters,
                           molmass_dryair,
                           surface_layer_height,
                           boundary_layer_height,
                           prognostic_model

using ...DataWrangling: DataWrangling, stateindex

#####
##### Functions extended by component models
#####

net_fluxes(::Nothing) = nothing

#####
##### Radiation hooks: declared here so the turbulent flux kernels can
##### resolve them at parse time. The `Radiations` module extends them
##### with concrete methods for `PrescribedRadiation`.
#####

# `nothing` fallback (radiation is off). Concrete methods for `PrescribedRadiation` (and
# future radiation types) are added in `Radiations`; the exchanger is for radiations whose
# surface optics the interfaces read from it.
@inline kernel_radiation_properties(::Nothing, ::Nothing) = nothing

@inline function air_sea_interface_radiation_state(::Nothing, ::Nothing, i, j, k, grid, time)
    z = zero(eltype(grid))
    return (σ = z, α = z, ϵ = z, ℐꜜˢʷ = z, ℐꜜˡʷ = z)
end

@inline function air_sea_ice_interface_radiation_state(::Nothing, ::Nothing, i, j, k, grid, time)
    z = zero(eltype(grid))
    return (σ = z, α = z, ϵ = z, ℐꜜˢʷ = z, ℐꜜˡʷ = z)
end

@inline function air_land_interface_radiation_state(::Nothing, ::Nothing, i, j, k, grid, time)
    z = zero(eltype(grid))
    return AirLandRadiationState(z, z, z, z, z)
end

#####
##### Utilities
#####

# Optional kernel outputs: a `nothing` slot is skipped at compile time.
@inline maybe_write!(::Nothing, i, j, value) = nothing
@inline maybe_write!(field, i, j, value) = @inbounds field[i, j, 1] = value
@inline maybe_accumulate!(::Nothing, i, j, value) = nothing
@inline maybe_accumulate!(field, i, j, value) = @inbounds field[i, j, 1] += value

@kernel function _compute_fractional_indices!(indices_tuple, exchange_grid, source_grid, ℓx, ℓy)
    i, j = @index(Global, NTuple)
    kᴺ = size(exchange_grid, 3)
    X = _node(i, j, kᴺ + 1, exchange_grid, Center(), Center(), Face())
    if topology(source_grid) == (Flat, Flat, Flat)
        fractional_indices_ij = FractionalIndices(nothing, nothing, nothing)
    else
        fractional_indices_ij = FractionalIndices(X, source_grid, ℓx, ℓy, Center())
    end
    TX, TY, _ = topology(source_grid)
    Nx, Ny, _ = size(source_grid)
    Hx, Hy, _ = halo_size(source_grid)
    Sx, Sy, _ = worksize(exchange_grid)
    halo_column = (i < 1) | (i > Sx) | (j < 1) | (j > Sy)

    fi = indices_tuple.i
    fj = indices_tuple.j
    @inbounds begin
        if !isnothing(fi)
            fi[i, j, 1] = clamp_fractional_index(fractional_indices_ij.i, TX(), Nx, Hx, halo_column)
        end

        if !isnothing(fj)
            fj[i, j, 1] = clamp_fractional_index(fractional_indices_ij.j, TY(), Ny, Hy, halo_column)
        end
    end
end

function interface_kernel_parameters(grid)
    Sx, Sy, _ = worksize(grid)
    Sx == 1 && Sy == 1 && return KernelParameters(1:1, 1:1)

    TX, TY, _ = topology(grid)
    Hx, Hy, _ = halo_size(grid)
    x_range = (TX === Flat || Hx == 0) ? (1:Sx) : (0:Sx+1)
    y_range = (TY === Flat || Hy == 0) ? (1:Sy) : (0:Sy+1)
    return KernelParameters(x_range, y_range)
end

# Panel corners have no diagonal neighbor. Compute interior fluxes and rotate stresses across edges.
function interface_kernel_parameters(grid::ConformalCubedSphereGridOfSomeKind)
    Sx, Sy, _ = worksize(grid)
    return KernelParameters(1:Sx, 1:Sy)
end

fill_momentum_flux_halos!(grid, fluxes) = nothing

function fill_momentum_flux_halos!(::ConformalCubedSphereGridOfSomeKind, fluxes)
    fill_halo_regions!(fluxes.x_momentum, fluxes.y_momentum; signed=true)
    return nothing
end

# Halo columns read the component's own halo, so the index is held where interpolation can
# reach: `⌊f⌋` and `⌊f⌋ + 1` must both lie within `1 - H` and `N + H`.
@inline clamp_fractional_index(::Nothing, topo, N, H, halo_column) = nothing

@inline function clamp_fractional_index(fractional_index, topo, N, H, halo_column)
    FT = typeof(fractional_index)
    lowest = convert(FT, 1 - H)
    highest = prevfloat(convert(FT, N + H))
    clamped = halo_column & !(topo isa Periodic)
    return ifelse(clamped, clamp(fractional_index, lowest, highest), fractional_index)
end

# 2-D (surface) specialization of `DataWrangling.stateindex`, pinning k = 1
@inline state2dindex(a, i, j) = stateindex(a, i, j, 1)
@inline state2dindex(a, i, j, grid, time) = stateindex(a, i, j, 1, grid, time, (Center, Center, Nothing))

# Functions are resolved at the topmost center: a `Nothing` vertical location yields a two-tuple node.
@inline state2dindex(a::Function, i, j, grid, time) = stateindex(a, i, j, size(grid, 3), grid, time, (Center, Center, Center))

# Turbulent fluxes
include("roughness_lengths.jl")
include("moisture_stress.jl")
include("interface_states.jl")
include("dry_layer_humidity.jl")
include("stomatal_conductance.jl")
include("absorbed_par.jl")
include("canopy_conductance.jl")
include("canopy_air_space.jl")
include("compute_interface_state.jl")
include("similarity_theory_turbulent_fluxes.jl")
include("coefficient_based_turbulent_fluxes.jl")
include("nested_friction_velocity_solver.jl")

# State exchanger and interfaces
include("state_exchanger.jl")
include("surface_partition.jl")

# Sea ice-ocean heat flux formulations
include("friction_velocity.jl")
include("sea_ice_ocean_heat_flux_formulations.jl")
include("ice_ocean_interface_fluxes.jl")

include("component_interfaces.jl")
include("atmosphere_state_correction.jl")
include("atmosphere_interface_kernels.jl")
include("atmosphere_ocean_fluxes.jl")
include("atmosphere_sea_ice_fluxes.jl")
include("atmosphere_land_fluxes.jl")
include("tiled_land_interface.jl")
include("sea_ice_ocean_fluxes.jl")
include("surface_layer_diagnostics.jl")
include("checkpointing.jl")

end # module
