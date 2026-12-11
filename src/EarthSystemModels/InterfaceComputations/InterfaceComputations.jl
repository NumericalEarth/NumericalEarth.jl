module InterfaceComputations

using Adapt: Adapt
using KernelAbstractions: @kernel, @index
using Oceananigans: Oceananigans, location, prognostic_state, restore_prognostic_state!
using Oceananigans.Architectures: architecture
using Oceananigans.Fields: AbstractField, Field, Face, Center, FractionalIndices, ZeroField
using Oceananigans.Grids: Flat, Periodic, halo_size, topology, _node
using Oceananigans.OutputReaders: FieldTimeSeries, cpu_interpolating_time_indices, update_field_time_series!
using Oceananigans.Simulations: Simulation
using Oceananigans.Utils: KernelParameters, worksize
using Oceananigans.Utils: SIGNATURES, TYPEDSIGNATURES

export
    AtmosphereSurfaceFluxes,
    SeaIceOceanFluxes,
    WaterSurface,
    IceSurface,
    LandSurface,
    SimilarityTheoryFluxes,
    FixedIterations,
    ConvergenceStopCriteria,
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
    AltitudeCorrection,
    JarvisConductance,
    AbsorbedPhotosyntheticallyActiveRadiation,
    # Sea ice-ocean heat flux formulations
    IceBathHeatFlux,
    ThreeEquationHeatFlux,
    # Friction velocity formulations
    MomentumBasedFrictionVelocity

using ...NumericalEarth: NumericalEarth, vector_component_boundary_conditions, same_horizontal_cells
using ..EarthSystemModels: EarthSystemModels,
                           default_gravitational_acceleration,
                           default_freshwater_density,
                           celsius_to_kelvin,
                           DegreesCelsius,
                           convert_to_kelvin,
                           convert_from_kelvin,
                           convert_to_celsius,
                           default_latent_heat_of_fusion,
                           molmass_dryair

using ...DataWrangling: DataWrangling, stateindex

#####
##### The point functions of a coupling formulation
#####

"""
    interface_fluxes(formulation, inputs, previous, point, Δt)

The outputs of `formulation` at one point, a `NamedTuple` of numbers, from `inputs` (the values of each side of the
exchange at that point, by role, e.g. `inputs.upper.temperature`), its `previous` outputs, the `point` itself (`λ, φ, t`) and the
time step `Δt`.
"""
function interface_fluxes end

"""
    interface_outputs(formulation)

The names of the outputs of `interface_fluxes` for `formulation`.
"""
function interface_outputs end

"""
$(SIGNATURES)

Whether the surface of `formulation` radiates: it has an albedo and an emissivity.
"""
radiates(formulation) = false

"""
    interface_inputs(formulation)

The names `interface_fluxes` reads for `formulation`, by role: `(upper = (...), lower = (...), base = (...))`.
"""
function interface_inputs end

"""
    interface_flux_names(formulation)

The outputs of `formulation` that are fluxes, weighted by area where a component receives them; its other outputs are
states.
"""
function interface_flux_names end

"""
    derived_state(formulation, component)

The values `formulation` derives from the storage of `component`, its lower partner, with its own parameters, by name (a
land formulation's soil saturation at the suction heads of its plant stress), presented with the state of `component`.
"""
derived_state(formulation, component) = NamedTuple()

"""
    validate_formulation(formulation, roles, grid)

Throw when `formulation` cannot act on the exchange `grid` with its partners' `roles` (each role's values on the exchange
grid); called once, when its coupling is built.
"""
validate_formulation(formulation, roles, grid) = nothing

"""
    local_interface_formulation(formulation, i, j, grid, time)

`formulation` with its spatially varying parameters (`Field`s and `FieldTimeSeries`, such as roughness lengths, leaf
area index or canopy albedos) replaced by their values at cell `(i, j)` and `time`.
"""
@inline local_interface_formulation(formulation, i, j, grid, time) = formulation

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

# Sea ice-ocean heat flux formulations
include("friction_velocity.jl")
include("sea_ice_ocean_heat_flux_formulations.jl")

# Formulations of the couplings
include("atmosphere_state_correction.jl")
include("atmosphere_surface_fluxes.jl")
include("atmosphere_land_fluxes.jl")
include("tiled_land_interface.jl")
include("sea_ice_ocean_fluxes.jl")
include("surface_layer_profiles.jl")

end # module
