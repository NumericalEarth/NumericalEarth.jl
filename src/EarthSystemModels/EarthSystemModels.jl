module EarthSystemModels

abstract type AbstractPrescribedComponent end

export
    EarthSystemModel,
    AbstractPrescribedComponent,
    BoundaryPrescribedComponent,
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
    LandSurfaceEnergyBalance,
    AltitudeCorrection,
    AboveDisplacement,
    JarvisConductance,
    AbsorbedPhotosyntheticallyActiveRadiation,
    AtmosphereSurfaceFluxes,
    SeaIceOceanFluxes,
    WaterSurface,
    IceSurface,
    LandSurface,
    SimilarityTheoryFluxes,
    FixedIterations,
    ConvergenceStopCriteria,
    FixedPointSolver,
    NestedFrictionVelocitySolver,
    DefaultInterfaceSolver,
    CoefficientBasedFluxes,
    SkinTemperature,
    BulkTemperature,
    DiffusiveFlux,
    SoilConductiveFlux,
    EnergyBalanceTemperature,
    SoilSkinTemperature,
    InteriorDiffusivity,
    # Sea ice-ocean heat flux formulations
    IceBathHeatFlux,
    ThreeEquationHeatFlux,
    ZeroHeatContentMeltwater,
    InterfaceTemperatureMeltwater,
    # Friction velocity formulations
    MomentumBasedFrictionVelocity,
    default_stop_time,
    TotalWaterNormalization

using Accessors: setproperties
using ConservativeRegridding: ConservativeRegridding, Regridder, IntersectionGridOperator, regrid!
using ConservativeRegridding.SparseArrays: sparse, findnz
using Adapt: Adapt
using OffsetArrays: OffsetArray
using Dates: Dates
using KernelAbstractions: @kernel, @index
using Thermodynamics: Thermodynamics as AtmosphericThermodynamics

using Oceananigans: Oceananigans, AbstractModel, UpdateStateCallsite, prognostic_state, restore_prognostic_state!
using Oceananigans.Architectures: architecture, on_architecture, AbstractArchitecture, CPU, ReactantState
using Oceananigans.ImmersedBoundaries: labeled_indices, underlying_grid
using Oceananigans.OutputReaders: extract_field_time_series, update_field_time_series!
using Oceananigans.Units: Time
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Diagnostics: NaNChecker
using Oceananigans.AbstractOperations: KernelFunctionOperation, interpolate_operation
using Oceananigans.Fields: AbstractField, Center, Field, FractionalIndices, ZeroField, compute!, interior, interpolate, set!
using Oceananigans.Operators: extrinsic_vector, intrinsic_vector
using Oceananigans.Simulations: reset_clock!, Simulation
using Oceananigans.TimeSteppers: Clock, maybe_prepare_first_time_step!, reset!, tick!, time_step!, update_state!, reconcile_state!
using Oceananigans.Grids: AbstractGrid, Flat, Periodic, halo_size, surface_kernel_parameters, topology, total_size, x_domain, y_domain, ξnode, ηnode
using Oceananigans.Utils: foreach_element, foreach_name, getvalue, launch!, prettytime, SIGNATURES, TYPEDSIGNATURES

using ..NumericalEarth: UnstructuredSurfaceGrid, horizontally_extended_surface_kernel_parameters, intrinsic_frame_is_extrinsic,
                        same_horizontal_cells, GeometryOps, GI, GOCore, Trees

# Reactant does not support `stop_time`; it must stay `nothing` there.
default_stop_time(grid, clock) = default_stop_time(architecture(grid), clock)
default_stop_time(::AbstractArchitecture, clock) = clock.time isa Number ? Inf : Dates.DateTime(9999, 12, 31, 23, 59, 59)
default_stop_time(::ReactantState, clock) = nothing

include("components.jl")
include("boundary_prescribed_component.jl")

#####
##### The coupled model
#####

const default_gravitational_acceleration = Oceananigans.defaults.gravitational_acceleration
const default_freshwater_density = 1000 # kg m⁻³
const default_latent_heat_of_fusion = 334e3 # J kg⁻¹

include("InterfaceComputations/InterfaceComputations.jl")

using .InterfaceComputations
using .InterfaceComputations: interface_fluxes, 
                              interface_inputs, 
                              interface_outputs, 
                              interface_flux_names, 
                              radiates,
                              local_interface_formulation, 
                              derived_state,
                              validate_formulation,
                              prognostic_fields,
                              massless,
                              WaterSurface, 
                              LandSurface

include("exchange_grid.jl")
include("values_and_boundaries.jl")
include("interfaces.jl")
include("earth_system_model.jl")
include("time_step_earth_system_model.jl")
include("total_water_normalization.jl")

end # module
