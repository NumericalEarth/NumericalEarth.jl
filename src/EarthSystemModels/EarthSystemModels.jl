module EarthSystemModels

abstract type AbstractPrescribedComponent end

export
    EarthSystemModel,
    AbstractPrescribedComponent,
    BoundaryPrescribedComponent,
    OceanOnlyModel,
    OceanSeaIceModel,
    AtmosphereOceanModel,
    AtmosphereLandModel,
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
    SurfacePartition,
    SimilarityTheoryFluxes,
    FixedIterations,
    ConvergenceStopCriteria,
    FixedPointSolver,
    NestedFrictionVelocitySolver,
    DefaultInterfaceSolver,
    CoefficientBasedFluxes,
    FreezingLimitedOceanTemperature,
    SkinTemperature,
    BulkTemperature,
    DiffusiveFlux,
    SoilConductiveFlux,
    EnergyBalanceTemperature,
    SoilSkinTemperature,
    InteriorDiffusivity,
    compute_atmosphere_ocean_fluxes!,
    compute_atmosphere_sea_ice_fluxes!,
    compute_sea_ice_ocean_fluxes!,
    # Sea ice-ocean heat flux formulations
    IceBathHeatFlux,
    ThreeEquationHeatFlux,
    # Friction velocity formulations
    MomentumBasedFrictionVelocity,
    default_stop_time,
    TotalWaterNormalization

using ClimaSeaIce.SeaIceThermodynamics: melting_temperature
using ConservativeRegridding: ConservativeRegridding, Regridder, IntersectionGridOperator
using ConservativeRegridding.SparseArrays: sparse, findnz
using Dates: Dates
using KernelAbstractions: @kernel, @index
using Thermodynamics: Thermodynamics as AtmosphericThermodynamics

using Oceananigans: Oceananigans, AbstractModel, initialize!,
                    prognostic_state, restore_prognostic_state!
using Oceananigans.Architectures: architecture, AbstractArchitecture, ReactantState, CPU, on_architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Diagnostics: NaNChecker
using Oceananigans.DistributedComputations: Distributed
using Oceananigans.Fields: Field, ZeroField, interior
using Oceananigans.ImmersedBoundaries: underlying_grid
using Oceananigans.Simulations: reset_clock!, Simulation
using Oceananigans.TimeSteppers: Clock, reset!, tick!, time_step!, update_state!, reconcile_state!
using Oceananigans.Grids: Center, x_domain, y_domain
using Oceananigans.Utils: launch!, prettytime, SIGNATURES, TYPEDSIGNATURES

using ..NumericalEarth: UnstructuredGrid, same_horizontal_cells, GeometryOps, GI, GOCore, Trees

# Reactant does not support `stop_time`; it must stay `nothing` there.
default_stop_time(grid, clock) = default_stop_time(architecture(grid), clock)
default_stop_time(::AbstractArchitecture, clock) = clock.time isa Number ? Inf : Dates.DateTime(9999, 12, 31, 23, 59, 59)
default_stop_time(::ReactantState, clock) = nothing
default_stop_time(::Distributed{<:ReactantState}, clock) = nothing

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

include("exchange_grid.jl")
include("earth_system_model.jl")
include("time_step_earth_system_model.jl")
include("total_water_normalization.jl")

#####
#####  Fallbacks for no-interface models
#####

using .InterfaceComputations: ComponentInterfaces, AtmosphereInterface, SeaIceOceanInterface

const NoSeaIceInterface = ComponentInterfaces{<:AtmosphereInterface,  <:Nothing, <:Nothing}
const NoOceanInterface  = ComponentInterfaces{<:Nothing, <:AtmosphereInterface,  <:Nothing}
const NoAtmosInterface  = ComponentInterfaces{<:Nothing, <:Nothing, <:SeaIceOceanInterface}
const NoInterface       = ComponentInterfaces{<:Nothing, <:Nothing, <:Nothing}

const NoSeaIceInterfaceModel = EarthSystemModel{R, A, L, I, O, <:NoSeaIceInterface} where {R, A, L, I, O}
const NoAtmosInterfaceModel  = EarthSystemModel{R, A, L, I, O, <:NoAtmosInterface}  where {R, A, L, I, O}
const NoOceanInterfaceModel  = EarthSystemModel{R, A, L, I, O, <:NoOceanInterface}  where {R, A, L, I, O}
const NoInterfaceModel       = EarthSystemModel{R, A, L, I, O, <:NoInterface}       where {R, A, L, I, O}

InterfaceComputations.compute_atmosphere_sea_ice_fluxes!(::NoSeaIceInterfaceModel) = nothing
InterfaceComputations.compute_sea_ice_ocean_fluxes!(::NoSeaIceInterfaceModel)      = nothing

InterfaceComputations.compute_atmosphere_ocean_fluxes!(::NoAtmosInterfaceModel)   = nothing
InterfaceComputations.compute_atmosphere_sea_ice_fluxes!(::NoAtmosInterfaceModel) = nothing
InterfaceComputations.compute_atmosphere_land_fluxes!(::NoAtmosInterfaceModel) = nothing

InterfaceComputations.compute_atmosphere_ocean_fluxes!(::NoOceanInterfaceModel) = nothing
InterfaceComputations.compute_sea_ice_ocean_fluxes!(::NoOceanInterfaceModel)    = nothing

# `NoInterface` means atmosphere-ocean / atmosphere-sea-ice / sea-ice-ocean
# are all absent. The atmosphere-land interface may still be present
# (e.g. an `AtmosphereLandModel` with ocean = sea_ice = nothing), so we
# explicitly do *not* fall back `compute_atmosphere_land_fluxes!` here —
# its own Nothing dispatch handles the missing-AL-interface case.
InterfaceComputations.compute_atmosphere_ocean_fluxes!(::NoInterfaceModel)   = nothing
InterfaceComputations.compute_atmosphere_sea_ice_fluxes!(::NoInterfaceModel) = nothing
InterfaceComputations.compute_sea_ice_ocean_fluxes!(::NoInterfaceModel)      = nothing

end # module
