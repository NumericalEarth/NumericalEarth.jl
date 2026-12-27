using ClimaSeaIce: ClimaSeaIce, SeaIceModel, PhaseTransitions, ConductiveFlux,
                   sea_ice_slab_thermodynamics, snow_slab_thermodynamics,
                   default_sea_ice_boundary_conditions
using ClimaSeaIce.SeaIceThermodynamics.HeatBoundaryConditions: PrescribedTemperature
using ClimaSeaIce.SeaIceThermodynamics: IceWaterThermalEquilibrium, IceSnowConductiveFlux
using ClimaSeaIce.SeaIceDynamics: SplitExplicitSolver, SemiImplicitStress, SeaIceMomentumEquation, StressBalanceFreeDrift, LandfastBasalStress, maybe_extended_grid
using ClimaSeaIce.Rheologies: ElastoViscoPlasticRheology
using Oceananigans.OrthogonalSphericalShellGrids: TripolarGridOfSomeKind

using ..NumericalEarth: vector_component_boundary_conditions
using ..Oceans: reference_density

default_rotation_rate = Oceananigans.defaults.planet_rotation_rate

ocean_reference_density(ocean)     = reference_density(ocean)
ocean_reference_density(::Nothing) = 1026.0

# No slip is a zero-value condition on the immersed boundary; free slip leaves the wall stress-free
velocity_boundary_conditions(grid, location, ::Val{:no_slip})   = velocity_boundary_conditions(grid, location, Val(:free_slip))
velocity_boundary_conditions(grid, location, ::Val{:free_slip}) = correct_tripolar_bcs(grid, FieldBoundaryConditions(grid, location))
velocity_boundary_conditions(grid::ImmersedBoundaryGrid, location, ::Val{:no_slip}) = correct_tripolar_bcs(grid, FieldBoundaryConditions(grid, location; immersed = ValueBoundaryCondition(0)))

function sea_ice_velocity_boundary_conditions(grid, lateral_boundary_condition)
    slip = Val(lateral_boundary_condition)
    u = velocity_boundary_conditions(grid, (Face(), Center(), nothing), slip)
    v = velocity_boundary_conditions(grid, (Center(), Face(), nothing), slip)
    return (; u, v)
end

function default_snow_thermodynamics(grid; itd_shape = nothing)
    FT = eltype(grid)
    snow_conductivity = FT(0.31)
    snow_surface_temperature = Field{Center, Center, Nothing}(grid)
    top_heat_boundary_condition = PrescribedTemperature(snow_surface_temperature.data)
    return snow_slab_thermodynamics(grid; conductivity = snow_conductivity, itd_shape, top_heat_boundary_condition)
end

# Sea-ice velocities flip sign across the tripolar fold
correct_tripolar_bcs(grid, bcs) = bcs

function correct_tripolar_bcs(grid::TripolarGridOfSomeKind, bcs)
    if bcs.north isa BoundaryCondition && bcs.north.classification isa Zipper
        north = BoundaryCondition(bcs.north.classification, - bcs.north.condition)
        bcs = FieldBoundaryConditions(bcs.west, bcs.east, bcs.south, north, bcs.bottom, bcs.top, bcs.immersed)
    end
    return bcs
end

"""
$(SIGNATURES)

Construct a sea ice simulation with the given grid and optional ocean simulation.
The sea ice model is configured with a slab thermodynamics, Elasto-Visco-Plastic rheology,
and a forward Euler time stepper by default. The thermodynamics
include conductive internal heat flux, and the option to specify top and bottom heat
boundary conditions. The dynamics include a semi-implicit ocean stress formulation,
with the option to specify a free drift velocity.

Arguments
=========
- `grid`: the grid on which to build the sea ice model
- `ocean`: optional ocean simulation whose constants the ice's drag uses (its reference density and Coriolis); the
           coupler gives the ice the ocean's velocity, salinity and surface height

Keyword Arguments
=================
- `clock`: Clock for the underlying model. Defaults to `Clock(grid)`, a numeric clock starting at `time = 0`.
  Pass a `DateTime`-based clock to step the simulation in calendar time (e.g. when coupling).
- `stop_time`: Stop time for the simulation. Defaults to `Inf` for numeric clocks, or
  `DateTime(9999, 12, 31, 23, 59, 59)` for `DateTime` clocks. On Reactant architectures it defaults to `nothing`, since
  Reactant does not support `stop_time`.
- `Δt`: time step for the sea ice simulation
- `ice_salinity`: salinity of the sea ice (psu)
- `advection`: optional advection scheme for the sea ice model; if `nothing` (default), no advection
               is applied and only thermodynamics evolve the sea ice state
- `tracers`: optional tracers to include in the sea ice model
- `ice_heat_capacity`: heat capacity of the sea ice (J kg⁻¹ K⁻¹)
- `ice_consolidation_thickness`: thickness threshold for sea ice consolidation (m)
- `sea_ice_density`: density of the sea ice (kg m⁻³)
- `snow_density`: density of the snow (kg m⁻³)
- `lateral_boundary_condition`: `:no_slip` (default) sets the ice velocity to zero on immersed
                                lateral boundaries, arresting ice against coastlines and through
                                narrow channels; `:free_slip` leaves them stress-free
- `dynamics`: sea ice dynamics model to use (default is `sea_ice_dynamics(grid, ocean)`)
- `bottom_heat_boundary_condition`: heat boundary condition at the ice-ocean interface (default
                                    is `IceWaterThermalEquilibrium` with the ocean surface salinity it receives)
- `top_heat_boundary_condition`: heat boundary condition at the ice-atmosphere interface (default
                                 is a prescribed temperature calculated in the flux computation)
- `timestepper`: time stepper to use for the sea ice model (default is `:ForwardEuler`)
- `phase_transitions`: phase transition properties for the sea ice (default is a `PhaseTransitions`
                       with specified heat capacity and density)
- `conductivity`: thermal conductivity for the internal heat flux (W m⁻¹ K⁻¹)
- `internal_heat_flux`: internal heat flux formulation for the sea ice (default is a
                        `ConductiveFlux` with specified conductivity)
- `snow_thermodynamics`: thermodynamics for the snow layer (default is a slab thermodynamics with
                         specified conductivity and prescribed temperature)
- `boundary_conditions`: `NamedTuple` of boundary conditions for the sea ice prognostic fields,
                         e.g. `(; h = h_bcs, ℵ = ℵ_bcs)` for open boundaries on regional grids.
                         Conditions for `u` or `v` replace those set by `lateral_boundary_condition`.
"""
function sea_ice_simulation(grid, ocean=nothing;
                            clock = Clock(grid),
                            stop_time = default_stop_time(grid, clock),
                            Δt = 5minutes,
                            ice_salinity = 4, # psu
                            advection = nothing,
                            tracers = (),
                            ice_heat_capacity = 2100, # J kg⁻¹ K⁻¹
                            ice_consolidation_thickness = 0.05, # m
                            sea_ice_density = 900, # kg m⁻³
                            snow_density = 330, # kg m⁻³
                            lateral_boundary_condition = :no_slip,
                            dynamics = sea_ice_dynamics(grid, ocean),
                            bottom_heat_boundary_condition = nothing,
                            top_heat_boundary_condition = nothing,
                            timestepper = :ForwardEuler,
                            phase_transitions = PhaseTransitions(eltype(grid);
                                                                 heat_capacity=ice_heat_capacity,
                                                                 density=sea_ice_density),
                            conductivity = 2, # W m⁻¹ K⁻¹
                            internal_heat_flux = ConductiveFlux(; conductivity),
                            snow_thermodynamics = default_snow_thermodynamics(grid),
                            boundary_conditions = NamedTuple())

    # Build consistent boundary conditions for the ice model:
    # - bottom -> flux boundary condition
    # - top -> prescribed temperature boundary condition (calculated in the flux computation)

    if isnothing(top_heat_boundary_condition)
        top_surface_temperature = Field{Center, Center, Nothing}(grid)
        top_heat_boundary_condition = PrescribedTemperature(top_surface_temperature.data)
    end

    # The salinity of the ocean below, received at each coupling point.
    if isnothing(bottom_heat_boundary_condition)
        bottom_heat_boundary_condition = IceWaterThermalEquilibrium(Field{Center, Center, Nothing}(grid))
    end

    ice_thermodynamics = sea_ice_slab_thermodynamics(grid;
                                                     internal_heat_flux,
                                                     top_heat_boundary_condition,
                                                     bottom_heat_boundary_condition)

    bottom_heat_flux = Field{Center, Center, Nothing}(grid)
    top_heat_flux    = Field{Center, Center, Nothing}(grid)
    snowfall         = Field{Center, Center, Nothing}(grid)
    sublimation      = Field{Center, Center, Nothing}(grid)

    velocity_bcs = sea_ice_velocity_boundary_conditions(grid, lateral_boundary_condition)
    boundary_conditions = merge(velocity_bcs, boundary_conditions)

    # Build the sea ice model
    sea_ice_model = SeaIceModel(grid;
                                clock,
                                ice_salinity,
                                advection,
                                tracers,
                                ice_consolidation_thickness,
                                sea_ice_density,
                                snow_density,
                                phase_transitions,
                                ice_thermodynamics,
                                snow_thermodynamics,
                                snowfall,
                                sublimation,
                                dynamics,
                                timestepper,
                                bottom_heat_flux,
                                boundary_conditions,
                                top_heat_flux)

    verbose = false
    sea_ice = Simulation(sea_ice_model; Δt, stop_time, verbose)

    return sea_ice
end

default_coriolis(ocean::Simulation) = ocean.model.coriolis
default_coriolis(ocean) = HydrostaticSphericalCoriolis(; rotation_rate=default_rotation_rate)

function sea_ice_dynamics(grid, ocean=nothing;
                          sea_ice_ocean_drag_coefficient = 5.5e-3,
                          basal_stress = LandfastBasalStress(eltype(grid)),
                          rheology = ElastoViscoPlasticRheology(),
                          coriolis = default_coriolis(ocean),
                          free_drift = nothing,
                          ocean_reference_density = ocean_reference_density(ocean),
                          solver = SplitExplicitSolver(grid; substeps=150))

    FT = eltype(grid)
    sea_ice_ocean_drag_coefficient = convert(FT, sea_ice_ocean_drag_coefficient)
    ρₑ = convert(FT, ocean_reference_density)

    # The velocity and surface height of the ocean below, received at each coupling point.
    uₑ = Field{Face, Center, Nothing}(grid; boundary_conditions = vector_component_boundary_conditions(grid, (Face(), Center(), nothing)))
    vₑ = Field{Center, Face, Nothing}(grid; boundary_conditions = vector_component_boundary_conditions(grid, (Center(), Face(), nothing)))
    η  = Field{Center, Center, Nothing}(grid)

    τo = SemiImplicitStress(; uₑ, vₑ, Cᴰ=sea_ice_ocean_drag_coefficient, ρₑ)

    velocity_grid = maybe_extended_grid(solver, grid)

    τua = Field{Face, Center, Nothing}(velocity_grid, boundary_conditions = default_sea_ice_boundary_conditions(velocity_grid, :u))
    τva = Field{Center, Face, Nothing}(velocity_grid, boundary_conditions = default_sea_ice_boundary_conditions(velocity_grid, :v))

    if isnothing(free_drift)
        free_drift = StressBalanceFreeDrift((u=τua, v=τva), τo)
    end

    return SeaIceMomentumEquation(velocity_grid;
                                  coriolis,
                                  top_momentum_stress = (u=τua, v=τva),
                                  bottom_momentum_stress = τo,
                                  basal_stress,
                                  rheology,
                                  free_drift,
                                  ocean_surface_height = η,
                                  solver)
end
