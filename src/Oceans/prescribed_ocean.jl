using Oceananigans.Architectures: architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.OutputReaders: update_field_time_series!, FieldTimeSeries, TimeSeriesInterpolation
using Oceananigans.TimeSteppers: Clock, tick!, update_state!
using Oceananigans.Units: Time
using Oceananigans.Utils: launch!, prettysummary, prettytime
using KernelAbstractions: @kernel, @index
using NumericalEarth.EarthSystemModels: AbstractPrescribedComponent

"""
    PrescribedOcean(grid, times=[zero(grid)];
                    density = 1025,
                    heat_capacity = 4000,
                    clock = Clock{FT}(time=0),
                    sea_surface_temperature = default_prescribed_sst(grid, times),
                    sea_surface_salinity = default_prescribed_sss(grid, times),
                    velocities = default_prescribed_velocities(grid, times))

A prescribed ocean component for `EarthSystemModel` with sea surface
temperature, salinity, and velocities prescribed as `FieldTimeSeries`.

The ocean state does not evolve in response to surface fluxes — it follows
the prescribed data. Surface fluxes are still computed so the atmosphere
feels the ocean.

Arguments
=========

- `grid`: An Oceananigans grid for the ocean domain.
- `times`: Time instances for the prescribed data. Default: `[zero(grid)]` (constant).

Keyword Arguments
=================

- `density`: Seawater density in kg/m³. Default: 1025.
- `heat_capacity`: Seawater specific heat capacity in J/(kg·K). Default: 4000.
- `clock`: Clock for tracking ocean time. Default: `Clock{FT}(time=0)`.
- `sea_surface_temperature`: `FieldTimeSeries` for SST.
- `sea_surface_salinity`: `FieldTimeSeries` for SSS.
- `velocities`: `NamedTuple` of `FieldTimeSeries` for `(u, v)`.
- `area_fraction`: The share of each cell the ocean covers, `ℵᵒᶜ` (a number or a field). Default: 1.
"""
mutable struct PrescribedOcean{FT, G, C, T, S, U, TI, R, HC, A} <: AbstractPrescribedComponent
    grid :: G
    clock :: C
    sea_surface_temperature :: T
    sea_surface_salinity :: S
    velocities :: U
    times :: TI
    density :: R
    heat_capacity :: HC
    area_fraction :: A

    function PrescribedOcean{FT}(grid::G, clock::C, sst::T, sss::S, u::U, times::TI, ρ::R, cp::HC, ℵ::A) where {FT, G, C, T, S, U, TI, R, HC, A}
        return new{FT, G, C, T, S, U, TI, R, HC, A}(grid, clock, sst, sss, u, times, ρ, cp, ℵ)
    end
end

function default_prescribed_sst(grid, times)
    return FieldTimeSeries{Center, Center, Nothing}(grid, times)
end

function default_prescribed_sss(grid, times)
    sss = FieldTimeSeries{Center, Center, Nothing}(grid, times)
    parent(sss) .= 35
    return sss
end

function default_prescribed_velocities(grid, times)
    u = FieldTimeSeries{Center, Center, Nothing}(grid, times)
    v = FieldTimeSeries{Center, Center, Nothing}(grid, times)
    return (; u, v)
end

function PrescribedOcean(grid, times=[zero(grid)];
                         FT = eltype(grid),
                         density = 1025,
                         heat_capacity = 4000,
                         clock = Clock{FT}(time=0),
                         sea_surface_temperature = default_prescribed_sst(grid, times),
                         sea_surface_salinity = default_prescribed_sss(grid, times),
                         velocities = default_prescribed_velocities(grid, times),
                         area_fraction = 1)

    ocean = PrescribedOcean{FT}(grid,
                                clock,
                                sea_surface_temperature,
                                sea_surface_salinity,
                                velocities,
                                times,
                                convert(FT, density),
                                convert(FT, heat_capacity),
                                field((Center(), Center(), nothing), convert_if_number(FT, area_fraction), grid))

    fill_prescribed_halo_regions!(ocean)

    return ocean
end

Grids.grid(ocean::PrescribedOcean) = ocean.grid

function Oceananigans.set!(ocean::PrescribedOcean; T=nothing, S=nothing, u=nothing, v=nothing)
    !isnothing(T) && set!(ocean.sea_surface_temperature, T)
    !isnothing(S) && set!(ocean.sea_surface_salinity, S)
    !isnothing(u) && set!(ocean.velocities.u, u)
    !isnothing(v) && set!(ocean.velocities.v, v)
    fill_prescribed_halo_regions!(ocean)
    return nothing
end

# Its values are read at neighboring cells when centered, so their halos are filled whenever the data is set; a
# partly-in-memory series fills its own halos each time it loads a new window.
function fill_prescribed_halo_regions!(ocean::PrescribedOcean)
    fill_halo_regions!(ocean.sea_surface_temperature)
    fill_halo_regions!(ocean.sea_surface_salinity)
    fill_halo_regions!(ocean.velocities.u)
    fill_halo_regions!(ocean.velocities.v)
    return nothing
end

function Base.summary(ocean::PrescribedOcean{FT}) where FT
    A = nameof(typeof(architecture(Grids.grid(ocean))))
    G = nameof(typeof(Grids.grid(ocean)))
    Nt = length(ocean.times)
    return string("PrescribedOcean{$FT, $A, $G}",
                  "(Nt = ", Nt, ")")
end

function Base.show(io::IO, ocean::PrescribedOcean)
    print(io, summary(ocean), "\n",
          "├── grid: ", summary(Grids.grid(ocean)), "\n",
          "├── times: ", prettysummary(ocean.times), "\n",
          "├── density: ", prettysummary(ocean.density), "\n",
          "└── heat_capacity: ", prettysummary(ocean.heat_capacity))
end

Base.eltype(::PrescribedOcean{FT}) where FT = FT

#####
##### What the prescribed ocean presents: its time series at its clock's time
#####

function EarthSystemModels.adopt_clock(ocean::PrescribedOcean{FT}, clock) where FT
    new_clock = EarthSystemModels.matching_clock(ocean.clock, clock)
    isnothing(new_clock) && return ocean
    EarthSystemModels.warn_clock_coercion(ocean, new_clock)
    return PrescribedOcean{FT}(Grids.grid(ocean),
                               new_clock,
                               ocean.sea_surface_temperature,
                               ocean.sea_surface_salinity,
                               ocean.velocities,
                               ocean.times,
                               ocean.density,
                               ocean.heat_capacity,
                               ocean.area_fraction)
end

reference_density(ocean::PrescribedOcean) = ocean.density
heat_capacity(ocean::PrescribedOcean)     = ocean.heat_capacity

EarthSystemModels.surface_state(ocean::PrescribedOcean) =
    merge((temperature = TimeSeriesInterpolation(ocean.sea_surface_temperature, ocean.grid; ocean.clock),
           salinity    = TimeSeriesInterpolation(ocean.sea_surface_salinity,    ocean.grid; ocean.clock),
           x_velocity  = TimeSeriesInterpolation(ocean.velocities.u,            ocean.grid; ocean.clock),
           y_velocity  = TimeSeriesInterpolation(ocean.velocities.v,            ocean.grid; ocean.clock)),
          ocean_constants(ocean),
          (temperature_units = DegreesKelvin(),
           area_fraction     = ocean.area_fraction))

#####
##### Time stepping — update FieldTimeSeries backends, tick the clock
#####

function Oceananigans.TimeSteppers.time_step!(ocean::PrescribedOcean, Δt)
    tick!(ocean.clock, Δt)
    update_state!(ocean)
    return nothing
end

function Oceananigans.TimeSteppers.update_state!(ocean::PrescribedOcean)
    time = Time(ocean.clock.time)
    update_field_time_series!(ocean.sea_surface_temperature, time)
    update_field_time_series!(ocean.sea_surface_salinity, time)
    update_field_time_series!(ocean.velocities.u, time)
    update_field_time_series!(ocean.velocities.v, time)
    return nothing
end

#####
##### Checkpointing
#####

Oceananigans.prognostic_state(ocean::PrescribedOcean) = (; clock = Oceananigans.prognostic_state(ocean.clock))

function Oceananigans.restore_prognostic_state!(ocean::PrescribedOcean, state)
    Oceananigans.restore_prognostic_state!(ocean.clock, state.clock)
    update_state!(ocean)
    return ocean
end

Oceananigans.restore_prognostic_state!(ocean::PrescribedOcean, ::Nothing) = ocean
