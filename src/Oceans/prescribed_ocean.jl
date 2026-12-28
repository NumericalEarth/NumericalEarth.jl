using Oceananigans.Architectures: CPU, architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Fields: Field
using Oceananigans.OutputReaders: Clamp, update_field_time_series!, FieldTimeSeries, cpu_interpolating_time_indices
using Oceananigans.TimeSteppers: Clock, tick!, update_state!
using Oceananigans.Units: Time
using Oceananigans.Utils: launch!, prettysummary, prettytime
using KernelAbstractions: @kernel, @index
using NumericalEarth.DataWrangling: BoundingBox, Metadata, bracketing_dates, default_download_directory
using NumericalEarth.EarthSystemModels: AbstractPrescribedComponent, default_prescribed_clock

mutable struct PrescribedOcean{FT, G, C, T, S, U, E, SF, TI, R, HC} <: AbstractPrescribedComponent
    grid :: G
    clock :: C
    temperature :: T
    salinity :: S
    velocities :: U
    free_surface :: E
    surface_fields :: SF
    times :: TI
    density :: R
    heat_capacity :: HC

    function PrescribedOcean{FT}(grid::G, clock::C, temperature::T, salinity::S, u::U, η::E, surface_fields::SF, times::TI, ρ::R, cp::HC) where {FT, G, C, T, S, U, E, SF, TI, R, HC}
        return new{FT, G, C, T, S, U, E, SF, TI, R, HC}(grid, clock, temperature, salinity, u, η, surface_fields, times, ρ, cp)
    end
end

# The top level of the prescribed state at the ocean clock, which the surface accessors return
function prescribed_surface_fields(grid)
    surface_field() = Field{Center, Center, Nothing}(grid)
    return (T = surface_field(), S = surface_field(), u = surface_field(), v = surface_field())
end

# Surface fields on a single-level grid, volumetric ones on a grid that resolves the vertical
prescribed_ocean_location(grid) = (Center, Center, size(grid, 3) > 1 ? Center : Nothing)

function default_prescribed_temperature(grid, times)
    LX, LY, LZ = prescribed_ocean_location(grid)
    return FieldTimeSeries{LX, LY, LZ}(grid, times)
end

function default_prescribed_salinity(grid, times)
    LX, LY, LZ = prescribed_ocean_location(grid)
    S = FieldTimeSeries{LX, LY, LZ}(grid, times)
    parent(S) .= 35
    return S
end

function default_prescribed_velocities(grid, times)
    LX, LY, LZ = prescribed_ocean_location(grid)
    u = FieldTimeSeries{LX, LY, LZ}(grid, times)
    v = FieldTimeSeries{LX, LY, LZ}(grid, times)
    return (; u, v)
end

# Only a volumetric ocean, which may parent a nest, needs its free surface.
default_prescribed_free_surface(grid, times) =
    size(grid, 3) > 1 ? FieldTimeSeries{Center, Center, Nothing}(grid, times) : nothing

"""
    PrescribedOcean(grid, times=[zero(grid)];
                    density = 1025,
                    heat_capacity = 4000,
                    clock = Clock{FT}(time=0),
                    temperature  = default_prescribed_temperature(grid, times),
                    salinity     = default_prescribed_salinity(grid, times),
                    velocities   = default_prescribed_velocities(grid, times),
                    free_surface = default_prescribed_free_surface(grid, times))

A prescribed ocean component for `EarthSystemModel` with temperature, salinity, and velocities prescribed as
`FieldTimeSeries`: surface fields on a single-level `grid`, and full-depth fields with a free surface on a `grid` that
resolves the vertical, as the parent of [`nested_ocean_model`](@ref).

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
- `clock`: Clock for tracking ocean time. Default: `Clock{FT}(time=0)`, or a calendar clock at the
           first sample when `times` are `DateTime`s.
- `temperature`: `FieldTimeSeries` for the temperature.
- `salinity`: `FieldTimeSeries` for the salinity.
- `velocities`: `NamedTuple` of `FieldTimeSeries` for `(u, v)`.
- `free_surface`: `FieldTimeSeries` for the sea surface height, or `nothing`. Default: a series on a volumetric `grid`.
"""
function PrescribedOcean(grid, times=[zero(grid)];
                         FT = eltype(grid),
                         density = 1025,
                         heat_capacity = 4000,
                         clock = default_prescribed_clock(times, Clock{FT}(time=0)),
                         temperature  = default_prescribed_temperature(grid, times),
                         salinity     = default_prescribed_salinity(grid, times),
                         velocities   = default_prescribed_velocities(grid, times),
                         free_surface = default_prescribed_free_surface(grid, times))

    ocean = PrescribedOcean{FT}(grid,
                                clock,
                                temperature,
                                salinity,
                                velocities,
                                free_surface,
                                prescribed_surface_fields(grid),
                                times,
                                convert(FT, density),
                                convert(FT, heat_capacity))

    fill_prescribed_halo_regions!(ocean)
    interpolate_prescribed_state!(ocean.surface_fields, ocean)

    return ocean
end

"""
$(TYPEDSIGNATURES)

Return a volumetric [`PrescribedOcean`](@ref NumericalEarth.Oceans.PrescribedOcean) holding `dataset`'s temperature,
salinity, velocities and sea surface height over `region` (a `BoundingBox`) at `dates`, on the dataset's native grid.
"""
function PrescribedOcean(region::BoundingBox, dates, dataset;
                         architecture = CPU(),
                         dir = default_download_directory(dataset),
                         time_indices_in_memory = 2,
                         time_indexing = Clamp(),
                         kw...)

    native_dates = bracketing_dates(dataset, :temperature, dates)
    start_time = first(dates)

    metadata(name) = Metadata(name; dataset, dates = native_dates, region, dir)
    series(name) = FieldTimeSeries(metadata(name), architecture; time_indices_in_memory, time_indexing, start_time)

    T = series(:temperature)
    S = series(:salinity)
    u = series(:u_velocity)
    v = series(:v_velocity)
    η = series(:free_surface)

    FT = eltype(T.grid)

    return PrescribedOcean(T.grid, T.times;
                           clock = Clock{FT}(time = 0),
                           temperature = T,
                           salinity = S,
                           velocities = (; u, v),
                           free_surface = η,
                           kw...)
end

Grids.grid(ocean::PrescribedOcean) = ocean.grid

function Oceananigans.set!(ocean::PrescribedOcean; T=nothing, S=nothing, u=nothing, v=nothing, η=nothing)
    !isnothing(T) && set!(ocean.temperature, T)
    !isnothing(S) && set!(ocean.salinity, S)
    !isnothing(u) && set!(ocean.velocities.u, u)
    !isnothing(v) && set!(ocean.velocities.v, v)
    !isnothing(η) && set!(ocean.free_surface, η)
    fill_prescribed_halo_regions!(ocean)
    interpolate_prescribed_state!(ocean.surface_fields, ocean)
    return nothing
end

# The exchanger reads the halo columns straight out of the time series (see
# `interpolate_prescribed_state!`), so their halos must be valid. Fill them whenever the data is
# set; a partly-in-memory series fills its own halos each time it loads a new window.
function fill_prescribed_halo_regions!(ocean::PrescribedOcean)
    fill_halo_regions!(ocean.temperature)
    fill_halo_regions!(ocean.salinity)
    fill_halo_regions!(ocean.velocities.u)
    fill_halo_regions!(ocean.velocities.v)
    isnothing(ocean.free_surface) || fill_halo_regions!(ocean.free_surface)
    return nothing
end

function Base.summary(ocean::PrescribedOcean{FT}) where FT
    A = nameof(typeof(architecture(ocean.grid)))
    G = nameof(typeof(ocean.grid))
    Nt = length(ocean.times)
    return string("PrescribedOcean{$FT, $A, $G}",
                  "(Nt = ", Nt, ")")
end

function Base.show(io::IO, ocean::PrescribedOcean)
    print(io, summary(ocean), "\n",
          "├── grid: ", summary(ocean.grid), "\n",
          "├── times: ", prettysummary(ocean.times), "\n",
          "├── density: ", prettysummary(ocean.density), "\n",
          "└── heat_capacity: ", prettysummary(ocean.heat_capacity))
end

Base.eltype(::PrescribedOcean{FT}) where FT = FT

#####
##### EarthSystemModels interface
#####

EarthSystemModels.is_sea_ice_component(::PrescribedOcean) = false

function EarthSystemModels.adopt_clock(ocean::PrescribedOcean{FT}, clock) where FT
    new_clock = EarthSystemModels.matching_clock(ocean.clock, clock)
    isnothing(new_clock) && return ocean
    EarthSystemModels.warn_clock_coercion(ocean, new_clock)
    new_ocean = PrescribedOcean{FT}(ocean.grid,
                                    new_clock,
                                    ocean.temperature,
                                    ocean.salinity,
                                    ocean.velocities,
                                    ocean.free_surface,
                                    ocean.surface_fields,
                                    ocean.times,
                                    ocean.density,
                                    ocean.heat_capacity)
    interpolate_prescribed_state!(new_ocean.surface_fields, new_ocean)
    return new_ocean
end

EarthSystemModels.reference_density(ocean::PrescribedOcean) = ocean.density
EarthSystemModels.heat_capacity(ocean::PrescribedOcean) = ocean.heat_capacity
EarthSystemModels.temperature_units(::PrescribedOcean) = DegreesKelvin()

EarthSystemModels.ocean_temperature(ocean::PrescribedOcean) = ocean.temperature
EarthSystemModels.ocean_salinity(ocean::PrescribedOcean) = ocean.salinity
EarthSystemModels.ocean_surface_temperature(ocean::PrescribedOcean) = ocean.surface_fields.T
EarthSystemModels.ocean_surface_salinity(ocean::PrescribedOcean) = ocean.surface_fields.S
EarthSystemModels.ocean_surface_velocities(ocean::PrescribedOcean) = ocean.surface_fields.u, ocean.surface_fields.v

#####
##### InterfaceComputations interface
#####

function EarthSystemModels.InterfaceComputations.ComponentExchanger(ocean::PrescribedOcean, exchange_grid)
    grid = ocean.grid
    T = CenterField(grid)
    S = CenterField(grid)
    u = CenterField(grid)
    v = CenterField(grid)

    state = (; u, v, T, S)
    interpolate_prescribed_state!(state, ocean)

    return ComponentExchanger(state, nothing)
end

EarthSystemModels.InterfaceComputations.net_fluxes(ocean::PrescribedOcean) = nothing
EarthSystemModels.InterfaceComputations.biogeochemical_interface(exchanger, ::PrescribedOcean; kwargs...) = NamedTuple()

EarthSystemModels.interpolate_state!(exchanger, grid, ocean::PrescribedOcean, coupled_model) =
    interpolate_prescribed_state!(exchanger.state, ocean)

# Read each series at the ocean clock, linearly interpolating between the two snapshots that bracket it, into `state`'s top level.
# The interface flux kernels run over the halo columns too (`interface_kernel_parameters` spans 0:N+1), and
# the atmosphere's face-centered momentum fluxes average them into the first interior face, so the
# interpolation covers those columns rather than leaving them at zero (#754).
function interpolate_prescribed_state!(state, ocean::PrescribedOcean)
    Tᵒ = ocean.temperature
    Sᵒ = ocean.salinity
    uᵒ, vᵒ = ocean.velocities

    grid = ocean.grid
    arch = architecture(grid)
    t = ocean.clock.time
    interpolator(fts) = cpu_interpolating_time_indices(arch, fts.times, fts.time_indexing, t)

    # The surface is the top level: the only level of a surface series, the last of a volumetric one
    kᴺ = size(Tᵒ, 3)
    kˢ = size(state.T, 3)

    launch!(arch, grid, interface_kernel_parameters(grid), _interpolate_prescribed_ocean_state!,
            state.T, state.S, state.u, state.v,
            Tᵒ, Sᵒ, uᵒ, vᵒ, kᴺ, kˢ,
            interpolator(Tᵒ), interpolator(Sᵒ), interpolator(uᵒ), interpolator(vᵒ))

    return nothing
end

@kernel function _interpolate_prescribed_ocean_state!(T, S, u, v, Tᵒ, Sᵒ, uᵒ, vᵒ, kᴺ, kˢ, τT, τS, τu, τv)
    i, j = @index(Global, NTuple)
    @inbounds begin
        T[i, j, kˢ] = Tᵒ[i, j, kᴺ, τT]
        S[i, j, kˢ] = Sᵒ[i, j, kᴺ, τS]
        u[i, j, kˢ] = uᵒ[i, j, kᴺ, τu]
        v[i, j, kˢ] = vᵒ[i, j, kᴺ, τv]
    end
end

# A prescribed ocean follows its data rather than responding to fluxes, so net flux assembly is not needed.
EarthSystemModels.update_net_fluxes!(coupled_model, ocean::PrescribedOcean) = nothing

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
    update_field_time_series!(ocean.temperature, time)
    update_field_time_series!(ocean.salinity, time)
    update_field_time_series!(ocean.velocities.u, time)
    update_field_time_series!(ocean.velocities.v, time)
    isnothing(ocean.free_surface) || update_field_time_series!(ocean.free_surface, time)
    interpolate_prescribed_state!(ocean.surface_fields, ocean)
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
