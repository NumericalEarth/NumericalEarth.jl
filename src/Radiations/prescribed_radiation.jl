"""
    PrescribedRadiation{G, T, FT, SW, LW, S, TI}

Top-level radiation component holding prescribed downwelling shortwave and longwave radiation as `FieldTimeSeries`,
the radiative properties (albedo, emissivity) it gives each surface, and the Stefan–Boltzmann constant.
"""
struct PrescribedRadiation{G, T, FT, SW, LW, S, TI} <: AbstractPrescribedComponent
    grid :: G
    clock :: Clock{T}
    downwelling_shortwave :: SW
    downwelling_longwave :: LW
    surface_properties :: S
    stefan_boltzmann_constant :: FT
    times :: TI
end

function Base.summary(r::PrescribedRadiation)
    Nx, Ny, Nz = size(r.grid)
    Nt = length(r.times)
    sz_str = string(Nx, "×", Ny, "×", Nz, "×", Nt)
    return string(sz_str, " PrescribedRadiation")
end

function Base.show(io::IO, r::PrescribedRadiation)
    print(io, summary(r), " on ", grid_name(r.grid), ":", '\n')
    print(io, "├── times: ", prettysummary(r.times), '\n')
    print(io, "├── stefan_boltzmann_constant: ", prettysummary(r.stefan_boltzmann_constant), '\n')
    print(io, "└── surface_properties: ", keys(r.surface_properties))
end



"""
$(SIGNATURES)

Construct a `PrescribedRadiation` component from `FieldTimeSeries` of
downwelling shortwave and longwave radiation. Grid + times are inferred from
the shortwave FTS. Inputs are positive downwelling magnitudes (W m⁻²);
the exchanged radiation state uses positive-upward fluxes.

Pass `*_surface = nothing` for a surface the radiation does not cover.
"""
function PrescribedRadiation(downwelling_shortwave::FieldTimeSeries,
                             downwelling_longwave::FieldTimeSeries;
                             clock = nothing,
                             ocean_surface = SurfaceRadiationProperties(0.05, default_water_emissivity),
                             sea_ice_surface = SurfaceRadiationProperties(0.7, 1.0),
                             land_surface = nothing,
                             stefan_boltzmann_constant = default_stefan_boltzmann_constant)

    grid  = downwelling_shortwave.grid
    times = downwelling_shortwave.times
    FT    = eltype(downwelling_shortwave)

    if isnothing(clock)
        clock = Clock{Float64}(time = 0)
    end

    surface_properties = (ocean = ocean_surface, sea_ice = sea_ice_surface, land = land_surface)

    radiation = PrescribedRadiation(grid,
                                    clock,
                                    downwelling_shortwave,
                                    downwelling_longwave,
                                    surface_properties,
                                    convert(FT, stefan_boltzmann_constant),
                                    times)
    update_state!(radiation)
    return radiation
end

"""
$(SIGNATURES)

Construct a `PrescribedRadiation` with zero downwelling shortwave and longwave
fields on `grid`. Useful for emission-only mode (the surface radiates ϵσT⁴ but
no incoming radiation is absorbed). All other keyword arguments are forwarded
to the FTS-form constructor.
"""
function PrescribedRadiation(grid, times = [zero(eltype(grid))]; kwargs...)
    sw = FieldTimeSeries{Center, Center, Nothing}(grid, times)
    lw = FieldTimeSeries{Center, Center, Nothing}(grid, times)
    return PrescribedRadiation(sw, lw; kwargs...)
end

@inline function Oceananigans.TimeSteppers.update_state!(radiation::PrescribedRadiation)
    time = Time(radiation.clock.time)
    ftses = extract_field_time_series(radiation)

    for fts in ftses
        update_field_time_series!(fts, time)
    end
    return nothing
end

"""
$(SIGNATURES)

Set the prescribed downwelling shortwave and longwave magnitudes (positive downward, W m⁻²),
then refresh the interpolated state. Omitted keywords are left untouched. A
`Number` sets a constant in space and time.
"""
function Oceananigans.set!(radiation::PrescribedRadiation;
                           downwelling_shortwave=nothing, downwelling_longwave=nothing)
    set_prescribed_field!(radiation.downwelling_shortwave, downwelling_shortwave)
    set_prescribed_field!(radiation.downwelling_longwave, downwelling_longwave)
    update_state!(radiation)
    return radiation
end

@inline function Oceananigans.TimeSteppers.time_step!(radiation::PrescribedRadiation, Δt)
    tick!(radiation.clock, Δt)
    update_state!(radiation)
    return nothing
end

EarthSystemModels.adopt_clock(radiation::PrescribedRadiation, clock) = EarthSystemModels.reclock(radiation, clock)

#####
##### Checkpointing
#####

function Oceananigans.prognostic_state(radiation::PrescribedRadiation)
    return (; clock = prognostic_state(radiation.clock))
end

function Oceananigans.restore_prognostic_state!(radiation::PrescribedRadiation, state)
    restore_prognostic_state!(radiation.clock, state.clock)
    update_state!(radiation)
    return radiation
end

Oceananigans.restore_prognostic_state!(radiation::PrescribedRadiation, ::Nothing) = radiation
