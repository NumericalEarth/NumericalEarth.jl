#####
##### Surface exchange and radiation of Breeze's moist `HydrostaticSpectralDynamics`, whose grid is the list of
##### the columns of a Gaussian grid (`Breeze.spectral_column_grid`), with the surfaces on a global
##### latitude-longitude exchange grid
#####
##### PROVISIONAL (AMIP pilot adapter), evaluated after `breeze_yin_yang_moist_hydrostatic_atmosphere.jl`,
##### `breeze_yin_yang_compressible_atmosphere.jl` and `ring_column_regridder.jl`. The assembly of the net fluxes
##### and the radiation mosaic on the exchange grid, the land's snow surface and the restart of the ledgers are
##### those of the Yin-Yang adapters. Only what differs is defined here.
#####
##### 1. Transfer. Both ways with `RingColumnRegridder`, the conservative average over the cells of the
#####    destination: it keeps the global integrals, so no correction of the fluxes is applied. The wind and the
#####    stress are averaged as Cartesian vectors; the velocities of the columns are eastward and northward.
##### 2. Order of a coupling step: radiation of the state at the start of the step (when it is due), the
#####    radiative heating and the surface fluxes of the step, then the time step of the model (dynamics and
#####    microphysics), as for the Yin-Yang pressure-level atmosphere.
##### 3. Insertion. With a `MoistTurbulentMixing` attached (`spectral_column_turbulent_mixing!`) the stress, the
#####    sensible heat flux and the vapor flux fill the surface fluxes of its implicit step, which also changes
#####    the surface pressure by the weight of the vapor. Without one they enter the lowest layer as for the
#####    Yin-Yang pressure-level atmosphere: u₁ += Δt τ / (ρ Δz), ρθ₁ += Δt 𝒬ᵀ / (ĉᵖ Π Δz), and the vapor through
#####    `Breeze.AtmosphereModels.surface_vapor_mass_change!`. Either way the vapor enters at the temperature of
#####    the lowest layer, and the radiative flux difference heats each layer at (ℱ⁻ - ℱ⁺) / (ĉᵖ Π Δz).
##### 4. Precipitation. The water that the time step took through the ground
#####    (`Breeze.HydrostaticEquations.surface_precipitation_flux`) is kept as a rate on the columns, booked in
#####    the ledger and averaged to the exchange grid for the land. Frozen precipitation reaches the land as water.
##### 5. Ledger. `Float64` fields on the columns, accumulated over the integration (see `surface_exchange_ledger`),
#####    with the precipitation.
#####

using Breeze.HydrostaticEquations: MoistHydrostaticDynamics, surface_precipitation_flux, water_densities, sum_at
using Breeze.HydrostaticMoistTurbulence: MoistTurbulentMixing, moist_turbulent_mixing_step!, surface_flux_fields
using Breeze.TurbulenceClosures: TKEBasedTurbulenceClosure

const SpectralColumnAtmosphere = Breeze.AtmosphereModel{<:MoistHydrostaticDynamics, <:Any, <:Any, <:Any, <:RingColumnGrid}

mutable struct SpectralColumnExchange{S, L, P}
    const surface_fluxes :: S  # into the atmosphere, on its columns, without a mixing: x_stress, y_stress, sensible_heat_flux, vapor_flux; surface_temperature
    const ledger :: L          # what the sources added to each column and the precipitation that left it, accumulated
    const precipitation :: P   # total, frozen: the water the last step took through the ground, kg m⁻² s⁻¹
    radiation                  # ColumnRadiation or nothing
    mixing                     # MoistTurbulentMixing or nothing
    timed                      # `timed(f, name)` runs the phase `f` of a step, `name` one of :radiation, :closure, :dynamics
end

Base.summary(exchange::SpectralColumnExchange) =
    string("SpectralColumnExchange(radiation = ", isnothing(exchange.radiation) ? "nothing" : summary(exchange.radiation),
           ", mixing = ", isnothing(exchange.mixing) ? "nothing" : summary(exchange.mixing), ")")

column_field(grid) = Field{Center, Center, Nothing}(grid)

spectral_column_surface_coupling(grid) =
    (; boundary_conditions = NamedTuple(), forcing = NamedTuple(), surface_fluxes = surface_flux_fields(grid))

surface_coupling(::HydrostaticDynamics, grid::RingColumnGrid, microphysics, thermodynamic_constants) =
    spectral_column_surface_coupling(grid)

surface_coupling(::HydrostaticDynamics, grid::RingColumnGrid, ::Breeze.BulkMicrophysics, thermodynamic_constants) =
    spectral_column_surface_coupling(grid)

function attach_coupled_radiation(model::SpectralColumnAtmosphere, coupling)
    grid = model.grid
    ledger = merge(surface_exchange_ledger(grid),
                   (precipitation = Field{Center, Center, Nothing}(grid, Float64),         # kg m⁻²: water that left through the ground
                    frozen_precipitation = Field{Center, Center, Nothing}(grid, Float64))) # kg m⁻²: the part of it that was ice
    precipitation = (total = column_field(grid), frozen = column_field(grid))
    exchange = SpectralColumnExchange(coupling.surface_fluxes, ledger, precipitation, nothing, nothing, (phase, name) -> phase())
    return @set model.radiation = exchange
end

# The sources are applied by `time_step!` below, not by the tendencies
Breeze.AtmosphereModels.update_radiation!(::SpectralColumnExchange, model) = nothing
Breeze.AtmosphereModels.radiation_flux_divergence(::SpectralColumnExchange) = nothing
Breeze.AtmosphereModels.uses_level_pressure(::SpectralColumnExchange) = true

NumericalEarth.EarthSystemModels.materialize_earth_system_radiation!(atmosphere::Simulation{<:SpectralColumnAtmosphere}, ::Nothing) = atmosphere
NumericalEarth.EarthSystemModels.materialize_earth_system_radiation!(atmosphere::Simulation{<:SpectralColumnAtmosphere}, radiation) = atmosphere
NumericalEarth.EarthSystemModels.materialize_earth_system_radiation!(atmosphere::Simulation{<:SpectralColumnAtmosphere},
                                                                     ::Breeze.RadiativeTransferModel) = atmosphere

exchange_of(model::SpectralColumnAtmosphere) = model.radiation :: SpectralColumnExchange

"""
$(TYPEDSIGNATURES)

Attach `mixing`, a `Breeze.HydrostaticMoistTurbulence.MoistTurbulentMixing` of `atmosphere` (by default that of
`closure`), to the exchange of `atmosphere`, a moist `HydrostaticSpectralDynamics` atmosphere built by
`atmosphere_simulation` with the tracer `ρe`, and return it. The exchange then fills the surface fluxes of the
mixing, and each coupling step applies one implicit step of the mixing with them before the dynamics.
"""
function spectral_column_turbulent_mixing!(atmosphere;
                                           closure = TKEBasedTurbulenceClosure(eltype(component_model(atmosphere).grid)),
                                           mixing = MoistTurbulentMixing(component_model(atmosphere); closure))
    exchange_of(component_model(atmosphere)).mixing = mixing
    return mixing
end

# The fluxes that the exchange fills: those of the mixing when one is attached
surface_fluxes(exchange::SpectralColumnExchange) = surface_fluxes(exchange, exchange.mixing)
surface_fluxes(exchange, ::Nothing) = exchange.surface_fluxes
surface_fluxes(exchange, mixing) = mixing.surface_fluxes

#####
##### Radiation of the columns
#####

struct ColumnRadiation{M, S, D}
    radiative_transfer :: M  # a Breeze RadiativeTransferModel on the column grid
    surface :: S             # temperature, emissivity, albedo of the mosaic, on the columns
    downwelling :: D         # shortwave, longwave at the ground on the columns (W m⁻², positive upward)
    surface_optics :: @NamedTuple{ocean_albedo::Float64, ocean_emissivity::Float64,
                                  sea_ice_albedo::Float64, sea_ice_emissivity::Float64}
    interval :: Int          # coupling steps between two solves
end

Base.summary(radiation::ColumnRadiation) =
    string("ColumnRadiation(", summary(radiation.radiative_transfer), ", every ", radiation.interval, " coupling steps)")

"""
$(TYPEDSIGNATURES)

Attach a Breeze `RadiativeTransferModel` with `optics` (for example `Breeze.GrayOptics()` or `Breeze.EcCKDOptics`)
on the column grid of `atmosphere`, a moist `HydrostaticSpectralDynamics` atmosphere built by
`atmosphere_simulation`, and return the `ColumnRadiation`. Its lower boundary is the mosaic of the surfaces of
the coupled model, and the surfaces absorb its downwelling fluxes. `surface_optics` are the albedos and
emissivities of the open ocean and of the sea ice, which must be those of the `PrescribedRadiation` of the
coupled model. It is solved every `interval` coupling steps. `kw` are keyword arguments of
`Breeze.RadiativeTransferModel` (`solar_position`, `solar_constant`, ...).
"""
function spectral_column_radiation!(atmosphere, optics = Breeze.GrayOptics(); surface_optics, interval = 1,
                                    initial_surface_temperature = 288, kw...)
    model = component_model(atmosphere)
    grid = model.grid

    surface = (temperature = column_field(grid), emissivity = column_field(grid), albedo = column_field(grid))
    downwelling = (shortwave = column_field(grid), longwave = column_field(grid))

    fill!(surface.temperature, initial_surface_temperature)
    fill!(surface.emissivity, surface_optics.ocean_emissivity)
    fill!(surface.albedo, surface_optics.ocean_albedo)

    radiative_transfer = Breeze.RadiativeTransferModel(grid, optics, model.thermodynamic_constants;
                                                       surface_temperature = surface.temperature,
                                                       surface_emissivity = surface.emissivity,
                                                       surface_albedo = surface.albedo,
                                                       kw...)

    optics = (ocean_albedo = Float64(surface_optics.ocean_albedo),
              ocean_emissivity = Float64(surface_optics.ocean_emissivity),
              sea_ice_albedo = Float64(surface_optics.sea_ice_albedo),
              sea_ice_emissivity = Float64(surface_optics.sea_ice_emissivity))

    radiation = ColumnRadiation(radiative_transfer, surface, downwelling, optics, interval)
    exchange_of(model).radiation = radiation
    return radiation
end

function solve_radiation!(radiation::ColumnRadiation, model)
    model.clock.iteration % radiation.interval == 0 || return nothing
    rtm = radiation.radiative_transfer
    Breeze.AtmosphereModels._update_radiation!(rtm, model)

    launch!(architecture(model.grid), model.grid, :xy, _copy_surface_downwelling!,
            radiation.downwelling.shortwave, radiation.downwelling.longwave,
            rtm.downwelling_shortwave_flux, rtm.downwelling_longwave_flux)

    return nothing
end

radiative_fluxes(::Nothing) = nothing

radiative_fluxes(radiation::ColumnRadiation) =
    (upwelling_longwave = radiation.radiative_transfer.upwelling_longwave_flux,
     downwelling_longwave = radiation.radiative_transfer.downwelling_longwave_flux,
     upwelling_shortwave = radiation.radiative_transfer.upwelling_shortwave_flux,
     downwelling_shortwave = radiation.radiative_transfer.downwelling_shortwave_flux)

#####
##### Sources of a coupling step
#####

# The radiative flux difference of every layer and the heat flux 𝒬ᵀ of the ground, as heat of the layers
@kernel function _apply_column_heating!(ρθ, ledger, grid, 𝒬ᵀ, ℱ, p, qᵛ, qˡ, constants, pˢᵗ, κ, Δt)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    @inbounds begin
        for k in 1:Nz
            Δz = Δzᶜᶜᶜ(i, j, k, grid)
            q = MoistureMassFractions(qᵛ[i, j, k], qˡ[i, j, k])
            ĉᵖ = vapor_equivalent_heat_capacity(q, constants)
            Π = (p[i, j, k] / pˢᵗ)^κ
            heating = net_upward_radiation(i, j, k, ℱ) - net_upward_radiation(i, j, k+1, ℱ) + ifelse(k == 1, 𝒬ᵀ[i, j, 1], zero(Δz))
            ρθ[i, j, k] += Δt * heating / (ĉᵖ * Π * Δz)
        end

        ledger.surface_radiation[i, j, 1] += convert(eltype(ledger.surface_radiation), Δt * net_upward_radiation(i, j, 1, ℱ))
        ledger.top_radiation[i, j, 1] += convert(eltype(ledger.top_radiation), Δt * net_upward_radiation(i, j, Nz+1, ℱ))
    end
end

@kernel function _apply_column_stress!(u, v, grid, τˣ, τʸ, ρ, Δt)
    i, j = @index(Global, NTuple)
    @inbounds begin
        μ = ρ[i, j, 1] * Δzᶜᶜᶜ(i, j, 1, grid)
        u[i, j, 1] += Δt * τˣ[i, j, 1] / μ
        v[i, j, 1] += Δt * τʸ[i, j, 1] / μ
    end
end

# Deposition onto the surface is limited to the vapor of the lowest layer
@kernel function _limit_surface_vapor!(evaporation, grid, Jᵛ, ρ, qᵛ, Δt)
    i, j = @index(Global, NTuple)
    @inbounds begin
        vapor = max(0, qᵛ[i, j, 1]) * ρ[i, j, 1] * Δzᶜᶜᶜ(i, j, 1, grid)
        evaporation[i, j, 1] = max(Δt * Jᵛ[i, j, 1], -vapor)
    end
end

# `evaporated` is the vapor that entered the column (kg m⁻²), of the Δt Jᵛ that was asked for
@kernel function _book_surface_exchange!(ledger, 𝒬ᵀ, Jᵛ, evaporated, T, cᵖᵛ, Δt)
    i, j = @index(Global, NTuple)
    @inbounds begin
        E = evaporated[i, j, 1]
        ledger.evaporation[i, j, 1] += convert(eltype(ledger.evaporation), E)
        ledger.refused_deposition[i, j, 1] += convert(eltype(ledger.refused_deposition), E - Δt * Jᵛ[i, j, 1])
        ledger.sensible_heat[i, j, 1] += convert(eltype(ledger.sensible_heat), Δt * 𝒬ᵀ[i, j, 1])
        ledger.vapor_enthalpy[i, j, 1] += convert(eltype(ledger.vapor_enthalpy), E * cᵖᵛ * T[i, j, 1])
    end
end

@kernel function _book_precipitation!(ledger, precipitation, flux, Δt)
    i, j = @index(Global, NTuple)
    @inbounds begin
        precipitation.total[i, j, 1] = flux.total[i, j, 1]
        precipitation.frozen[i, j, 1] = flux.frozen[i, j, 1]
        ledger.precipitation[i, j, 1] += convert(eltype(ledger.precipitation), Δt * flux.total[i, j, 1])
        ledger.frozen_precipitation[i, j, 1] += convert(eltype(ledger.frozen_precipitation), Δt * flux.frozen[i, j, 1])
    end
end

@kernel function _copy_lowest_level!(surface, field)
    i, j = @index(Global, NTuple)
    @inbounds surface[i, j, 1] = field[i, j, 1]
end

function apply_column_heating!(model::SpectralColumnAtmosphere, 𝒬ᵀ, Δt)
    exchange = exchange_of(model)
    grid = model.grid
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    μ = model.microphysical_fields
    FT = eltype(grid)
    κ = convert(FT, Breeze.dry_air_gas_constant(constants) / constants.dry_air.heat_capacity)
    pˢᵗ = convert(FT, dynamics.standard_pressure)

    launch!(architecture(grid), grid, :xy, _apply_column_heating!,
            model.formulation.potential_temperature_density, exchange.ledger, grid, 𝒬ᵀ, radiative_fluxes(exchange.radiation),
            dynamics.pressure, μ.qᵛ, haskey(μ, :qˡ) ? μ.qˡ : ZeroField(FT), constants, pˢᵗ, κ, Δt)

    return nothing
end

function book_surface_exchange!(model, evaporated, Δt)
    fluxes = surface_fluxes(exchange_of(model))
    launch!(architecture(model.grid), model.grid, :xy, _book_surface_exchange!,
            exchange_of(model).ledger, fluxes.sensible_heat_flux, fluxes.vapor_flux, evaporated, fluxes.surface_temperature,
            convert(eltype(model.grid), model.thermodynamic_constants.vapor.heat_capacity), Δt)
    return nothing
end

# Without mixing: the fluxes of the ground enter the lowest layer
function apply_surface_fluxes!(::Nothing, model::SpectralColumnAtmosphere, Δt)
    grid = model.grid
    arch = architecture(grid)
    dynamics = model.dynamics
    fluxes = exchange_of(model).surface_fluxes
    u, v, _ = model.velocities
    evaporation = surface_vapor_field(grid)

    apply_column_heating!(model, fluxes.sensible_heat_flux, Δt)
    launch!(arch, grid, :xy, _apply_column_stress!, u, v, grid, fluxes.x_stress, fluxes.y_stress, dynamics.density, Δt)
    launch!(arch, grid, :xy, _limit_surface_vapor!, evaporation, grid, fluxes.vapor_flux, dynamics.density, model.microphysical_fields.qᵛ, Δt)
    book_surface_exchange!(model, evaporation, Δt)

    # The vapor through the total-mass coordinate (diagnoses the state again)
    Breeze.AtmosphereModels.surface_vapor_mass_change!(dynamics, model, evaporation)

    return nothing
end

# With mixing: they are the surface fluxes of its implicit step, which diagnoses the state before and after
function apply_surface_fluxes!(mixing::MoistTurbulentMixing, model::SpectralColumnAtmosphere, Δt)
    apply_column_heating!(model, ZeroField(eltype(model.grid)), Δt)
    moist_turbulent_mixing_step!(mixing, model, Δt)
    book_surface_exchange!(model, mixing.scratch.vapor_exchange, Δt)
    return nothing
end

# The scratch field of the vapor through the ground (kg m⁻²), one per atmosphere grid
const column_vapor_scratch = IdDict{Any, Any}()
surface_vapor_field(grid::RingColumnGrid) = get!(() -> column_field(grid), column_vapor_scratch, grid)

# The surface fluxes enter the lowest layer once per coupling step, so the exchange realizes them implicitly
# over the step, as for the Yin-Yang pressure-level atmosphere
NumericalEarth.EarthSystemModels.InterfaceComputations.implicit_surface_fluxes(::Simulation{<:SpectralColumnAtmosphere}) = true

function Oceananigans.TimeSteppers.time_step!(atmosphere::Simulation{<:SpectralColumnAtmosphere}, Δt)
    model = atmosphere.model
    grid = model.grid
    exchange = exchange_of(model)
    δt = convert(eltype(grid), Δt)

    exchange.timed(:radiation) do
        solve_radiation!(exchange.radiation, model)
    end

    exchange.timed(:closure) do
        # The vapor enters at the temperature of the layer it enters
        launch!(architecture(grid), grid, :xy, _copy_lowest_level!, surface_fluxes(exchange).surface_temperature, model.temperature)
        apply_surface_fluxes!(exchange.mixing, model, δt)
    end

    exchange.timed(:dynamics) do
        time_step!(model, Δt)
    end

    launch!(architecture(grid), grid, :xy, _book_precipitation!,
            exchange.ledger, exchange.precipitation, surface_precipitation_flux(model.dynamics), δt)

    return nothing
end

#####
##### Exchange of state
#####

function NumericalEarth.EarthSystemModels.InterfaceComputations.ComponentExchanger(atmosphere::SpectralColumnAtmosphere, exchange_grid;
                                                                                   correction = nothing)
    isnothing(correction) || throw(ArgumentError("A Breeze atmosphere on spectral columns takes no state correction."))
    grid = atmosphere.grid
    regridder = RingColumnRegridder(grid, exchange_grid)

    state = (; u    = Oceananigans.CenterField(exchange_grid),
               v    = Oceananigans.CenterField(exchange_grid),
               T    = Oceananigans.CenterField(exchange_grid),
               p    = Oceananigans.CenterField(exchange_grid),
               q    = Oceananigans.CenterField(exchange_grid),
               ℐꜜˢʷ = Oceananigans.CenterField(exchange_grid),
               ℐꜜˡʷ = Oceananigans.CenterField(exchange_grid),
               Jʳⁿ  = Oceananigans.CenterField(exchange_grid),   # the precipitation the land takes; zero without land
               Jˢⁿ  = Oceananigans.CenterField(exchange_grid))

    exchange_column() = column_field(exchange_grid)

    columns = (u = column_field(grid), v = column_field(grid), T = column_field(grid), p = column_field(grid),
               q = column_field(grid), height = column_field(grid), scratch = column_field(grid))

    latitude_longitude = (x_momentum = exchange_column(), y_momentum = exchange_column(),
                          sensible_heat = exchange_column(), water_vapor = exchange_column(),
                          surface_temperature = exchange_column(), surface_emissivity = exchange_column(),
                          surface_albedo = exchange_column())

    return ComponentExchanger(state, (; regridder, columns, latitude_longitude), nothing)
end

# The height of the lowest level above the ground of each column is exchanged with the rest of the state.
# Until the first exchange the field holds the lowest of them, which the checks of the interfaces read.
function NumericalEarth.EarthSystemModels.surface_layer_height(atmosphere::SpectralColumnAtmosphere, exchange_grid)
    dynamics = atmosphere.dynamics
    g = atmosphere.thermodynamic_constants.gravitational_acceleration
    lowest = minimum((interior(dynamics.geopotential, :, :, 1) .- interior(dynamics.surface_geopotential, :, :, 1)) ./ g)

    lowest > 0 ||
        throw(DomainError(lowest, "the lowest level of the atmosphere is not above the ground: set its state before coupling it."))

    height = column_field(exchange_grid)
    fill!(height, lowest)
    return height
end

function NumericalEarth.EarthSystemModels.interpolate_state!(exchanger, exchange_grid, atmosphere::SpectralColumnAtmosphere, coupled_model)
    (; regridder, columns, latitude_longitude) = exchanger.regridder
    state = exchanger.state
    grid = atmosphere.grid
    dynamics = atmosphere.dynamics
    exchange = exchange_of(atmosphere)
    u, v, _ = atmosphere.velocities
    g = atmosphere.thermodynamic_constants.gravitational_acceleration

    launch!(architecture(grid), grid, :xy, _lowest_level_state!,
            columns, grid, u, v, atmosphere.temperature, atmosphere.microphysical_fields.qᵛ, dynamics.pressure,
            dynamics.geopotential, dynamics.surface_geopotential, g)

    regrid_to_exchange!((state.u, state.v), regridder, (columns.u, columns.v))
    regrid_to_exchange!(state.T, regridder, columns.T)
    regrid_to_exchange!(state.p, regridder, columns.p)
    regrid_to_exchange!(state.q, regridder, columns.q)
    regrid_to_exchange!(coupled_model.interfaces.properties.surface_layer_height, regridder, columns.height)

    # Only the land takes precipitation: the ocean and the sea ice are prescribed
    isnothing(coupled_model.interfaces.atmosphere_land_interface) ||
        regrid_to_exchange!(state.Jʳⁿ, regridder, exchange.precipitation.total)

    exchange_downwelling_radiation!(exchange.radiation, coupled_model, regridder, latitude_longitude)

    return nothing
end

# The surfaces absorb the downwelling fluxes of the atmosphere's radiation (W m⁻², positive upward)
function exchange_downwelling_radiation!(radiation::ColumnRadiation, coupled_model, regridder, latitude_longitude)
    radiation_exchanger = coupled_model.interfaces.exchanger.radiation
    isnothing(radiation_exchanger) &&
        throw(ArgumentError("The coupled model has no radiation component to hold the downwelling fluxes of the " *
                            "atmosphere: build it with `radiation = PrescribedRadiation(exchange_grid)`."))

    regrid_to_exchange!(radiation_exchanger.state.ℐꜜˢʷ, regridder, radiation.downwelling.shortwave)
    regrid_to_exchange!(radiation_exchanger.state.ℐꜜˡʷ, regridder, radiation.downwelling.longwave)

    return nothing
end

#####
##### Net fluxes
#####

NumericalEarth.EarthSystemModels.InterfaceComputations.net_fluxes(atmosphere::SpectralColumnAtmosphere) =
    surface_fluxes(exchange_of(atmosphere))

function NumericalEarth.EarthSystemModels.update_net_fluxes!(coupled_model, atmosphere::SpectralColumnAtmosphere)
    # Not the fluxes that the coupled model holds since it was built: a mixing may have been attached since
    net = surface_fluxes(exchange_of(atmosphere))
    interfaces = coupled_model.interfaces
    exchange_grid = interfaces.exchanger.grid
    (; regridder, columns, latitude_longitude) = interfaces.exchanger.atmosphere.regridder

    ao_fluxes = computed_fluxes(interfaces.atmosphere_ocean_interface)
    ai_fluxes = computed_fluxes(interfaces.atmosphere_sea_ice_interface)
    al_fluxes = computed_fluxes(interfaces.atmosphere_land_interface)
    ℵᵒᶜ = interfaces.surface_partition.ocean_fraction
    ℵˢⁱ = sea_ice_concentration(coupled_model.sea_ice)

    launch!(architecture(exchange_grid), exchange_grid, :xy, _assemble_centered_net_atmosphere_fluxes!,
            latitude_longitude, ao_fluxes, ai_fluxes, al_fluxes, ℵᵒᶜ, ℵˢⁱ, exchange_grid)

    regrid_to_columns!((net.x_stress, net.y_stress), regridder, (latitude_longitude.x_momentum, latitude_longitude.y_momentum))
    regrid_to_columns!(net.sensible_heat_flux, regridder, latitude_longitude.sensible_heat)
    regrid_to_columns!(net.vapor_flux, regridder, latitude_longitude.water_vapor)

    publish_radiative_surface!(exchange_of(atmosphere).radiation, coupled_model, regridder, (; columns, latitude_longitude))

    return nothing
end

@kernel function _emission!(emission, surface)
    i, j = @index(Global, NTuple)
    @inbounds emission[i, j, 1] = surface.surface_emissivity[i, j, 1] * surface.surface_temperature[i, j, 1]^4
end

@kernel function _emission_temperature!(temperature, emission, emissivity)
    i, j = @index(Global, NTuple)
    @inbounds temperature[i, j, 1] = sqrt(sqrt(emission[i, j, 1] / emissivity[i, j, 1]))
end

# The lower boundary of the radiation: the mosaic of land, open ocean and sea ice on the exchange grid, as for
# the Yin-Yang atmospheres, averaged to the columns. The temperature of a column is the one that emits the
# average of the emissions ϵ T⁴ of its cells through the average of their emissivities.
function publish_radiative_surface!(radiation::ColumnRadiation, coupled_model, regridder, (; columns, latitude_longitude))
    interfaces = coupled_model.interfaces
    exchange_grid = interfaces.exchanger.grid
    arch = architecture(exchange_grid)
    FT = eltype(exchange_grid)
    optics = map(value -> convert(FT, value), radiation.surface_optics)
    surface = radiation.surface

    launch!(arch, exchange_grid, :xy, _mosaic_radiative_surface!,
            latitude_longitude,
            mosaic_sea_surface(coupled_model),
            mosaic_land_surface(interfaces.atmosphere_land_interface, coupled_model),
            optics,
            interfaces.exchanger.radiation.state.ℐꜜˢʷ,
            exchange_grid,
            coupled_model.clock)

    regrid_to_columns!(surface.emissivity, regridder, latitude_longitude.surface_emissivity)
    regrid_to_columns!(surface.albedo, regridder, latitude_longitude.surface_albedo)

    emission = latitude_longitude.surface_temperature
    launch!(arch, exchange_grid, :xy, _emission!, emission, latitude_longitude)
    regrid_to_columns!(columns.scratch, regridder, emission)
    launch!(arch, surface.temperature.grid, :xy, _emission_temperature!, surface.temperature, columns.scratch, surface.emissivity)

    return nothing
end

#####
##### Global water of the atmosphere and of its ledger
#####

@kernel function _column_water!(water, grid, ρqˣ)
    i, j = @index(Global, NTuple)
    total = zero(eltype(water))
    @inbounds for k in 1:size(grid, 3)
        total += Δzᶜᶜᶜ(i, j, k, grid) * sum_at(i, j, k, ρqˣ)
    end
    @inbounds water[i, j, 1] = total
end

"""
$(TYPEDSIGNATURES)

Return the global water budget of `model`, a moist `HydrostaticSpectralDynamics` atmosphere of a coupled model,
in kg and `Float64`: the `water` it holds (vapor and condensate), and the `evaporation` that entered and the
`precipitation` (and its `frozen_precipitation`) that left through the ground since the start, from the ledger of
the exchange. `water + precipitation - evaporation` is constant when the water of the atmosphere is conserved.
"""
function global_water_budget(model::SpectralColumnAtmosphere)
    grid = model.grid
    ledger = exchange_of(model).ledger
    area = reshape(Float64.(Array(parent(grid.Azᶜᶜᵃ))), :, 1, 1)
    water = Field{Center, Center, Nothing}(grid, Float64)
    launch!(architecture(grid), grid, :xy, _column_water!, water, grid, water_densities(model))
    integral(field) = sum(Float64.(Array(interior(field))) .* area)

    return (water = integral(water), evaporation = integral(ledger.evaporation),
            precipitation = integral(ledger.precipitation), frozen_precipitation = integral(ledger.frozen_precipitation))
end

#####
##### Checkpointing
#####

# The precipitation of the last step is what the land takes in the exchange that follows a restore
exchange_restart_fields(exchange::SpectralColumnExchange) =
    merge(exchange_restart_fields(exchange, exchange.radiation),
          (precipitation_rate = exchange.precipitation.total, frozen_precipitation_rate = exchange.precipitation.frozen))

exchange_restart_fields(exchange, radiation::ColumnRadiation) =
    merge(exchange.ledger, (downwelling_shortwave = radiation.downwelling.shortwave,
                            downwelling_longwave = radiation.downwelling.longwave))

Oceananigans.prognostic_state(exchange::SpectralColumnExchange) =
    merge(Oceananigans.prognostic_state(exchange_restart_fields(exchange)),
          (; mixing = isnothing(exchange.mixing) ? nothing : Oceananigans.prognostic_state(exchange.mixing)))

function Oceananigans.restore_prognostic_state!(exchange::SpectralColumnExchange, from)
    restore_converted_fields!(exchange_restart_fields(exchange), from)
    isnothing(exchange.mixing) || Oceananigans.restore_prognostic_state!(exchange.mixing, from.mixing)
    return exchange
end

Oceananigans.restore_prognostic_state!(exchange::SpectralColumnExchange, ::Nothing) = exchange
