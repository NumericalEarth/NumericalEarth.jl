using KernelAbstractions: @kernel, @index
using Oceananigans: initialize!
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Architectures: architecture, on_architecture, CPU
using Oceananigans.BoundaryConditions: FieldBoundaryConditions
using Oceananigans.Units: Time
using Oceananigans.Grids: inactive_node, topology
using Oceananigans.OrthogonalSphericalShellGrids: OrthogonalSphericalShellGrids
using Oceananigans.Utils: launch!, KernelParameters
using Oceananigans.Operators: ℑxᶜᵃᵃ, ℑyᵃᶜᵃ
using Oceananigans.Units: Time

using ..EarthSystemModels: reference_density,
                           heat_capacity,
                           thermodynamics_parameters,
                           ocean_surface_temperature,
                           ocean_surface_salinity

#####
##### Container for organizing information related to fluxes
#####

mutable struct AtmosphereInterface{J, S, F}
    fluxes :: J
    state :: S
    formulation :: F
end

struct TemperatureHumidityState{T, Q}
    temperature :: T
    specific_humidity :: Q
end

TemperatureHumidityState(grid) =
    TemperatureHumidityState(Field{Center, Center, Nothing}(grid), Field{Center, Center, Nothing}(grid))

Adapt.@adapt_structure TemperatureHumidityState
@regional TemperatureHumidityState

"""
    SeaIceOceanInterface{J, F, T, S, E}

Container for sea ice-ocean interface data including fluxes, formulation, and interface state.

Fields
======

- `fluxes::J`: `SeaIceOceanFluxes` containing interface_heat, salt, x_momentum, y_momentum
- `flux_formulation::F`: heat flux formulation (`IceBathHeatFlux` or `ThreeEquationHeatFlux`)
- `temperature::T`: interface temperature field (ocean surface view or computed field)
- `salinity::S`: interface salinity field (ocean surface view or computed field)
- `meltwater_enthalpy::E`: the temperature ice meltwater carries into the ocean
  ([`ZeroHeatContentMeltwater`](@ref), [`InterfaceTemperatureMeltwater`](@ref))
"""
mutable struct SeaIceOceanInterface{J, F, T, S, E}
    fluxes :: J
    flux_formulation :: F
    temperature :: T
    salinity :: S
    meltwater_enthalpy :: E
end

# Utilities to get the computed fluxes
@inline computed_fluxes(interface::AtmosphereInterface)  = interface.fluxes
@inline computed_fluxes(interface::SeaIceOceanInterface) = interface.fluxes

vector_component_boundary_conditions(grid, loc) = FieldBoundaryConditions(grid, loc)

function vector_component_boundary_conditions(grid::OrthogonalSphericalShellGrids.TripolarGridOfSomeKind, loc)
    north_bc = OrthogonalSphericalShellGrids.north_fold_boundary_condition(grid, -1)
    return FieldBoundaryConditions(grid, loc; north = north_bc)
end

"""
    AtmosphereSurfaceFluxes{F}

Atmosphere↔surface turbulent flux container, shared by the atmosphere–ocean, atmosphere–land and
atmosphere–sea-ice interfaces: the five fluxes, and the three characteristic scales of the
Monin–Obukhov solve with the transfer coefficients of the temperature and water vapor scales.
"""
struct AtmosphereSurfaceFluxes{F}
    latent_heat       :: F
    sensible_heat     :: F
    water_vapor       :: F
    x_momentum        :: F
    y_momentum        :: F
    friction_velocity :: F
    temperature_scale :: F
    water_vapor_scale :: F
    temperature_transfer_coefficient :: F # Ξθ, with θ★ = Ξθ Δθ
    water_vapor_transfer_coefficient :: F # Ξq, with q★ = Ξq Δq
end

function AtmosphereSurfaceFluxes(grid)
    F = Field{Center, Center, Nothing}
    velocity_bcs = vector_component_boundary_conditions(grid, (Center(), Center(), nothing))
    return AtmosphereSurfaceFluxes(F(grid), F(grid), F(grid),
                                   F(grid; boundary_conditions = velocity_bcs),
                                   F(grid; boundary_conditions = velocity_bcs),
                                   F(grid), F(grid), F(grid), F(grid), F(grid))
end

AtmosphereSurfaceFluxes(::Nothing) = AtmosphereSurfaceFluxes(ntuple(_ -> ZeroField(), 10)...)

Adapt.adapt_structure(to, fluxes::AtmosphereSurfaceFluxes) =
    AtmosphereSurfaceFluxes(Adapt.adapt(to, fluxes.latent_heat),
                            Adapt.adapt(to, fluxes.sensible_heat),
                            Adapt.adapt(to, fluxes.water_vapor),
                            Adapt.adapt(to, fluxes.x_momentum),
                            Adapt.adapt(to, fluxes.y_momentum),
                            Adapt.adapt(to, fluxes.friction_velocity),
                            Adapt.adapt(to, fluxes.temperature_scale),
                            Adapt.adapt(to, fluxes.water_vapor_scale),
                            Adapt.adapt(to, fluxes.temperature_transfer_coefficient),
                            Adapt.adapt(to, fluxes.water_vapor_transfer_coefficient))

Oceananigans.Architectures.on_architecture(arch, fluxes::AtmosphereSurfaceFluxes) =
    AtmosphereSurfaceFluxes(on_architecture(arch, fluxes.latent_heat),
                            on_architecture(arch, fluxes.sensible_heat),
                            on_architecture(arch, fluxes.water_vapor),
                            on_architecture(arch, fluxes.x_momentum),
                            on_architecture(arch, fluxes.y_momentum),
                            on_architecture(arch, fluxes.friction_velocity),
                            on_architecture(arch, fluxes.temperature_scale),
                            on_architecture(arch, fluxes.water_vapor_scale),
                            on_architecture(arch, fluxes.temperature_transfer_coefficient),
                            on_architecture(arch, fluxes.water_vapor_transfer_coefficient))

@regional AtmosphereSurfaceFluxes

struct SeaIceOceanFluxes{C, FX, FY}
    interface_heat          :: C
    salt                    :: C
    freshwater              :: C
    # Σ Tᵢ Jʷᵢ over the ice-ocean exchange: zero unless the meltwater is delivered at the interface
    # temperature, in which case it is Tᵦ times the ice-only volume flux.
    freshwater_heat_content :: C
    # Affine ice-ocean drag Fₑ + λ uᵒ: `x_momentum` is Fₑ = -ρₑ Cᴰ |Δu| uⁱ, `x_momentum_coefficient` is λ = ρₑ Cᴰ |Δu|.
    x_momentum             :: FX
    y_momentum             :: FY
    x_momentum_coefficient :: FX
    y_momentum_coefficient :: FY
end

function SeaIceOceanFluxes(grid)
    C  = Field{Center, Center, Nothing}
    x_velocity_bcs = vector_component_boundary_conditions(grid, (Face(), Center(), nothing))
    y_velocity_bcs = vector_component_boundary_conditions(grid, (Center(), Face(), nothing))
    return SeaIceOceanFluxes(C(grid), C(grid), C(grid), C(grid),
                             Field{Face, Center, Nothing}(grid; boundary_conditions = x_velocity_bcs),
                             Field{Center, Face, Nothing}(grid; boundary_conditions = y_velocity_bcs),
                             Field{Face, Center, Nothing}(grid),
                             Field{Center, Face, Nothing}(grid))
end

SeaIceOceanFluxes(::Nothing) = SeaIceOceanFluxes(ntuple(_ -> ZeroField(), 8)...)

Adapt.adapt_structure(to, fluxes::SeaIceOceanFluxes) =
    SeaIceOceanFluxes(Adapt.adapt(to, fluxes.interface_heat),
                      Adapt.adapt(to, fluxes.salt),
                      Adapt.adapt(to, fluxes.freshwater),
                      Adapt.adapt(to, fluxes.freshwater_heat_content),
                      Adapt.adapt(to, fluxes.x_momentum),
                      Adapt.adapt(to, fluxes.y_momentum),
                      Adapt.adapt(to, fluxes.x_momentum_coefficient),
                      Adapt.adapt(to, fluxes.y_momentum_coefficient))

Oceananigans.Architectures.on_architecture(arch, fluxes::SeaIceOceanFluxes) =
    SeaIceOceanFluxes(on_architecture(arch, fluxes.interface_heat),
                      on_architecture(arch, fluxes.salt),
                      on_architecture(arch, fluxes.freshwater),
                      on_architecture(arch, fluxes.freshwater_heat_content),
                      on_architecture(arch, fluxes.x_momentum),
                      on_architecture(arch, fluxes.y_momentum),
                      on_architecture(arch, fluxes.x_momentum_coefficient),
                      on_architecture(arch, fluxes.y_momentum_coefficient))

@regional SeaIceOceanFluxes

# ZeroFluxes is returned by computed_fluxes(::Nothing) for absent interfaces.
# It contains the union of all flux field names across interface types.
struct ZeroFluxes{Z}
    # Atmosphere-ocean and atmosphere-sea-ice flux fields (turbulent only;
    # radiative diagnostic fields live on the radiation component)
    latent_heat             :: Z
    sensible_heat           :: Z
    water_vapor             :: Z
    x_momentum              :: Z
    y_momentum              :: Z
    friction_velocity       :: Z
    temperature_scale       :: Z
    water_vapor_scale       :: Z
    # Sea ice-ocean flux fields
    interface_heat          :: Z
    salt                    :: Z
    freshwater              :: Z
    freshwater_heat_content :: Z
    x_momentum_coefficient  :: Z
    y_momentum_coefficient  :: Z
end

ZeroFluxes() = ZeroFluxes(ntuple(_ -> ZeroField(), 14)...)

@inline computed_fluxes(::Nothing) = ZeroFluxes()

mutable struct ComponentInterfaces{AO, ASI, SIO, AL, C, AP, OP, SIP, EX, P, SP}
    atmosphere_ocean_interface :: AO
    atmosphere_sea_ice_interface :: ASI
    sea_ice_ocean_interface :: SIO
    atmosphere_land_interface :: AL
    atmosphere_properties :: AP
    ocean_properties :: OP
    sea_ice_properties :: SIP
    exchanger :: EX
    net_fluxes :: C
    properties :: P
    surface_partition :: SP
    initialized :: Bool # whether prognostic interface state was set, restored or kept through a clock reset
end

using ..EarthSystemModels: DegreesCelsius, temperature_units, exchange_grid,
                           celsius_to_kelvin, convert_to_kelvin, convert_from_kelvin

Base.summary(crf::ComponentInterfaces) = "ComponentInterfaces"
Base.show(io::IO, crf::ComponentInterfaces) = print(io, summary(crf))

# Diagnostic surface (skin) temperature in Kelvin — what the atmosphere "sees"; for skin-temperature
# closures it differs from `land.temperature`. With both land and ocean interfaces the
# surface partition's blended temperature wins; otherwise the land interface, then the
# atmosphere-ocean interface; `nothing` when the atmosphere touches neither.
EarthSystemModels.surface_temperature(interface::AtmosphereInterface) = interface.state.temperature

function EarthSystemModels.surface_temperature(interfaces::ComponentInterfaces)
    Tⁱⁿ = interfaces.surface_partition.surface_temperature
    isnothing(Tⁱⁿ) || return Tⁱⁿ
    return EarthSystemModels.surface_temperature(interfaces.atmosphere_land_interface, interfaces)
end

EarthSystemModels.surface_temperature(land_interface::AtmosphereInterface, interfaces) =
    land_interface.state.temperature

# The ocean interface temperature is stored in the ocean's units.
function EarthSystemModels.surface_temperature(::Nothing, interfaces::ComponentInterfaces)
    ocean_interface = interfaces.atmosphere_ocean_interface
    isnothing(ocean_interface) && return nothing
    return KernelFunctionOperation{Center, Center, Nothing}(kelvin_temperature, interfaces.exchanger.grid,
                                                            interfaces.ocean_properties.temperature_units,
                                                            ocean_interface.state.temperature)
end

@inline kelvin_temperature(i, j, k, grid, units, temperature) =
    convert_to_kelvin(units, state2dindex(temperature, i, j))

# The land's radiating surface, blended with the ocean's where the surface partition shares a cell.
# Emissivity and albedos are area means, and the temperature is the one whose ϵ σ T⁴ is the area-mean emission.
function radiative_surface(interfaces::ComponentInterfaces, direct_albedo, diffuse_albedo, emissivity)
    land = radiative_surface(interfaces.atmosphere_land_interface, direct_albedo, diffuse_albedo, emissivity)
    isnothing(interfaces.atmosphere_ocean_interface) && return land
    ocean = radiative_surface(interfaces.atmosphere_ocean_interface, direct_albedo, diffuse_albedo, emissivity)

    grid = interfaces.exchanger.grid
    ℵᵒᶜ = interfaces.surface_partition.ocean_fraction
    ocean_units = interfaces.ocean_properties.temperature_units

    temperature = KernelFunctionOperation{Center, Center, Nothing}(radiative_temperature, grid, ℵᵒᶜ,
                                                                   land.temperature, land.emissivity,
                                                                   ocean.temperature, ocean_units, ocean.emissivity)

    return (; temperature,
              direct_albedo = KernelFunctionOperation{Center, Center, Nothing}(area_mean, grid, ℵᵒᶜ, land.direct_albedo, ocean.direct_albedo),
              diffuse_albedo = KernelFunctionOperation{Center, Center, Nothing}(area_mean, grid, ℵᵒᶜ, land.diffuse_albedo, ocean.diffuse_albedo),
              emissivity = KernelFunctionOperation{Center, Center, Nothing}(area_mean, grid, ℵᵒᶜ, land.emissivity, ocean.emissivity))
end

@inline function area_mean(i, j, k, grid, ocean_fraction, land_value, ocean_value)
    ℵᵒᶜ = state2dindex(ocean_fraction, i, j)
    return (1 - ℵᵒᶜ) * state2dindex(land_value, i, j) + ℵᵒᶜ * state2dindex(ocean_value, i, j)
end

@inline function radiative_temperature(i, j, k, grid, ocean_fraction, land_temperature, land_emissivity,
                                       ocean_temperature, ocean_units, ocean_emissivity)
    ℵᵒᶜ = state2dindex(ocean_fraction, i, j)
    Tˡᵃ = state2dindex(land_temperature, i, j)
    ϵˡᵃ = state2dindex(land_emissivity, i, j)
    Tᵒᶜ = convert_to_kelvin(ocean_units, state2dindex(ocean_temperature, i, j))
    ϵᵒᶜ = state2dindex(ocean_emissivity, i, j)
    ϵ = (1 - ℵᵒᶜ) * ϵˡᵃ + ℵᵒᶜ * ϵᵒᶜ
    return sqrt(sqrt(((1 - ℵᵒᶜ) * ϵˡᵃ * Tˡᵃ^4 + ℵᵒᶜ * ϵᵒᶜ * Tᵒᶜ^4) / ϵ))
end

ground_conductance(interface::AtmosphereInterface) = ground_conductance(temperature_formulation(interface.formulation.state))

land_state_accessors(interface::AtmosphereInterface) = land_state_accessors(interface.formulation)

validate_zero_plane_displacement(interface::AtmosphereInterface, zᵃᵗ) =
    validate_zero_plane_displacement(interface.formulation.turbulent_fluxes, zᵃᵗ)

#####
##### Atmosphere-Ocean Interface
#####

atmosphere_ocean_interface(grid, ::Nothing,   ocean,    args...) = nothing
atmosphere_ocean_interface(grid, ::Nothing,  ::Nothing, args...) = nothing
atmosphere_ocean_interface(grid, atmosphere, ::Nothing, args...) = nothing

function atmosphere_ocean_interface(grid,
                                    atmosphere,
                                    ocean,
                                    ao_flux_formulation,
                                    temperature_formulation,
                                    velocity_formulation,
                                    specific_humidity_formulation)

    ao_fluxes = AtmosphereSurfaceFluxes(grid)

    formulation = InterfaceFormulation(WaterSurface(),
                                       ao_flux_formulation,
                                       (temperature = temperature_formulation, specific_humidity = specific_humidity_formulation),
                                       velocity_formulation)

    validate_interface_solver(ao_flux_formulation, formulation.state)

    return AtmosphereInterface(ao_fluxes, TemperatureHumidityState(grid), formulation)
end

#####
##### Atmosphere-Sea Ice Interface
#####

atmosphere_sea_ice_interface(grid, atmos, ::Nothing,     args...) = nothing
atmosphere_sea_ice_interface(grid, ::Nothing, sea_ice,   args...) = nothing
atmosphere_sea_ice_interface(grid, ::Nothing, ::Nothing, args...) = nothing

function atmosphere_sea_ice_interface(grid,
                                      atmosphere,
                                      sea_ice,
                                      ai_flux_formulation,
                                      temperature_formulation,
                                      velocity_formulation,
                                      specific_humidity_formulation)

    fluxes = AtmosphereSurfaceFluxes(grid)

    formulation = InterfaceFormulation(IceSurface(),
                                       ai_flux_formulation,
                                       (temperature = temperature_formulation, specific_humidity = specific_humidity_formulation),
                                       velocity_formulation)

    validate_interface_solver(ai_flux_formulation, formulation.state)

    snow_thermo = sea_ice.model.snow_thermodynamics
    interface_temperature = if isnothing(snow_thermo)
        sea_ice.model.ice_thermodynamics.top_surface_temperature
    else
        snow_thermo.top_surface_temperature
    end

    interface_specific_humidity = Field{Center, Center, Nothing}(grid)

    return AtmosphereInterface(fluxes, TemperatureHumidityState(interface_temperature, interface_specific_humidity), formulation)
end

#####
##### Sea Ice-Ocean Interface
#####

sea_ice_ocean_interface(grid, ::Nothing, ocean,     flux_formulation; kwargs...) = nothing
sea_ice_ocean_interface(grid, ::Nothing, ::Nothing, flux_formulation; kwargs...) = nothing
sea_ice_ocean_interface(grid, sea_ice,   ::Nothing, flux_formulation; kwargs...) = nothing

# Disambiguation
sea_ice_ocean_interface(grid, ::Nothing,     ocean, ::ThreeEquationHeatFlux; kwargs...) = nothing
sea_ice_ocean_interface(grid, sea_ice,   ::Nothing, ::ThreeEquationHeatFlux; kwargs...) = nothing
sea_ice_ocean_interface(grid, ::Nothing, ::Nothing, ::ThreeEquationHeatFlux; kwargs...) = nothing

"""
    sea_ice_ocean_interface(grid, sea_ice, ocean, flux_formulation)

Construct a `SeaIceOceanInterface` with the specified flux formulation.

For `IceBathHeatFlux`, the interface temperature and salinity
point to the ocean surface values. For `ThreeEquationHeatFlux`, dedicated fields are
created to store the computed interface values.

Arguments
=========

- `grid`: the computational grid
- `sea_ice`: sea ice simulation
- `ocean`: ocean simulation
- `flux_formulation`: heat flux formulation (`IceBathHeatFlux` or `ThreeEquationHeatFlux`)
- `meltwater_enthalpy`: the temperature ice meltwater carries into the ocean. Default:
  `ZeroHeatContentMeltwater()`
"""
function sea_ice_ocean_interface(grid, sea_ice, ocean, flux_formulation;
                                 meltwater_enthalpy = ZeroHeatContentMeltwater())
    io_fluxes = SeaIceOceanFluxes(grid)

    # For default flux formulations, interface temperature and salinity point to ocean surface
    Tⁱⁿ = ocean_surface_temperature(ocean)
    Sⁱⁿ = ocean_surface_salinity(ocean)

    return SeaIceOceanInterface(io_fluxes, flux_formulation, Tⁱⁿ, Sⁱⁿ, meltwater_enthalpy)
end

function sea_ice_ocean_interface(grid, sea_ice, ocean, flux_formulation::ThreeEquationHeatFlux;
                                 meltwater_enthalpy = ZeroHeatContentMeltwater())
    io_fluxes = SeaIceOceanFluxes(grid)

    # Interface temperature and salinity are computed fields
    Tⁱⁿ = Field{Center, Center, Nothing}(grid)
    Sⁱⁿ = Field{Center, Center, Nothing}(grid)

    return SeaIceOceanInterface(io_fluxes, flux_formulation, Tⁱⁿ, Sⁱⁿ, meltwater_enthalpy)
end

#####
##### Component Interfaces
#####

default_ai_temperature(::Nothing) = nothing
biogeochemical_interface(exchanger, ocean; kwargs...) = NamedTuple()
biogeochemical_interface(exchanger, ocean::Simulation; kwargs...) = biogeochemical_interface(exchanger, ocean, ocean.model.biogeochemistry; kwargs...)
biogeochemical_interface(exchanger, ocean, biogeochemistry; kwargs...) = NamedTuple()

function default_ao_specific_humidity(ocean)
    FT    = eltype(ocean)
    phase = AtmosphericThermodynamics.Liquid()
    x_H₂O = convert(FT, 0.98)
    return ImpureSaturationSpecificHumidity(phase, x_H₂O)
end

"""
$(SIGNATURES)

Construct component interfaces for atmosphere-ocean-sea ice coupling.

Keyword Arguments
=================

- `sea_ice_ocean_heat_flux`: formulation for sea ice-ocean heat flux. Options are:
  - `IceBathHeatFlux()`: bulk heat flux with interface at freezing point
  - `ThreeEquationHeatFlux()`: coupled heat/salt/freezing point system (default)

- `radiation`: radiation component. Default: `nothing`.
- `freshwater_density`: reference density of freshwater. Default: `default_freshwater_density`.
- `latent_heat_of_fusion`: latent heat [J kg⁻¹] the ocean supplies to melt snowfall and icebergs. Default: `default_latent_heat_of_fusion`.
- `atmosphere_ocean_fluxes`: flux formulation for atmosphere-ocean interface. Default: `SimilarityTheoryFluxes()`, whose
   solver stops at a tolerance of 1e-7 in `Float32` and 1e-8 in `Float64`.
- `atmosphere_sea_ice_fluxes`: flux formulation for atmosphere-sea ice interface. Default: `SimilarityTheoryFluxes()`.
- `atmosphere_ocean_interface_temperature`: temperature formulation for atmosphere-ocean interface.
   Options are `BulkTemperature()` (default) and `SkinTemperature(internal_flux)`, where for the ocean
   `internal_flux` is a `DiffusiveFlux(κ, δ)` with either a prescribed diffusivity `κ` or an
   `InteriorDiffusivity()` assessed from the ocean turbulence closure.
- `atmosphere_ocean_interface_specific_humidity`: specific humidity formulation. Default: `default_ao_specific_humidity(ocean)`.
- `atmosphere_sea_ice_interface_temperature`: temperature formulation for atmosphere-sea ice interface. Default: `default_ai_temperature(sea_ice)`.
- `atmosphere_sea_ice_interface_specific_humidity`: specific humidity formulation for atmosphere-sea ice interface.
   Default: `ImpureSaturationSpecificHumidity(AtmosphericThermodynamics.Ice())`.
- `atmosphere_land_interface_state`: a coupled canopy formulation or a named tuple of temperature and humidity formulations.
- `ocean_fraction`: fraction of each exchange-grid cell covered by ocean (anything `set!` accepts:
   a `Field`, function, or number), forming the [`SurfacePartition`](@ref) that weights the
   atmosphere's net surface fluxes. Required when the model has both land and ocean interfaces;
   unused otherwise.
- `ocean_reference_density`: reference density for the ocean. Default: `reference_density(ocean)`.
- `ocean_heat_capacity`: heat capacity for the ocean. Default: `heat_capacity(ocean)`.
- `ocean_temperature_units`: temperature units for the ocean. Default: `DegreesCelsius()`.
- `sea_ice_temperature_units`: temperature units for sea ice. Default: `DegreesCelsius()`.
- `sea_ice_reference_density`: reference density for sea ice. Default: `reference_density(sea_ice)`.
- `sea_ice_heat_capacity`: heat capacity for sea ice. Default: `heat_capacity(sea_ice)`.
- `gravitational_acceleration`: gravitational acceleration. Default: `default_gravitational_acceleration`.
"""
function ComponentInterfaces(atmosphere, ocean, sea_ice=nothing;
                             radiation = nothing,
                             land = nothing,
                             exchange_grid = exchange_grid(atmosphere, ocean, sea_ice, land),
                             freshwater_density = default_freshwater_density,
                             latent_heat_of_fusion = default_latent_heat_of_fusion,
                             atmosphere_ocean_fluxes = default_atmosphere_ocean_fluxes(eltype(exchange_grid)),
                             atmosphere_sea_ice_fluxes = atmosphere_sea_ice_similarity_theory(eltype(exchange_grid)),
                             atmosphere_land_fluxes = default_atmosphere_land_fluxes(land, eltype(exchange_grid)),
                             sea_ice_ocean_heat_flux = ThreeEquationHeatFlux(sea_ice),
                             ice_meltwater_enthalpy = ZeroHeatContentMeltwater(),
                             atmosphere_ocean_interface_temperature = BulkTemperature(),
                             atmosphere_ocean_velocity_difference = RelativeVelocity(),
                             atmosphere_ocean_interface_specific_humidity = default_ao_specific_humidity(ocean),
                             atmosphere_sea_ice_interface_temperature = default_ai_temperature(sea_ice),
                             atmosphere_sea_ice_velocity_difference = RelativeVelocity(),
                             atmosphere_sea_ice_interface_specific_humidity = ImpureSaturationSpecificHumidity(AtmosphericThermodynamics.Ice()),
                             atmosphere_land_velocity_difference = RelativeVelocity(),
                             atmosphere_land_interface_state = default_al_interface_state(land),
                             atmosphere_land_interface = atmosphere_land_interface(exchange_grid, atmosphere, land;
                                                                                   fluxes              = atmosphere_land_fluxes,
                                                                                   state               = atmosphere_land_interface_state,
                                                                                   velocity_difference = atmosphere_land_velocity_difference),
                             ocean_fraction = nothing,
                             ocean_reference_density = reference_density(ocean),
                             ocean_heat_capacity = heat_capacity(ocean),
                             ocean_temperature_units = temperature_units(ocean),
                             sea_ice_temperature_units = DegreesCelsius(),
                             sea_ice_reference_density = reference_density(sea_ice),
                             sea_ice_heat_capacity = heat_capacity(sea_ice),
                             gravitational_acceleration = default_gravitational_acceleration,
                             exchanger_correction = nothing,
                             biogeochemistry_interface_kwargs = NamedTuple())

    FT = eltype(exchange_grid)

    ocean_reference_density    = convert(FT, ocean_reference_density)
    ocean_heat_capacity        = convert(FT, ocean_heat_capacity)
    sea_ice_reference_density  = convert(FT, sea_ice_reference_density)
    sea_ice_heat_capacity      = convert(FT, sea_ice_heat_capacity)
    freshwater_density         = convert(FT, freshwater_density)
    latent_heat_of_fusion      = convert(FT, latent_heat_of_fusion)
    gravitational_acceleration = convert(FT, gravitational_acceleration)

    # Component properties
    atmosphere_properties = thermodynamics_parameters(atmosphere)

    ocean_properties = (reference_density     = ocean_reference_density,
                        heat_capacity         = ocean_heat_capacity,
                        freshwater_density    = freshwater_density,
                        latent_heat_of_fusion = latent_heat_of_fusion,
                        temperature_units     = ocean_temperature_units)

    # Only build sea_ice_properties if sea_ice is an actual Simulation with a model
    if sea_ice isa Simulation
        sea_ice_properties = (reference_density  = sea_ice_reference_density,
                              heat_capacity      = sea_ice_heat_capacity,
                              freshwater_density = freshwater_density,
                              liquidus           = sea_ice.model.phase_transitions.liquidus,
                              temperature_units  = sea_ice_temperature_units)
    else
        sea_ice_properties = nothing
    end

    # Component interfaces
    ao_interface = atmosphere_ocean_interface(exchange_grid,
                                              atmosphere,
                                              ocean,
                                              atmosphere_ocean_fluxes,
                                              atmosphere_ocean_interface_temperature,
                                              atmosphere_ocean_velocity_difference,
                                              atmosphere_ocean_interface_specific_humidity)

    io_interface = sea_ice_ocean_interface(exchange_grid, sea_ice, ocean, sea_ice_ocean_heat_flux;
                                          meltwater_enthalpy = ice_meltwater_enthalpy)

    ai_interface = atmosphere_sea_ice_interface(exchange_grid,
                                                atmosphere,
                                                sea_ice,
                                                atmosphere_sea_ice_fluxes,
                                                atmosphere_sea_ice_interface_temperature,
                                                atmosphere_sea_ice_velocity_difference,
                                                atmosphere_sea_ice_interface_specific_humidity)

    # `atmosphere_land_interface` is either user-supplied or built from the four
    # sibling kwargs above by the same-named keyword default.

    surface_partition = SurfacePartition(exchange_grid, atmosphere, ocean_fraction, ao_interface, atmosphere_land_interface)

    # Total interface fluxes
    total_fluxes = (ocean      = net_fluxes(ocean),
                    sea_ice    = net_fluxes(sea_ice),
                    atmosphere = net_fluxes(atmosphere))

    land_accessors = isnothing(atmosphere_land_interface) ? (;) : land_state_accessors(atmosphere_land_interface)

    exchanger = StateExchanger(exchange_grid, radiation, atmosphere, land, ocean, sea_ice;
                               atmosphere_correction = exchanger_correction,
                               land_accessors)

    # The surface-layer (MOST reference) height is fixed by the atmosphere grid, so
    # build it once here rather than per coupled step. Scalar for prescribed
    # atmospheres; a per-column 2-D field for grid-aware atmospheres (Breeze). The
    # boundary-layer height is *not* cached here: it evolves with the closure and is
    # refreshed every step in the flux builders.
    zᵃᵗ = surface_layer_height(atmosphere, exchange_grid)

    for interface in (ao_interface, ai_interface, atmosphere_land_interface)
        isnothing(interface) || validate_zero_plane_displacement(interface, zᵃᵗ)
    end

    properties = merge((; gravitational_acceleration, surface_layer_height = zᵃᵗ),
                          biogeochemical_interface(exchanger, ocean; biogeochemistry_interface_kwargs...))

    return ComponentInterfaces(ao_interface,
                               ai_interface,
                               io_interface,
                               atmosphere_land_interface,
                               atmosphere_properties,
                               ocean_properties,
                               sea_ice_properties,
                               exchanger,
                               total_fluxes,
                               properties,
                               surface_partition,
                               false)
end

# Default atmosphere--ocean flux formulation. In `Float32` the rounding error of the characteristic scales
# keeps the fixed point of some cells from ever reaching 1e-8, so that they iterate to `maxiter`.
default_atmosphere_ocean_fluxes(FT) =
    SimilarityTheoryFluxes(FT; solver = DefaultInterfaceSolver(FT; tolerance = atmosphere_ocean_solver_tolerance(FT)))

atmosphere_ocean_solver_tolerance(FT) = 1e-8
atmosphere_ocean_solver_tolerance(::Type{Float32}) = 1e-7

default_al_interface_state(land) = (temperature = BulkTemperature(),
                                    specific_humidity = BulkHumidity(AtmosphericThermodynamics.Liquid()))

# Default atmosphere--land flux formulation. Aerodynamic roughness lengths and the
# zero-plane displacement are properties of the flux closure, not the land model:
# the defaults below are uniform constants (0.1 m momentum, 0.01 m scalar, no
# displacement). Override per-domain by passing `atmosphere_land_fluxes =
# SimilarityTheoryFluxes(...)` with explicit roughness lengths and displacement
# (constants, or `Field`s of per-cell values) to `ComponentInterfaces` /
# `AtmosphereLandModel`.
default_atmosphere_land_fluxes(::Nothing, FT; kw...) = nothing

function default_atmosphere_land_fluxes(land, FT; solver = DefaultInterfaceSolver(FT))
    return SimilarityTheoryFluxes(FT;
                                   stability_functions          = atmosphere_land_stability_functions(FT),
                                   momentum_roughness_length    = convert(FT, 0.1),
                                   temperature_roughness_length = convert(FT, 0.01),
                                   water_vapor_roughness_length = convert(FT, 0.01),
                                   solver)
end
