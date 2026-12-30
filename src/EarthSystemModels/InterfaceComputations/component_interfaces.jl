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

using ..EarthSystemModels: thermodynamics_parameters,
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

Atmosphere↔surface flux container, shared by the atmosphere–ocean, atmosphere–land and
atmosphere–sea-ice interfaces: the five turbulent fluxes, the three characteristic scales of the
Monin–Obukhov solve with the transfer coefficients of the temperature and water vapor scales, and the
longwave the surface emits and absorbs and the shortwave it transmits and reflects (positive upward, per unit area of
the interface).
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
    upwelling_longwave    :: F
    absorbed_longwave     :: F
    transmitted_shortwave :: F
    reflected_shortwave   :: F
end

function AtmosphereSurfaceFluxes(grid)
    F = Field{Center, Center, Nothing}
    velocity_bcs = vector_component_boundary_conditions(grid, (Center(), Center(), nothing))
    return AtmosphereSurfaceFluxes(F(grid), F(grid), F(grid),
                                   F(grid; boundary_conditions = velocity_bcs),
                                   F(grid; boundary_conditions = velocity_bcs),
                                   F(grid), F(grid), F(grid), F(grid), F(grid),
                                   F(grid), F(grid), F(grid), F(grid))
end

AtmosphereSurfaceFluxes(::Nothing) = AtmosphereSurfaceFluxes(ntuple(_ -> ZeroField(), 14)...)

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
                            Adapt.adapt(to, fluxes.water_vapor_transfer_coefficient),
                            Adapt.adapt(to, fluxes.upwelling_longwave),
                            Adapt.adapt(to, fluxes.absorbed_longwave),
                            Adapt.adapt(to, fluxes.transmitted_shortwave),
                            Adapt.adapt(to, fluxes.reflected_shortwave))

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
                            on_architecture(arch, fluxes.water_vapor_transfer_coefficient),
                            on_architecture(arch, fluxes.upwelling_longwave),
                            on_architecture(arch, fluxes.absorbed_longwave),
                            on_architecture(arch, fluxes.transmitted_shortwave),
                            on_architecture(arch, fluxes.reflected_shortwave))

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

# ZeroFluxes is returned by computed_fluxes(::Nothing) for absent interfaces.
# It contains the union of all flux field names across interface types.
struct ZeroFluxes{Z}
    # Atmosphere-ocean and atmosphere-sea-ice flux fields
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

mutable struct ComponentInterfaces{AO, ASI, SIO, AL, C, AP, OP, SIP, EX, B, P, SP}
    atmosphere_ocean_interface :: AO
    atmosphere_sea_ice_interface :: ASI
    sea_ice_ocean_interface :: SIO
    atmosphere_land_interface :: AL
    atmosphere_properties :: AP
    ocean_properties :: OP
    sea_ice_properties :: SIP
    exchanger :: EX
    boundaries :: B # what each surface receives, by origin
    net_fluxes :: C
    properties :: P
    surface_partition :: SP
    initialized :: Bool # whether prognostic interface state was set, restored or kept through a clock reset
end

using ..EarthSystemModels: exchange_grid, surface_state, boundaries, surface_radiative_properties,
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
                                    specific_humidity_formulation,
                                    radiative_properties)

    ao_fluxes = AtmosphereSurfaceFluxes(grid)

    formulation = InterfaceFormulation(WaterSurface(),
                                       ao_flux_formulation,
                                       (temperature = temperature_formulation, specific_humidity = specific_humidity_formulation),
                                       velocity_formulation,
                                       radiative_properties)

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
                                      specific_humidity_formulation,
                                      radiative_properties)

    fluxes = AtmosphereSurfaceFluxes(grid)

    formulation = InterfaceFormulation(IceSurface(),
                                       ai_flux_formulation,
                                       (temperature = temperature_formulation, specific_humidity = specific_humidity_formulation),
                                       velocity_formulation,
                                       radiative_properties)

    validate_interface_solver(ai_flux_formulation, formulation.state)

    return AtmosphereInterface(fluxes, TemperatureHumidityState(grid), formulation)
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

- `freshwater_density`: reference density of freshwater. Default: `default_freshwater_density`.
- `atmosphere_ocean_fluxes`: flux formulation for atmosphere-ocean interface. Default: `SimilarityTheoryFluxes()`.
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
- `atmosphere_ocean_radiative_properties`, `atmosphere_sea_ice_radiative_properties`, `atmosphere_land_radiative_properties`:
   the albedo and emissivity of the ocean, the sea ice and the land (a `SurfaceRadiationProperties`, or `nothing` for a
   surface that does not radiate). Default: the atmosphere's `surface_radiative_properties` for the surface.
- `ocean_fraction`: fraction of each exchange-grid cell covered by ocean (anything `set!` accepts:
   a `Field`, function, or number), forming the [`SurfacePartition`](@ref) that weights the
   atmosphere's net surface fluxes. Required when the model has both land and ocean interfaces;
   unused otherwise.
- `gravitational_acceleration`: gravitational acceleration. Default: `default_gravitational_acceleration`.
"""
function ComponentInterfaces(atmosphere, ocean, sea_ice=nothing;
                             land = nothing,
                             exchange_grid = exchange_grid(atmosphere, ocean, sea_ice, land),
                             freshwater_density = default_freshwater_density,
                             atmosphere_ocean_fluxes = SimilarityTheoryFluxes(eltype(exchange_grid)),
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
                             atmosphere_ocean_radiative_properties = surface_radiative_properties(atmosphere, WaterSurface()),
                             atmosphere_sea_ice_radiative_properties = surface_radiative_properties(atmosphere, IceSurface()),
                             atmosphere_land_radiative_properties = surface_radiative_properties(atmosphere, LandSurface()),
                             atmosphere_land_interface = atmosphere_land_interface(exchange_grid, atmosphere, land;
                                                                                   fluxes               = atmosphere_land_fluxes,
                                                                                   state                = atmosphere_land_interface_state,
                                                                                   velocity_difference  = atmosphere_land_velocity_difference,
                                                                                   radiative_properties = atmosphere_land_radiative_properties),
                             ocean_fraction = nothing,
                             gravitational_acceleration = default_gravitational_acceleration,
                             exchanger_correction = nothing,
                             biogeochemistry_interface_kwargs = NamedTuple())

    FT = eltype(exchange_grid)

    freshwater_density         = convert(FT, freshwater_density)
    gravitational_acceleration = convert(FT, gravitational_acceleration)

    # Component properties: the constants the ocean and the sea ice present
    atmosphere_properties = thermodynamics_parameters(atmosphere)

    if isnothing(ocean)
        ocean_properties = nothing
    else
        ocean_state      = surface_state(ocean)
        ocean_properties = (reference_density     = convert(FT, ocean_state.reference_density),
                            heat_capacity         = convert(FT, ocean_state.heat_capacity),
                            freshwater_density    = freshwater_density,
                            latent_heat_of_fusion = convert(FT, ocean_state.latent_heat_of_fusion),
                            temperature_units     = ocean_state.temperature_units)
    end

    if sea_ice isa Simulation
        sea_ice_state      = surface_state(sea_ice)
        sea_ice_properties = (reference_density  = convert(FT, sea_ice_state.reference_density),
                              heat_capacity      = convert(FT, sea_ice_state.heat_capacity),
                              freshwater_density = freshwater_density,
                              liquidus           = sea_ice_state.liquidus,
                              temperature_units  = sea_ice_state.temperature_units,
                              internal_heat_flux = sea_ice_state.internal_heat_flux)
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
                                              atmosphere_ocean_interface_specific_humidity,
                                              atmosphere_ocean_radiative_properties)

    io_interface = sea_ice_ocean_interface(exchange_grid, sea_ice, ocean, sea_ice_ocean_heat_flux;
                                          meltwater_enthalpy = ice_meltwater_enthalpy)

    ai_interface = atmosphere_sea_ice_interface(exchange_grid,
                                                atmosphere,
                                                sea_ice,
                                                atmosphere_sea_ice_fluxes,
                                                atmosphere_sea_ice_interface_temperature,
                                                atmosphere_sea_ice_velocity_difference,
                                                atmosphere_sea_ice_interface_specific_humidity,
                                                atmosphere_sea_ice_radiative_properties)

    # `atmosphere_land_interface` is either user-supplied or built from the four
    # sibling kwargs above by the same-named keyword default.

    surface_partition = SurfacePartition(exchange_grid, atmosphere, ocean_fraction, ao_interface, atmosphere_land_interface)

    # Total interface fluxes
    total_fluxes = (ocean      = net_fluxes(ocean),
                    sea_ice    = net_fluxes(sea_ice),
                    atmosphere = net_fluxes(atmosphere))

    land_accessors = isnothing(atmosphere_land_interface) ? (;) : land_state_accessors(atmosphere_land_interface)

    exchanger = StateExchanger(exchange_grid, atmosphere, land, ocean, sea_ice;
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

    stefan_boltzmann_constant = isnothing(atmosphere) ? nothing : surface_state(atmosphere).stefan_boltzmann_constant

    properties = merge((; gravitational_acceleration, surface_layer_height = zᵃᵗ, stefan_boltzmann_constant),
                          biogeochemical_interface(exchanger, ocean; biogeochemistry_interface_kwargs...))

    # The origins a surface receives from: the interfaces, then the components, through their exchangers
    if isnothing(atmosphere_land_interface)
        land_interface_fields = nothing
    else
        rain = liquid_precipitation(exchanger.atmosphere.state)
        land_interface_fields = merge((; throughfall = rain),
                                      land_surface_fluxes(atmosphere_land_interface, exchanger.land.state.temperature))
    end

    interface_origins = (atmosphere_ocean_interface   = ao_interface,
                         atmosphere_sea_ice_interface = ai_interface,
                         sea_ice_ocean_interface      = io_interface,
                         atmosphere_land_interface    = land_interface_fields)

    component_origins = (atmosphere = exchanger.atmosphere,
                         land       = exchanger.land,
                         sea_ice    = exchanger.sea_ice,
                         ocean      = exchanger.ocean)

    origins  = merge(interface_origins, component_origins)
    received = NamedTuple()

    for (name, component) in pairs((; land, sea_ice, ocean))
        component_boundaries = NamedTuple()
        receives = false
        for (origin, field_names) in pairs(boundaries(component))
            if haskey(interface_origins, origin) && !isnothing(interface_origins[origin])
                receives = true
            end
            fields = NamedTuple()
            for field_name in field_names
                fields = merge(fields, (; field_name => received_field(origins[origin], field_name, FT)))
            end
            component_boundaries = merge(component_boundaries, (; origin => fields))
        end

        # A surface none of whose interfaces is present keeps its own surface fluxes
        if receives
            received = merge(received, (; name => component_boundaries))
        else
            received = merge(received, (; name => nothing))
        end
    end

    return ComponentInterfaces(ao_interface,
                               ai_interface,
                               io_interface,
                               atmosphere_land_interface,
                               atmosphere_properties,
                               ocean_properties,
                               sea_ice_properties,
                               exchanger,
                               received,
                               total_fluxes,
                               properties,
                               surface_partition,
                               false)
end

# The field named `name` an origin gives the components that receive from it; zero where the origin is absent or gives
# no field of that name.
received_field(::Nothing, name, FT) = ZeroField(FT)
received_field(fields::NamedTuple, name, FT) = get(fields, name, ZeroField(FT))
received_field(exchanger::ComponentExchanger, name, FT) = get(exchanger.state, name, ZeroField(FT))
received_field(interface::SeaIceOceanInterface, name, FT) = getproperty(interface.fluxes, name)

function received_field(interface::AtmosphereInterface, name, FT)
    if hasproperty(interface.fluxes, name)
        return getproperty(interface.fluxes, name)
    else
        return getproperty(interface.state, name)
    end
end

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
