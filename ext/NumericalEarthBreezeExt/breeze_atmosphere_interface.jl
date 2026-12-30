using Oceananigans.Grids: Center
using Oceananigans.Operators: ℑxᶠᵃᵃ, ℑyᵃᶠᵃ
using Oceananigans.Fields: compute!, ZeroField
using Oceananigans.TimeSteppers: update_state!
using Breeze.AtmosphereModels: thermodynamic_density, dynamics_pressure,
                               specific_humidity, bottom_precipitation_flux
using Breeze.TerrainFollowingDiscretization: TerrainFollowingGrid
using GPUArraysCore: @allowscalar
using NumericalEarth.Atmospheres: AtmosphereThermodynamicsParameters
using NumericalEarth.EarthSystemModels: EarthSystemModel, component_model, surface_state
using NumericalEarth.EarthSystemModels.InterfaceComputations: interface_kernel_parameters, net_fluxes, WaterSurface, IceSurface
using NumericalEarth.NestedModels: NestedModel
using NumericalEarth.Radiations: SurfaceRadiationProperties, default_stefan_boltzmann_constant, default_water_emissivity

const BreezeAtmosphere          = Breeze.AtmosphereModel
const BreezeAtmosphereSim       = Simulation{<:Breeze.AtmosphereModel}
const BreezeRTM                 = Breeze.RadiativeTransferModel
const NestedBreezeAtmosphereSim = Simulation{<:NestedModel{<:Any, <:BreezeAtmosphereSim}}

# Callers in this file work in terms of the underlying `Breeze.AtmosphereModel`,
# and Simulation-typed entry points delegate to the Model-typed methods via the
# generic `component_model` unwrap defined in `EarthSystemModels`.

#####
##### Thermodynamics parameters
#####

# This is a _hack_: the parameters should ideally be derived from Breeze.ThermodynamicConstants,
# but the ESM similarity theory expects CliMA Thermodynamics parameters.
NumericalEarth.EarthSystemModels.thermodynamics_parameters(::BreezeAtmosphere) = AtmosphereThermodynamicsParameters(Float64)
NumericalEarth.EarthSystemModels.thermodynamics_parameters(atmos::BreezeAtmosphereSim) =
    NumericalEarth.EarthSystemModels.thermodynamics_parameters(component_model(atmos))

#####
##### Surface layer and boundary layer height
#####

# The MOST reference height is the lowest cell-center elevation above ground, ½·Δz(i,j,1).
# On a terrain-following grid this varies column-to-column, so fill it on-device; on any
# other grid it is horizontally uniform. Built once and cached in `interfaces.properties`.
@kernel function _fill_surface_layer_height!(z₁, atmos_grid)
    i, j = @index(Global, NTuple)
    @inbounds z₁[i, j, 1] = Oceananigans.zspacing(i, j, 1, atmos_grid, Center(), Center(), Center()) / 2
end

function NumericalEarth.EarthSystemModels.surface_layer_height(atmosphere::BreezeAtmosphere, exchange_grid)
    grid = atmosphere.grid
    if grid isa TerrainFollowingGrid
        # Terrain makes the AGL first-cell height vary per column → a 2-D field.
        z₁ = Oceananigans.Field{Center, Center, Nothing}(exchange_grid)
        launch!(architecture(exchange_grid), exchange_grid, interface_kernel_parameters(exchange_grid),
                _fill_surface_layer_height!, z₁, grid)
        return z₁
    else
        # Horizontally uniform → one scalar. Read once here (cached, not per step), so the
        # single host index into a possibly-stretched device Δz array is fine under @allowscalar.
        return @allowscalar Oceananigans.zspacing(1, 1, 1, grid, Center(), Center(), Center()) / 2
    end
end

NumericalEarth.EarthSystemModels.surface_layer_height(atmos::BreezeAtmosphereSim, exchange_grid) =
    NumericalEarth.EarthSystemModels.surface_layer_height(component_model(atmos), exchange_grid)

# Fallback boundary-layer height for the surface-flux convective gustiness, used when the
# atmosphere's turbulence closure diagnoses no z_i (e.g. closure = nothing).
const default_boundary_layer_height = 600 # m

# The boundary-layer height is the per-column z_i diagnosed by the turbulence closure when
# it provides one (e.g. Breeze's ScaleAdaptiveTKE writes it into its `zi` closure field).
NumericalEarth.EarthSystemModels.boundary_layer_height(atmosphere::BreezeAtmosphere) =
    hasproperty(atmosphere.closure_fields, :zi) ? atmosphere.closure_fields.zi :
                                                  default_boundary_layer_height

NumericalEarth.EarthSystemModels.boundary_layer_height(atmos::BreezeAtmosphereSim) =
    NumericalEarth.EarthSystemModels.boundary_layer_height(component_model(atmos))

#####
##### The state the atmosphere presents: its lowest level, read index for index on the exchange grid
#####

# The downwelling radiation at the surface face is negative in Breeze, as in the exchanged state. Breeze's bottom flux of
# every sedimenting condensate, liquid and frozen (positive down, kg m⁻² s⁻¹), enters as rain; Jˢⁿ stays zero. σ is
# NumericalEarth's default: Breeze's `stefan_bolzmann_constant` is not reachable from the model, so land emission pairs
# with atmospheric absorption only while Breeze keeps that default.
function NumericalEarth.EarthSystemModels.surface_state(atmosphere::Union{BreezeAtmosphere, BreezeAtmosphereSim})
    model = component_model(atmosphere)
    FT    = eltype(model.grid)
    rtm   = model.radiation

    if rtm isa BreezeRTM
        ℐꜜˢʷ = view(rtm.downwelling_shortwave_flux, :, :, 1)
        ℐꜜˡʷ = view(rtm.downwelling_longwave_flux, :, :, 1)
    else
        ℐꜜˢʷ = ZeroField(FT)
        ℐꜜˡʷ = ZeroField(FT)
    end

    # Breeze's diagnosed vapor mass fraction, not the scheme-dependent moisture prognostic; `dynamics_pressure` gives
    # the per-column pressure (a single scalar `base_pressure` would bias fluxes over terrain).
    return (u    = view(model.velocities.u, :, :, 1),
            v    = view(model.velocities.v, :, :, 1),
            T    = view(model.temperature, :, :, 1),
            p    = view(dynamics_pressure(model.dynamics), :, :, 1),
            q    = view(specific_humidity(model), :, :, 1),
            ℐꜜˢʷ = ℐꜜˢʷ,
            ℐꜜˡʷ = ℐꜜˡʷ,
            Jʳⁿ  = bottom_precipitation_flux(model),
            Jˢⁿ  = ZeroField(FT),
            stefan_boltzmann_constant = convert(FT, default_stefan_boltzmann_constant))
end

# The exchanger holds the atmosphere's own lowest level, which a correction would overwrite.
function NumericalEarth.EarthSystemModels.InterfaceComputations.ComponentExchanger(atmosphere::BreezeAtmosphere, exchange_grid;
                                                                                   correction::Nothing = nothing)
    atmosphere_size = (size(atmosphere.grid, 1), size(atmosphere.grid, 2))
    exchange_size = (size(exchange_grid, 1), size(exchange_grid, 2))
    atmosphere_size == exchange_size ||
        throw(ArgumentError("The Breeze atmosphere's horizontal size $atmosphere_size must match the exchange grid's $exchange_size."))

    return ComponentExchanger(surface_state(atmosphere), nothing)
end

NumericalEarth.EarthSystemModels.InterfaceComputations.ComponentExchanger(atmos::BreezeAtmosphereSim, exchange_grid; kw...) =
    NumericalEarth.EarthSystemModels.InterfaceComputations.ComponentExchanger(component_model(atmos), exchange_grid; kw...)

# The precipitation is diagnosed at each coupling point.
function NumericalEarth.EarthSystemModels.interpolate_state!(exchanger, exchange_grid, atmosphere::BreezeAtmosphere, coupled_model)
    compute!(exchanger.state.Jʳⁿ)
    return nothing
end

NumericalEarth.EarthSystemModels.interpolate_state!(exchanger, exchange_grid, atmos::BreezeAtmosphereSim, coupled_model) =
    NumericalEarth.EarthSystemModels.interpolate_state!(exchanger, exchange_grid, component_model(atmos), coupled_model)

#####
##### Net fluxes: extract coupling flux fields from Breeze boundary conditions
#####

function NumericalEarth.EarthSystemModels.InterfaceComputations.net_fluxes(atmosphere::BreezeAtmosphere)
    # Momentum flux fields (direct FluxBoundaryCondition on ρu, ρv)
    ρu = atmosphere.momentum.ρu.boundary_conditions.bottom.condition
    ρv = atmosphere.momentum.ρv.boundary_conditions.bottom.condition

    # BulkDrag bottoms would break the extraction below and double-count the coupler's stress.
    ρu isa Oceananigans.Field || throw(ArgumentError(
        "the atmosphere's bottom momentum boundary condition is $(summary(ρu)), not a coupling " *
        "flux field, so its surface stress cannot come from the coupler. Build the atmosphere " *
        "without `bottom_drag_coefficient` (Breeze `BulkDrag`) when coupling to land or ocean."))

    ρE = thermodynamic_density(atmosphere.formulation).boundary_conditions.bottom.condition.condition

    # Moisture flux field
    ρqᵛᵉ = atmosphere.moisture_density.boundary_conditions.bottom.condition

    return (; ρu, ρv, ρE, ρqᵛᵉ)
end

NumericalEarth.EarthSystemModels.InterfaceComputations.net_fluxes(atmos::BreezeAtmosphereSim) =
    NumericalEarth.EarthSystemModels.InterfaceComputations.net_fluxes(component_model(atmos))

#####
##### Assemble ESM similarity-theory fluxes into Breeze bottom BCs,
##### weighting each surface's contribution by the surface partition:
##### open ocean ℵᵒᶜ (1 - ℵˢⁱ), sea ice ℵᵒᶜ ℵˢⁱ, land (1 - ℵᵒᶜ).
#####

# Each surface's fluxes per unit area of the surface, and the shares of the cell
function NumericalEarth.EarthSystemModels.boundaries(atmosphere::Union{BreezeAtmosphere, BreezeAtmosphereSim})
    names = (:sensible_heat, :water_vapor, :x_momentum, :y_momentum)
    if component_model(atmosphere).radiation isa BreezeRTM
        names = (names..., :upwelling_longwave, :absorbed_longwave, :reflected_shortwave)
    end
    return (atmosphere_ocean_interface   = names,
            atmosphere_sea_ice_interface = names,
            atmosphere_land_interface    = names,
            surface_partition            = (:ocean_fraction,),
            sea_ice                      = (:area_fraction,))
end

# Center-located partition-weighted stress, interpolated to the face-located ρu/ρv
# only after weighting.
@inline function ρτᶜᶜᶜ(i, j, k, grid, ρτᵃᵒ, ρτᵃⁱ, ρτᵃˡ, ℵᵒᶜ, ℵˢⁱ)
    @inbounds begin
        ℵᵒᶜᵢ = ℵᵒᶜ[i, j, k]
        ℵˢⁱᵢ = ℵˢⁱ[i, j, k]
        return ℵᵒᶜᵢ * ((1 - ℵˢⁱᵢ) * ρτᵃᵒ[i, j, k] + ℵˢⁱᵢ * ρτᵃⁱ[i, j, k]) + (1 - ℵᵒᶜᵢ) * ρτᵃˡ[i, j, k]
    end
end

@kernel function _assemble_net_atmosphere_fluxes!(net, ao_fluxes, ai_fluxes, al_fluxes, ℵᵒᶜ, ℵˢⁱ, grid)
    i, j = @index(Global, NTuple)
    @inbounds begin
        ℵᵒᶜᵢ = ℵᵒᶜ[i, j, 1]
        ℵˢⁱᵢ = ℵˢⁱ[i, j, 1]

        Qc = ℵᵒᶜᵢ * ((1 - ℵˢⁱᵢ) * ao_fluxes.sensible_heat[i, j, 1] + ℵˢⁱᵢ * ai_fluxes.sensible_heat[i, j, 1]) + (1 - ℵᵒᶜᵢ) * al_fluxes.sensible_heat[i, j, 1]
        Fv = ℵᵒᶜᵢ * ((1 - ℵˢⁱᵢ) * ao_fluxes.water_vapor[i, j, 1]   + ℵˢⁱᵢ * ai_fluxes.water_vapor[i, j, 1])   + (1 - ℵᵒᶜᵢ) * al_fluxes.water_vapor[i, j, 1]

        net.ρu[i, j, 1] = ℑxᶠᵃᵃ(i, j, 1, grid, ρτᶜᶜᶜ, ao_fluxes.x_momentum, ai_fluxes.x_momentum, al_fluxes.x_momentum, ℵᵒᶜ, ℵˢⁱ)
        net.ρv[i, j, 1] = ℑyᵃᶠᵃ(i, j, 1, grid, ρτᶜᶜᶜ, ao_fluxes.y_momentum, ai_fluxes.y_momentum, al_fluxes.y_momentum, ℵᵒᶜ, ℵˢⁱ)
        net.ρE[i, j, 1] = Qc   # sensible heat only; latent heat handled by moisture flux
        net.ρqᵛᵉ[i, j, 1] = Fv
    end
end

# The surface the radiative transfer model sees: the emissivity that absorbs what the surfaces absorb, the temperature
# whose emission is what they emit, and the albedo that reflects what they reflect where the sun shines, each surface
# weighted by the share of the cell it covers. The downwelling fluxes at k = 1 are negative.
@kernel function _assemble_lower_boundary!(surface_temperature, surface_emissivity, direct_surface_albedo,
                                           diffuse_surface_albedo, ao_fluxes, ai_fluxes, al_fluxes, ℵᵒᶜ, ℵˢⁱ,
                                           ℐꜜˢʷ, ℐꜜˡʷ, σ)
    i, j = @index(Global, NTuple)
    @inbounds begin
        ℵᵒᶜᵢ = ℵᵒᶜ[i, j, 1]
        ℵˢⁱᵢ = ℵˢⁱ[i, j, 1]

        ℐₐˡʷ = ℵᵒᶜᵢ * ((1 - ℵˢⁱᵢ) * ao_fluxes.absorbed_longwave[i, j, 1]   + ℵˢⁱᵢ * ai_fluxes.absorbed_longwave[i, j, 1])   + (1 - ℵᵒᶜᵢ) * al_fluxes.absorbed_longwave[i, j, 1]
        ℐꜛˡʷ = ℵᵒᶜᵢ * ((1 - ℵˢⁱᵢ) * ao_fluxes.upwelling_longwave[i, j, 1]  + ℵˢⁱᵢ * ai_fluxes.upwelling_longwave[i, j, 1])  + (1 - ℵᵒᶜᵢ) * al_fluxes.upwelling_longwave[i, j, 1]
        ℐᵣˢʷ = ℵᵒᶜᵢ * ((1 - ℵˢⁱᵢ) * ao_fluxes.reflected_shortwave[i, j, 1] + ℵˢⁱᵢ * ai_fluxes.reflected_shortwave[i, j, 1]) + (1 - ℵᵒᶜᵢ) * al_fluxes.reflected_shortwave[i, j, 1]

        ϵ = ℐₐˡʷ / ℐꜜˡʷ[i, j, 1]
        T = (ℐꜛˡʷ / (σ * ϵ))^(one(ϵ) / 4)
        α = ifelse(ℐꜜˢʷ[i, j, 1] < 0, - ℐᵣˢʷ / ℐꜜˢʷ[i, j, 1], direct_surface_albedo[i, j, 1])

        surface_emissivity[i, j, 1]     = ϵ
        surface_temperature[i, j, 1]    = T
        direct_surface_albedo[i, j, 1]  = α
        diffuse_surface_albedo[i, j, 1] = α
    end
end

function NumericalEarth.EarthSystemModels.apply_boundaries!(atmosphere::Union{BreezeAtmosphere, BreezeAtmosphereSim},
                                                            boundaries::NamedTuple)
    model = component_model(atmosphere)
    grid  = model.grid
    arch  = architecture(grid)

    ocean   = boundaries.atmosphere_ocean_interface
    sea_ice = boundaries.atmosphere_sea_ice_interface
    land    = boundaries.atmosphere_land_interface
    ℵᵒᶜ     = boundaries.surface_partition.ocean_fraction
    ℵˢⁱ     = boundaries.sea_ice.area_fraction

    launch!(arch, grid, interface_kernel_parameters(grid),
            _assemble_net_atmosphere_fluxes!,
            net_fluxes(model),
            ocean,
            sea_ice,
            land,
            ℵᵒᶜ,
            ℵˢⁱ,
            grid)

    rtm = model.radiation
    if rtm isa BreezeRTM
        surface = rtm.surface_radiation
        launch!(arch, grid, :xy,
                _assemble_lower_boundary!,
                surface.surface_temperature,
                surface.surface_emissivity,
                surface.direct_surface_albedo,
                surface.diffuse_surface_albedo,
                ocean,
                sea_ice,
                land,
                ℵᵒᶜ,
                ℵˢⁱ,
                rtm.downwelling_shortwave_flux,
                rtm.downwelling_longwave_flux,
                convert(eltype(grid), default_stefan_boltzmann_constant))
    end

    return nothing
end

#####
##### The radiative transfer model
#####

radiative_transfer_model(atmosphere::BreezeAtmosphereSim) = atmosphere.model.radiation
radiative_transfer_model(atmosphere::NestedBreezeAtmosphereSim) = radiative_transfer_model(atmosphere.model.child)

# At iteration 0 the radiative transfer model solves again over the surface of the first coupling point, before the
# first fluxes.
function Oceananigans.initialize!(model::EarthSystemModel{<:Union{BreezeAtmosphereSim, NestedBreezeAtmosphereSim}})
    Oceananigans.initialize!(model.interfaces.exchanger, model)
    if model.clock.iteration == 0 && radiative_transfer_model(model.atmosphere) isa BreezeRTM
        update_state!(model)
        update_state!(component_model(model.atmosphere); compute_tendencies=false)
    end
    return nothing
end

# The ocean and the sea ice radiate through these optics by default; a land radiates through the optics its coupling is
# given.
function NumericalEarth.EarthSystemModels.surface_radiative_properties(atmosphere::Union{BreezeAtmosphere, BreezeAtmosphereSim},
                                                                      ::WaterSurface)
    if component_model(atmosphere).radiation isa BreezeRTM
        return SurfaceRadiationProperties(0.05, default_water_emissivity)
    else
        return nothing
    end
end

function NumericalEarth.EarthSystemModels.surface_radiative_properties(atmosphere::Union{BreezeAtmosphere, BreezeAtmosphereSim},
                                                                      ::IceSurface)
    if component_model(atmosphere).radiation isa BreezeRTM
        return SurfaceRadiationProperties(0.7, 1.0)
    else
        return nothing
    end
end

#####
##### CFL wizard support
#####

Oceananigans.Advection.cell_advection_timescale(model::NumericalEarth.EarthSystemModel{<:BreezeAtmosphere}) =
    cell_advection_timescale(model.atmosphere)

Oceananigans.Advection.cell_advection_timescale(model::NumericalEarth.EarthSystemModel{<:BreezeAtmosphereSim}) =
    cell_advection_timescale(component_model(model.atmosphere))

Oceananigans.Diagnostics.cell_diffusion_timescale(model::NumericalEarth.EarthSystemModel{<:BreezeAtmosphere}) =
    cell_diffusion_timescale(model.atmosphere)

Oceananigans.Diagnostics.cell_diffusion_timescale(model::NumericalEarth.EarthSystemModel{<:BreezeAtmosphereSim}) =
    cell_diffusion_timescale(component_model(model.atmosphere))
