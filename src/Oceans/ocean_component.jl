#####
##### An Oceananigans ocean as a component of an Earth system model
#####

using Oceananigans.Grids: znode
using Oceananigans.Operators: Δz, Δzᶜᶜᶜ
using Oceananigans.Simulations: Callback, IterationInterval, TimeStepCallsite
using Oceananigans.Units: Time

using ..EarthSystemModels: AtmosphereSurfaceFluxes, SeaIceOceanFluxes, WaterSurface, SimilarityTheoryFluxes, BulkTemperature,
                           DegreesCelsius, includes_atmosphere, spanning_radiative_properties, surface_state,
                           default_latent_heat_of_fusion
using ..EarthSystemModels.InterfaceComputations: ImpureSaturationSpecificHumidity, RelativeVelocity

using ClimaSeaIce.SeaIceThermodynamics: melting_temperature, LinearLiquidus
using Thermodynamics: Thermodynamics as AtmosphericThermodynamics

#####
##### Frazil: the ocean below its freezing point warms back to it, its heat going to the ice that forms
#####

struct Frazil{L, F}
    liquidus :: L
    heat     :: F   # 𝒬ᶠʳᶻ ≤ 0: the heat drawn from the ice to warm the column back to its freezing point
end

"""
$(SIGNATURES)

Frazil formation, an option of `ocean_simulation`: at the end of each ocean step the ocean below its freezing point,
the melting temperature of `liquidus`, warms back to it. The heat drawn, `𝒬ᶠʳᶻ`, goes to the sea ice when one is
coupled, whose liquidus then replaces `liquidus`; otherwise it is discarded.
"""
Frazil(FT = Oceananigans.defaults.FloatType; liquidus = LinearLiquidus(FT)) = Frazil(liquidus, nothing)

Base.summary(frazil::Frazil) = string("Frazil with ", nameof(typeof(frazil.liquidus)))


function (frazil::Frazil)(simulation)
    model = simulation.model
    grid  = model.grid
    ρᵒᶜ   = reference_density(simulation)
    cᵒᶜ   = heat_capacity(simulation)
    Δt    = convert(eltype(grid), simulation.Δt)

    launch!(architecture(grid), grid, :xy, _frazil!,
            frazil.heat, model.tracers.T, model.tracers.S, frazil.liquidus, grid, ρᵒᶜ, cᵒᶜ, Δt)

    return nothing
end

@kernel function _frazil!(𝒬ᶠʳᶻ, Tᵒᶜ, Sᵒᶜ, liquidus, grid, ρᵒᶜ, cᵒᶜ, Δt)
    i, j  = @index(Global, NTuple)
    Nz    = size(grid, 3)
    δ𝒬ᶠʳᶻ = zero(grid)

    for k = Nz:-1:1
        @inbounds begin
            Δz = Δzᶜᶜᶜ(i, j, k, grid)
            Tᵏ = Tᵒᶜ[i, j, k]
            Sᵏ = Sᵒᶜ[i, j, k]
        end
        z        = znode(i, j, k, grid, Center(), Center(), Center())
        Tₘ       = melting_temperature(liquidus, Sᵏ, z)
        freezing = Tᵏ < Tₘ
        δE       = freezing * ρᵒᶜ * cᵒᶜ * (Tₘ - Tᵏ)
        @inbounds Tᵒᶜ[i, j, k] = ifelse(freezing, Tₘ, Tᵏ)
        δ𝒬ᶠʳᶻ -= δE * Δz / Δt
    end

    @inbounds 𝒬ᶠʳᶻ[i, j, 1] = δ𝒬ᶠʳᶻ
end

frazil(ocean) = haskey(ocean.callbacks, :frazil) ? ocean.callbacks[:frazil].func : nothing

# The frazil heat is read at the coupling point after the ocean's step, so a restart carries it.
Oceananigans.prognostic_state(frazil::Frazil)                 = (; heat = Oceananigans.prognostic_state(frazil.heat))
Oceananigans.restore_prognostic_state!(frazil::Frazil, state) = Oceananigans.restore_prognostic_state!(frazil.heat, state.heat)

#####
##### What the ocean presents
#####

ocean_constants(ocean) = (reference_density     = reference_density(ocean),
                          heat_capacity         = heat_capacity(ocean),
                          latent_heat_of_fusion = default_latent_heat_of_fusion)

surface_height_state(::Nothing,     grid) = NamedTuple()
surface_height_state(free_surface, grid)  = (; surface_height = horizontal_view(free_surface.displacement, size(grid, 3) + 1))

frazil_state(::Nothing, grid) = (; frazil_heat = ZeroField(eltype(grid)))
frazil_state(frazil, grid)    = (; frazil_heat = frazil.heat, liquidus = frazil.liquidus)

@inline wet_column(i, j, k, grid) = !inactive_node(i, j, size(grid, 3), grid, Center(), Center(), Center())

@inline function surface_potential_temperature(i, j, k, grid, Θ, S)
    kᴺ = size(grid, 3)
    return @inbounds θ_from_Θ(max(0, S[i, j, kᴺ]), Θ[i, j, kᴺ])
end

# The top level of the ocean: views of its conservative temperature (its temperature tracer), salinity, velocities and
# surface height; lazily, its potential temperature, near-surface vertical tracer diffusivity and wet columns; its
# constants.
function EarthSystemModels.surface_state(ocean::OceananigansModelSimulations)
    model             = ocean.model
    grid              = model.grid
    kᴺ                = size(grid, 3)
    temperature_index = findfirst(==(:T), keys(model.tracers))

    θ = KernelFunctionOperation{Center, Center, Nothing}(surface_potential_temperature, grid, model.tracers.T, model.tracers.S)
    κ = KernelFunctionOperation{Center, Center, Nothing}(Σκzᴺ, grid, model.closure, model.closure_fields,
                                                         Val(temperature_index), model.clock, Oceananigans.fields(model))
    ℵ = KernelFunctionOperation{Center, Center, Nothing}(wet_column, grid)

    state = (temperature              = θ,
             conservative_temperature = horizontal_view(model.tracers.T,     kᴺ),
             salinity                 = horizontal_view(model.tracers.S,     kᴺ),
             x_velocity               = horizontal_view(model.velocities.u, kᴺ),
             y_velocity               = horizontal_view(model.velocities.v, kᴺ))

    return merge(state,
                 surface_height_state(model.free_surface, grid),
                 (; vertical_diffusivity = κ),
                 ocean_constants(ocean),
                 (; temperature_units = DegreesCelsius()),
                 frazil_state(frazil(ocean), grid),
                 (; area_fraction = ℵ))
end

# The velocity the ice's drag reads: the ocean's top level, or its thickness-weighted mean over the top
# `drag_reference_depth` meters of the wet column (the top cell where the column holds no water).
function InterfaceComputations.derived_state(f::SeaIceOceanFluxes, ocean::OceananigansModelSimulations)
    grid = ocean.model.grid
    u, v = ocean.model.velocities.u, ocean.model.velocities.v
    return surface_layer_velocities(u, v, grid, f.drag_reference_depth)
end

surface_layer_velocities(u, v, grid, ::Nothing) =
    (surface_layer_x_velocity = horizontal_view(u, size(grid, 3)),
     surface_layer_y_velocity = horizontal_view(v, size(grid, 3)))

function surface_layer_velocities(u, v, grid, depth)
    H = convert(eltype(grid), depth)
    return (surface_layer_x_velocity = KernelFunctionOperation{Face, Center, Nothing}(surface_layer_average, grid, Face(), Center(), u, H),
            surface_layer_y_velocity = KernelFunctionOperation{Center, Face, Nothing}(surface_layer_average, grid, Center(), Face(), v, H))
end

@inline function surface_layer_average(i, j, k, grid, ℓx, ℓy, c, H)
    kᴺ = size(grid, 3)
    ∫c = zero(grid)
    ∫z = zero(grid)
    z  = zero(grid)
    for k′ = kᴺ:-1:1
        Δzₖ = Δz(i, j, k′, grid, ℓx, ℓy, Center()) * !peripheral_node(i, j, k′, grid, ℓx, ℓy, Center())
        δ   = min(Δzₖ, max(zero(grid), H - z))
        ∫c += δ * @inbounds c[i, j, k′]
        ∫z += δ
        z  += Δzₖ
    end
    return ifelse(∫z > 0, ∫c / ∫z, @inbounds c[i, j, kᴺ])
end

#####
##### What the ocean receives
#####

# An ocean receives at its top, and applies everything at once into its boundary-condition storage.
EarthSystemModels.boundaries(::Union{OceananigansModelSimulations, SlabOcean}) =
    (; top = (:sensible_heat,
              :latent_heat,
              :water_vapor,
              :upwelling_longwave,
              :absorbed_longwave,
              :transmitted_shortwave,
              :interface_heat,
              :freshwater,
              :salt,
              :meltwater_heat,
              :rainfall,
              :snowfall,
              :intercepted_snowfall,
              :runoff,
              :icebergs,
              :pressure,
              :x_momentum             => (Face(), Center(), nothing),
              :y_momentum             => (Center(), Face(), nothing),
              :x_momentum_coefficient => (Face(), Center(), nothing),
              :y_momentum_coefficient => (Center(), Face(), nothing)))

function EarthSystemModels.apply_boundaries!(ocean::OceananigansModelSimulations, boundaries)
    model       = ocean.model
    grid        = model.grid
    storage     = flux_storage(model)
    penetrating = get_radiative_forcing(ocean)

    compute_absorption_coefficient!(penetrating, Time(model.clock.time))
    assemble_ocean_fluxes!(storage, boundaries.top, grid, model.tracers.T, penetrating, ocean_constants(ocean))

    grid isa MutableGridOfSomeKind && fill_halo_regions!(storage.η)
    set_barotropic_potential!(forcing_barotropic_potential(ocean), boundaries.top.pressure, reference_density(ocean))
    return nothing
end

# A slab ocean keeps only its temperature flux.
function EarthSystemModels.apply_boundaries!(ocean::SlabOcean, boundaries)
    storage = (u                       = nothing,
               v                       = nothing,
               u_coefficient           = nothing,
               v_coefficient           = nothing,
               T                       = ocean.temperature_flux,
               S                       = nothing,
               η                       = nothing,
               freshwater_heat_content = nothing)

    assemble_ocean_fluxes!(storage, boundaries.top, ocean.grid, ocean.temperature, nothing, ocean_constants(ocean))
    return nothing
end

assemble_ocean_fluxes!(storage, top, grid, Θ, penetrating, constants) =
    launch!(architecture(grid), grid, :xy, _assemble_ocean_fluxes!, storage, top, grid, Θ, penetrating,
            map(Base.Fix1(convert, eltype(grid)), constants))

# The atmosphere's pressure forces the ocean as a barotropic potential `p / ρᵒᶜ`.
set_barotropic_potential!(::Nothing, p, ρᵒᶜ) = nothing

function set_barotropic_potential!(potential, p, ρᵒᶜ)
    potential .= p / ρᵒᶜ
    fill_halo_regions!(potential)
    return nothing
end

# The ocean converts the fluxes it receives to its kinematic fluxes, adding the fusion heat of the snow and icebergs it
# melts.
@kernel function _assemble_ocean_fluxes!(J, top, grid, Θ, penetrating, constants)
    i, j  = @index(Global, NTuple)
    kᴺ    = size(grid, 3)
    ρᵒᶜ   = constants.reference_density
    ρᵒᶜ⁻¹ = 1 / ρᵒᶜ
    cᵒᶜ⁻¹ = 1 / constants.heat_capacity
    ℒᶠ    = constants.latent_heat_of_fusion

    @inbounds begin
        𝒬ᵀ   = top.sensible_heat[i, j, 1]
        𝒬ᵛ   = top.latent_heat[i, j, 1]
        Jᵛ   = top.water_vapor[i, j, 1]
        Jʳⁿ  = top.rainfall[i, j, 1]
        Jˢⁿ  = top.snowfall[i, j, 1]
        Pˢⁿ  = top.intercepted_snowfall[i, j, 1]
        Jˡⁿ  = top.runoff[i, j, 1]
        Jⁱᵇ  = top.icebergs[i, j, 1]
        𝒬ⁱⁿ  = top.interface_heat[i, j, 1]
        ℐꜛˡʷ = top.upwelling_longwave[i, j, 1]
        ℐₐˡʷ = top.absorbed_longwave[i, j, 1]
        ℐₜˢʷ = top.transmitted_shortwave[i, j, 1]
        Tᵒᶜ  = Θ[i, j, kᴺ]
    end

    # Freshwater positive into the ocean: rain, runoff, icebergs and the snow the ice does not intercept, less
    # evaporation, and the ice and snow mass the ice loses to the ocean.
    Jʷao = (Jʳⁿ + Jˡⁿ + Jⁱᵇ + Jˢⁿ - Pˢⁿ) * ρᵒᶜ⁻¹ - Jᵛ * ρᵒᶜ⁻¹
    Jʷio = @inbounds top.freshwater[i, j, 1] / ρᵒᶜ

    Qss   = shortwave_radiative_forcing(i, j, grid, penetrating, ℐₜˢʷ, constants)
    ΣQao  = (𝒬ᵀ + 𝒬ᵛ) + ℒᶠ * (Jˢⁿ - Pˢⁿ + Jⁱᵇ)
    ΣQrad = ℐꜛˡʷ + ℐₐˡʷ + Qss

    inactive = inactive_node(i, j, kᴺ, grid, Center(), Center(), Center())

    @inbounds begin
        Jᵀ = ΣQao * ρᵒᶜ⁻¹ * cᵒᶜ⁻¹ + 𝒬ⁱⁿ * ρᵒᶜ⁻¹ * cᵒᶜ⁻¹ + ΣQrad * ρᵒᶜ⁻¹ * cᵒᶜ⁻¹
        Jˢ = top.salt[i, j, 1]
        Jᴴ = Tᵒᶜ * Jʷao - top.meltwater_heat[i, j, 1] * ρᵒᶜ⁻¹ * cᵒᶜ⁻¹
        τˣ = top.x_momentum[i, j, 1] * ρᵒᶜ⁻¹
        τʸ = top.y_momentum[i, j, 1] * ρᵒᶜ⁻¹
        λˣ = top.x_momentum_coefficient[i, j, 1] * ρᵒᶜ⁻¹
        λʸ = top.y_momentum_coefficient[i, j, 1] * ρᵒᶜ⁻¹

        # A branch rather than one `ifelse` per store: with CUDA.jl's external NVPTX back-end
        # (NVPTX_LLVM_Backend_jll 23.1.1 and 23.1.2), the eight `ifelse`-guarded stores
        # segfault the PTX instruction selector (`NVPTXDAGToDAGISel::tryLDG`).
        if inactive
            store!(J.u,                       i, j, zero(grid))
            store!(J.v,                       i, j, zero(grid))
            store!(J.u_coefficient,           i, j, zero(grid))
            store!(J.v_coefficient,           i, j, zero(grid))
            store!(J.T,                       i, j, zero(grid))
            store!(J.S,                       i, j, zero(grid))
            store!(J.η,                       i, j, zero(grid))
            store!(J.freshwater_heat_content, i, j, zero(grid))
        else
            store!(J.u,                       i, j, τˣ)
            store!(J.v,                       i, j, τʸ)
            store!(J.u_coefficient,           i, j, λˣ)
            store!(J.v_coefficient,           i, j, λʸ)
            store!(J.T,                       i, j, Jᵀ)
            store!(J.S,                       i, j, Jˢ)
            store!(J.η,                       i, j, Jʷao + Jʷio)
            store!(J.freshwater_heat_content, i, j, Jᴴ)
        end
    end
end

#####
##### An ocean's coupling with the components spanning the cell
#####

default_ocean_specific_humidity(FT) = ImpureSaturationSpecificHumidity(AtmosphericThermodynamics.Liquid(), convert(FT, 0.98))

const OceanComponents = Union{OceananigansModelSimulations, SlabOcean, PrescribedOcean}

function EarthSystemModels.default_formulation(spanning::NamedTuple, ocean::OceanComponents)
    includes_atmosphere(spanning) || return nothing

    FT                   = eltype(Grids.grid(ocean))
    radiative_properties = spanning_radiative_properties(spanning, WaterSurface())
    interface_state      = (temperature       = BulkTemperature(),
                            specific_humidity = default_ocean_specific_humidity(FT))

    return AtmosphereSurfaceFluxes(WaterSurface(), SimilarityTheoryFluxes(FT), interface_state, RelativeVelocity(), radiative_properties)
end
