"""
$(TYPEDSIGNATURES)

Canopy-air heat and moisture storage for `SlabLand(surface_storage=...)`.
`layer_depth` is the air-layer depth in meters, supplied as a number or a horizontal field.
The stored temperature and specific humidity are the atmosphere–land coupling's, initialized by its first solve.

```jldoctest
using NumericalEarth

PrognosticCanopyAir(layer_depth=12)

# output
PrognosticCanopyAir(hᵃᶜᵃⁿ=12.0)
```
"""
struct PrognosticCanopyAir{H}
    layer_depth :: H
end

PrognosticCanopyAir(FT::Type = Oceananigans.defaults.FloatType; layer_depth=10) =
    PrognosticCanopyAir(convert_if_number(FT, layer_depth))

"""
$(TYPEDSIGNATURES)

Ground heat storage for `SlabLand(surface_storage=...)`.
`heat_capacity` is the areal heat capacity in J m⁻² K⁻¹, supplied as a number or a
horizontal field. The bulk land heat capacity describes the soil below the ground surface.
The stored temperature is the atmosphere–land coupling's, initialized by its first solve.

```jldoctest
using NumericalEarth

PrognosticSkin()

# output
PrognosticSkin(C=100000.0)
```
"""
struct PrognosticSkin{C}
    heat_capacity :: C
end

PrognosticSkin(FT::Type = Oceananigans.defaults.FloatType; heat_capacity=1e5) =
    PrognosticSkin(convert_if_number(FT, heat_capacity))

const SurfaceStorage = Union{PrognosticCanopyAir, PrognosticSkin}

Base.summary(s::PrognosticCanopyAir) = string("PrognosticCanopyAir(hᵃᶜᵃⁿ=", prettysummary(s.layer_depth), ")")
Base.summary(s::PrognosticSkin) = string("PrognosticSkin(C=", prettysummary(s.heat_capacity), ")")
Base.show(io::IO, s::SurfaceStorage) = print(io, summary(s))

# A land with surface storage presents its parameter; the coupling holds the stored state.
storage_state(::Nothing)              = NamedTuple()
storage_state(s::PrognosticSkin)      = (; skin_heat_capacity = s.heat_capacity)
storage_state(s::PrognosticCanopyAir) = (; canopy_air_depth   = s.layer_depth)

function InterfaceComputations.validate_surface_storage(land::SlabLand, state)
    storage = land.surface_storage
    compatible = isnothing(storage) ||
                 (storage isa PrognosticCanopyAir && state isa CanopyInterface) ||
                 (storage isa PrognosticSkin && state isa NamedTuple && state.temperature isa EnergyBalanceTemperature)
    compatible || throw(ArgumentError("$(summary(storage)) is incompatible with the interface state formulation."))
    return nothing
end

soil_hydrology(hydrology) = hydrology
soil_hydrology(hydrology::InterceptingHydrology) = hydrology.soil

# The plant-stress endpoints are fixed by the soil's retention curve, so they are evaluated once.
(s::InterfaceComputations.SaturationAtSuction)(land::SlabLand) =
    saturation_at_suction(soil_hydrology(land.hydrology), s.suction_head, Grids.grid(land))

function saturation_at_suction(hydrology::VariablySaturatedHydrology, suction_head, grid)
    saturation = KernelFunctionOperation{Center, Center, Nothing}(effective_saturation, grid, hydrology.retention_curve,
                                                                  convert(eltype(grid), suction_head))
    return compute!(Field(saturation))
end

saturation_at_suction(hydrology, suction_head, grid) =
    throw(ArgumentError("PlantAvailableWaterStress requires soil water retention physics."))

function (d::InterfaceComputations.SoilVaporDiffusivity)(land::SlabLand)
    vapor = d.vapor_exchange
    return soil_vapor_diffusivity(soil_hydrology(land.hydrology), vapor.tortuosity, vapor, land.saturation, Grids.grid(land))
end

soil_vapor_diffusivity(hydrology, ::ConstantTortuosity, vapor, saturation, grid) = vapor.molecular_diffusivity

function soil_vapor_diffusivity(hydrology::VariablySaturatedHydrology, ::PowerLawTortuosity, vapor, saturation, grid)
    return KernelFunctionOperation{Center, Center, Nothing}(surface_vapor_diffusivity, grid,
        saturation, hydrology.porosity, hydrology.residual_liquid_fraction, vapor)
end

@inline function surface_vapor_diffusivity(i, j, k, grid, saturation, porosity, residual, vapor)
    FT = eltype(grid)
    ν = convert(FT, stateindex(porosity, i, j, 1))
    θʳ = convert(FT, stateindex(residual, i, j, 1))
    θˡ = θʳ + saturation[i, j, 1] * (ν - θʳ)
    return effective_vapor_diffusivity(vapor, ν, θˡ)
end
