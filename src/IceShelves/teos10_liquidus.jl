using DocStringExtensions: TYPEDEF, TYPEDSIGNATURES

"""
$(TYPEDEF)

The TEOS-10 freezing point of seawater: the Conservative Temperature at which seawater of
Absolute Salinity ``Sᴬ`` (g/kg) freezes at sea pressure ``p`` (dbar), given by `SeawaterPolynomials.TEOS10.θᶠʳ`,
the polynomial fit `gsw_CT_freezing_poly` of the Gibbs SeaWater toolbox (McDougall et al., 2014), which is
accurate to 6 × 10⁻⁴ K. The sea pressure at depth ``z ≤ 0`` is ``p = - ρ₀ g z``.

It is the default liquidus of [`IceShelfOceanInterface`](@ref). The `saturation_fraction` of
dissolved air lies between 0 (air-free) and 1 (air-saturated). The liquidus is nonlinear in ``Sᴬ``,
so the three-equation solve is repeated `iterations` times, each with the liquidus linearized about
the previous interface salinity.
"""
struct TEOS10Liquidus{FT}
    reference_density :: FT
    gravitational_acceleration :: FT
    saturation_fraction :: FT
    iterations :: Int
end

"""
$(TYPEDSIGNATURES)

Construct a [`TEOS10Liquidus`](@ref).

```jldoctest
using NumericalEarth.IceShelves: TEOS10Liquidus, melting_temperature

liquidus = TEOS10Liquidus()
round(melting_temperature(liquidus, 34.5, -500), digits = 4)

# output

-2.2671
```
"""
function TEOS10Liquidus(FT::DataType = Oceananigans.defaults.FloatType;
                        reference_density = 1020,
                        gravitational_acceleration = Oceananigans.defaults.gravitational_acceleration,
                        saturation_fraction = 1,
                        iterations = 3)

    return TEOS10Liquidus(convert(FT, reference_density),
                          convert(FT, gravitational_acceleration),
                          convert(FT, saturation_fraction),
                          iterations)
end

# dbar
@inline sea_pressure(liquidus::TEOS10Liquidus, z) =
    - liquidus.reference_density * liquidus.gravitational_acceleration * z / 10_000

@inline SeaIceThermodynamics.melting_temperature(liquidus::TEOS10Liquidus, Sᴬ, z) =
    θᶠʳ(Sᴬ, sea_pressure(liquidus, z), liquidus.saturation_fraction)

@inline melting_temperature_salinity_derivative(liquidus::TEOS10Liquidus, Sᴬ, z) =
    ∂Sᴬ_θᶠʳ(Sᴬ, sea_pressure(liquidus, z), liquidus.saturation_fraction)

# Tangent to the liquidus at (Sᴬ, z), so the linearization is exact at Sᴬ.
@inline function linearize(liquidus::TEOS10Liquidus, Sᴬ, z)
    Sᴬ⁺ = max(Sᴬ, zero(Sᴬ))
    m = - melting_temperature_salinity_derivative(liquidus, Sᴬ⁺, z)
    T₀ = melting_temperature(liquidus, Sᴬ⁺, z) + m * Sᴬ⁺
    return LinearLiquidus(T₀, m, zero(T₀))
end

# Relinearize about each new interface salinity, `liquidus.iterations` times.
@inline function InterfaceComputations.ice_ocean_interface_heat_flux(flux_formulation, ocean_state, ice_state, liquidus::TEOS10Liquidus,
                                                                     zᵈ, properties, ℰ, u★)
    FT = typeof(ocean_state.S)
    𝒬  = zero(FT)
    Tᵦ = zero(FT)
    Sᵦ = ocean_state.S
    q  = zero(FT)

    for _ in 1:liquidus.iterations
        𝒬, Tᵦ, Sᵦ, q = compute_interface_heat_flux(flux_formulation, ocean_state, ice_state,
                                                   linearize(liquidus, Sᵦ, zᵈ), properties, ℰ, u★)
    end

    return 𝒬, Tᵦ, Sᵦ, q
end

ice_shelf_liquidus(interface, model) = ice_shelf_liquidus(interface.liquidus, eltype(model.grid), model.buoyancy)

ice_shelf_liquidus(liquidus, FT, buoyancy) = liquidus
ice_shelf_liquidus(::Nothing, FT, buoyancy) = TEOS10Liquidus(FT)
ice_shelf_liquidus(::Nothing, FT, buoyancy::BuoyancyForce) = ice_shelf_liquidus(nothing, FT, buoyancy.formulation)
ice_shelf_liquidus(::Nothing, FT, buoyancy::SeawaterBuoyancy) =
    equation_of_state_liquidus(FT, buoyancy.equation_of_state, buoyancy.gravitational_acceleration)

equation_of_state_liquidus(FT, equation_of_state, gravitational_acceleration) = TEOS10Liquidus(FT; gravitational_acceleration)
equation_of_state_liquidus(FT, equation_of_state::TEOS10EquationOfState, gravitational_acceleration) =
    TEOS10Liquidus(FT; reference_density = equation_of_state.reference_density, gravitational_acceleration)

Base.summary(::TEOS10Liquidus{FT}) where FT = "TEOS10Liquidus{$FT}"

function Base.show(io::IO, liquidus::TEOS10Liquidus)
    print(io, summary(liquidus), '\n')
    print(io, "├── reference_density: ", liquidus.reference_density, " kg/m³", '\n')
    print(io, "├── gravitational_acceleration: ", liquidus.gravitational_acceleration, " m/s²", '\n')
    print(io, "├── saturation_fraction: ", liquidus.saturation_fraction, '\n')
    print(io, "└── iterations: ", liquidus.iterations)
end
