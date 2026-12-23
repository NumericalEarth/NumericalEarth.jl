using NumericalEarth.EarthSystemModels: sea_ice_concentration

NumericalEarth.Oceans.biogeochemistry_surface_exchanged_tracers(::CarbonAlkalinityNutrients) = (:DIC,)

# Wanninkhof (1992) piston velocity coefficient, converted from cm hr⁻¹ (m s⁻¹)⁻² to s m⁻¹
const exchange_coefficient = 0.337 / 3.6e5

# Schmidt number of CO₂ in seawater as a polynomial in the temperature in ᵒC, evaluated in float type `FT`
# so that Float32 grids do not promote to Float64 inside the kernel
@inline function schmidt_number_dic(Θᶜ, FT)
    Θᶜ = convert(FT, Θᶜ)
    a₀ = convert(FT, 2116.8)
    a₁ = convert(FT, 136.25)
    a₂ = convert(FT, 4.7353)
    a₃ = convert(FT, 9.2307e-2)
    a₄ = convert(FT, 7.555e-4)
    return (a₀ - a₁ * Θᶜ + a₂ * Θᶜ^2 - a₃ * Θᶜ^3 + a₄ * Θᶜ^4) / 660
end

function NumericalEarth.Oceans.update_net_ocean_biogeochemical_fluxes!(coupled_model, biogeochemistry::CarbonAlkalinityNutrients, ocean, grid)
    atmosphere = coupled_model.interfaces.exchanger.atmosphere.state
    ℵˢⁱ = sea_ice_concentration(coupled_model.sea_ice)
    Jᴰᴵᶜ = coupled_model.interfaces.net_fluxes.ocean.DIC

    launch!(architecture(grid), grid, :xy,
            compute_CO₂_flux!,
            Jᴰᴵᶜ,
            grid,
            biogeochemistry,
            ocean.model.tracers.T,
            ℵˢⁱ,
            atmosphere.u,
            atmosphere.v)

    return nothing
end

# Air-sea CO₂ flux with the convention that positive is upward (outgassing) and negative is downward (uptake).
# The oceanic pCO₂ and the solubilities are computed by the carbon system solver in `update_biogeochemical_state!`,
# and the diagnostics are stored in the biogeochemistry's auxiliary fields.
@kernel function compute_CO₂_flux!(Jᴰᴵᶜ, grid, bgc, temperature, ice_concentration, u_wind, v_wind)
    i, j = @index(Global, NTuple)
    k = size(grid, 3)
    inactive = inactive_cell(i, j, k, grid)
    FT = eltype(grid)

    @inbounds begin
        Sc = schmidt_number_dic(temperature[i, j, k], FT)
        U  = sqrt(convert(FT, u_wind[i, j, 1])^2 + convert(FT, v_wind[i, j, 1])^2)
        kʷ = convert(FT, exchange_coefficient) * U^2 / sqrt(Sc)

        # Convert mol kg⁻¹ m s⁻¹ to mol m⁻² s⁻¹ with the reference density
        ℵ  = convert(FT, ice_concentration[i, j, 1])
        J  = - (1 - ℵ) * kʷ * bgc.reference_density *
              (bgc.atmospheric_pCO₂[i, j, 1] * bgc.atmospheric_CO₂_solubility[i, j, k] -
               bgc.ocean_pCO₂[i, j, k]       * bgc.oceanic_CO₂_solubility[i, j, k])

        bgc.schmidt_number_dic[i, j, 1] = ifelse(inactive, zero(grid), Sc)
        bgc.surface_wind_speed[i, j, 1] = ifelse(inactive, zero(grid), U)
        bgc.piston_velocity[i, j, 1]    = ifelse(inactive, zero(grid), kʷ)

        J = ifelse(inactive, zero(grid), J)
        bgc.CO₂_flux[i, j, 1] = J
        Jᴰᴵᶜ[i, j, 1] = J
    end
end
