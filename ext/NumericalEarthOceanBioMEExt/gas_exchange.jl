using Oceananigans.Biogeochemistry: required_biogeochemical_tracers

using OceanBioME: CarbonDioxideGasExchangeBoundaryCondition, OxygenGasExchangeBoundaryCondition, DiscreteBiogeochemistry
using OceanBioME.Models.CarbonChemistryModel: CarbonChemistry, FF
using OceanBioME.Models.GasExchangeModel: GarciaGordonOxygenSaturation, CarbonDioxideAirConcentration,
                                          MolPerKgPerAtmToMMolPerCubicMPerMicroAtm, ATM

using NumericalEarth.EarthSystemModels.InterfaceComputations: biogeochemical_interface
using NumericalEarth.Oceans: biogeochemistry_surface_exchanged_tracers

NumericalEarth.Oceans.biogeochemistry_surface_exchanged_tracers(::Oxygen) = (:O₂, )
NumericalEarth.Oceans.biogeochemistry_surface_exchanged_tracers(::AbstractInorganicCarbon{1}) = (:DIC, )
NumericalEarth.Oceans.biogeochemistry_surface_exchanged_tracers(::AbstractInorganicCarbon{N}) where N = carbon_replicate_names(Val(N))
NumericalEarth.Oceans.biogeochemistry_surface_exchanged_tracers(biogeochemistry::DiscreteBiogeochemistry{<:NutrientsPlanktonDetritus}) =
    (biogeochemistry_surface_exchanged_tracers(biogeochemistry.underlying_biogeochemistry.nutrients)...,
     biogeochemistry_surface_exchanged_tracers(biogeochemistry.underlying_biogeochemistry.plankton)...,
     biogeochemistry_surface_exchanged_tracers(biogeochemistry.underlying_biogeochemistry.detritus)...,
     biogeochemistry_surface_exchanged_tracers(biogeochemistry.underlying_biogeochemistry.oxygen)...,
     biogeochemistry_surface_exchanged_tracers(biogeochemistry.underlying_biogeochemistry.inorganic_carbon)...)

@inline carbon_replicate_names(::Val{N}) where N = ntuple(n -> Symbol(:DIC, n), Val(N))

function NumericalEarth.EarthSystemModels.InterfaceComputations.biogeochemical_interface(exchanger, ocean, biogeochemistry::DiscreteBiogeochemistry{<:NutrientsPlanktonDetritus}; kwargs...)
    gas_exchange_state = (wind_speed = Field(sqrt(exchanger.atmosphere.state.u^2 + exchanger.atmosphere.state.v^2)),
                          atmospheric_pressure = Field(exchanger.atmosphere.state.p / ATM))

    return merge(
        (; gas_exchange_state),
        biogeochemical_interface(exchanger, ocean, biogeochemistry.underlying_biogeochemistry.nutrients; kwargs...),
        biogeochemical_interface(exchanger, ocean, biogeochemistry.underlying_biogeochemistry.plankton; kwargs...),
        biogeochemical_interface(exchanger, ocean, biogeochemistry.underlying_biogeochemistry.detritus; kwargs...),
        biogeochemical_interface(exchanger, ocean, biogeochemistry.underlying_biogeochemistry.oxygen; gas_exchange_state, kwargs...),
        biogeochemical_interface(exchanger, ocean, biogeochemistry.underlying_biogeochemistry.inorganic_carbon; gas_exchange_state, kwargs...)
    )
end

NumericalEarth.EarthSystemModels.InterfaceComputations.biogeochemical_interface(exchanger, ocean, ::Oxygen; gas_exchange_state, kwargs...) =
    (; O₂ = OxygenGasExchangeBoundaryCondition(;
                wind_speed = gas_exchange_state.wind_speed,
                air_concentration = GarciaGordonOxygenSaturation(; atmospheric_pressure = gas_exchange_state.atmospheric_pressure),
                kwargs...).condition.func)

NumericalEarth.EarthSystemModels.InterfaceComputations.biogeochemical_interface(exchanger, ocean, ::AbstractInorganicCarbon{1}; kwargs...) =
    (; DIC = carbon_dioxide_exchange(exchanger, :DIC, :Alk; kwargs...))

function NumericalEarth.EarthSystemModels.InterfaceComputations.biogeochemical_interface(exchanger, ocean, ::AbstractInorganicCarbon{N}; kwargs...) where N
    names = carbon_replicate_names(Val(N))
    exchanges = ntuple(n -> carbon_dioxide_exchange(exchanger, Symbol(:DIC, n), Symbol(:Alk, n); kwargs...), Val(N))
    return NamedTuple{names}(exchanges)
end

# same solubility as the boundary condition's default, so the air and water sides share a density
function carbon_dioxide_exchange(exchanger, DIC, Alk; gas_exchange_state, carbon_chemistry = CarbonChemistry(), kwargs...)
    air_concentration = CarbonDioxideAirConcentration(; mole_fraction = exchanger.atmosphere.state.pCO₂,
                                                        atmospheric_pressure = gas_exchange_state.atmospheric_pressure,
                                                        solubility = MolPerKgPerAtmToMMolPerCubicMPerMicroAtm(FF{Float64}(),
                                                                                                              carbon_chemistry.density_function))

    return CarbonDioxideGasExchangeBoundaryCondition(;
        wind_speed = gas_exchange_state.wind_speed,
        air_concentration,
        carbon_chemistry,
        DIC, Alk,
        kwargs...
    ).condition.func
end

#####
##### Applying it
#####

function NumericalEarth.Oceans.update_net_ocean_biogeochemical_fluxes!(coupled_model, biogeochemistry::DiscreteBiogeochemistry{<:NutrientsPlanktonDetritus}, ocean, grid)
    properties = coupled_model.interfaces.properties

    compute!(properties.gas_exchange_state.wind_speed)
    compute!(properties.gas_exchange_state.atmospheric_pressure)

    exchangers = gas_transfer_parametrisations(biogeochemistry, properties)

    ℵˢⁱ = coupled_model.sea_ice.model.ice_concentration

    required_ocean_tracers = (:T, :S,
                              if_phosphate_available(ocean.model.tracers)...,
                              if_silicon_available(ocean.model.tracers)...,
                              required_biogeochemical_tracers(biogeochemistry.underlying_biogeochemistry.oxygen)...,
                              required_biogeochemical_tracers(biogeochemistry.underlying_biogeochemistry.inorganic_carbon)...)

    ocean_tracers = ocean.model.tracers[required_ocean_tracers]

    fluxes = tracer_fluxes(biogeochemistry, coupled_model.interfaces.net_fluxes.ocean)

    map(fluxes, exchangers) do flux, exchanger
        launch!(architecture(grid), grid, :xy,
                compute_gas_exchange!,
                flux, grid, ocean.model.clock, ℵˢⁱ, ocean_tracers, exchanger)
    end

    return nothing
end

@inline gas_transfer_parametrisations(biogeochemistry, properties) = NamedTuple()
@inline gas_transfer_parametrisations(::AbstractInorganicCarbon{1}, properties) = (; DIC = properties.DIC)
@inline gas_transfer_parametrisations(::AbstractInorganicCarbon{N}, properties) where N = properties[carbon_replicate_names(Val(N))]
@inline gas_transfer_parametrisations(::Oxygen, properties) = (; O₂ = properties.O₂)
@inline gas_transfer_parametrisations(biogeochemistry::DiscreteBiogeochemistry{<:NutrientsPlanktonDetritus}, properties) =
    merge(gas_transfer_parametrisations(biogeochemistry.underlying_biogeochemistry.oxygen, properties),
          gas_transfer_parametrisations(biogeochemistry.underlying_biogeochemistry.inorganic_carbon, properties))

@inline tracer_fluxes(biogeochemistry, flux) = NamedTuple()
@inline tracer_fluxes(::AbstractInorganicCarbon{1}, flux) = (; DIC = flux.DIC)
@inline tracer_fluxes(::AbstractInorganicCarbon{N}, flux) where N = flux[carbon_replicate_names(Val(N))]
@inline tracer_fluxes(::Oxygen, flux) = (; O₂ = flux.O₂)
@inline tracer_fluxes(biogeochemistry::DiscreteBiogeochemistry{<:NutrientsPlanktonDetritus}, flux) =
    merge(tracer_fluxes(biogeochemistry.underlying_biogeochemistry.oxygen, flux),
          tracer_fluxes(biogeochemistry.underlying_biogeochemistry.inorganic_carbon, flux))

@inline if_phosphate_available(::NamedTuple{N}) where N = :PO₄ in N ? (:PO₄, ) : tuple()
@inline if_silicon_available(::NamedTuple{N}) where N = :Si in N ? (:Si, ) : tuple()

@kernel function compute_gas_exchange!(flux, grid, clock, ice_concentration, ocean_tracers, exchanger)
    i, j = @index(Global, NTuple)

    @inbounds flux[i, j, 1] = exchanger(i, j, grid, clock, ocean_tracers) * (1 - ice_concentration[i, j, 1])
end
