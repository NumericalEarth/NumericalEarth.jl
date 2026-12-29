# The `EarthSystemModel`

```@meta
DocTestSetup = quote
    using NumericalEarth
    using Oceananigans
end
```

The `EarthSystemModel` is the central abstraction in NumericalEarth. It couples components -- an ocean, sea ice, an
atmosphere, a land, rivers -- into a single object that can be handed to `Simulation` and advanced with `run!`, just like any
Oceananigans model. Each component takes its own time step; between steps, the model computes the fluxes between the
components and gives each component what it receives from the others.

The components are given by their role, `atmosphere`, `land`, `rivers`, `sea_ice` and `ocean`, and the model keeps each as
a top-level entry (`model.ocean`); an absent component is `nothing`. The simplest model is an ocean column alone:

```jldoctest esm
grid = RectilinearGrid(size=10, z=(-100, 0), topology=(Flat, Flat, Bounded))
ocean = ocean_simulation(grid, timestepper = :QuasiAdamsBashforth2)
model = EarthSystemModel(; ocean)

# output
EarthSystemModel{CPU}(time = 0 seconds, iteration = 0)
├── ocean: HydrostaticFreeSurfaceModel{CPU, RectilinearGrid}(time = 0 seconds, iteration = 0)
├── interfaces: (;)
└── exchanger
    ├── regridders
    │   └── ocean: nothing
    ├── values
    │   └── ocean: temperature, conservative_temperature, salinity, x_velocity, y_velocity, sea_surface_height, vertical_diffusivity, reference_density, heat_capacity, latent_heat_of_fusion, temperature_units, frazil_heat, liquidus, area_fraction
    └── boundaries
        └── ocean
            ├── atmosphere_ocean: nothing reaches
            ├── atmosphere_sea_ice: nothing reaches
            ├── sea_ice_ocean: nothing reaches
            ├── atmosphere: nothing reaches
            ├── sea_ice: nothing reaches
            └── rivers: nothing reaches
```

The tree lists what the model holds:

- the components, by role.
- `interfaces`: an interface for each pair of present components that exchange fluxes, with the grid it is computed on,
  its formulation, its partners, the cells where it is active and its state, a field for each output. An ocean alone
  has none.
- `exchanger`: what moves data between grids: for each component, the regridder from the interfaces' grid to its grid
  (`nothing` when its grid is the interfaces' grid), its values on the interfaces' grid, and what it receives, by
  origin: an interface or another component. Nothing reaches an ocean alone.

The ocean does not cool below its freezing point: `ocean_simulation` adds [`Frazil`](@ref) formation by default.

Since `EarthSystemModel` conforms to the Oceananigans `AbstractModel` interface, we can build a `Simulation`, attach
callbacks and output writers, and run it:

```jldoctest esm
using Oceananigans.Units
using Logging

simulation = Simulation(model, Δt=20minutes, stop_time=1hour)
with_logger(NullLogger()) do
    run!(simulation)
end
model

# output
EarthSystemModel{CPU}(time = 1 hour, iteration = 3)
├── ocean: HydrostaticFreeSurfaceModel{CPU, RectilinearGrid}(time = 1 hour, iteration = 3)
├── interfaces: (;)
└── exchanger
    ├── regridders
    │   └── ocean: nothing
    ├── values
    │   └── ocean: temperature, conservative_temperature, salinity, x_velocity, y_velocity, sea_surface_height, vertical_diffusivity, reference_density, heat_capacity, latent_heat_of_fusion, temperature_units, frazil_heat, liquidus, area_fraction
    └── boundaries
        └── ocean
            ├── atmosphere_ocean: nothing reaches
            ├── atmosphere_sea_ice: nothing reaches
            ├── sea_ice_ocean: nothing reaches
            ├── atmosphere: nothing reaches
            ├── sea_ice: nothing reaches
            └── rivers: nothing reaches
```

Three time steps of 20 minutes each, and we've reached 1 hour.

```@docs
EarthSystemModel
```

## Sea ice and an atmosphere

A sea ice simulation, built with [`sea_ice_simulation`](@ref), lies on the ocean. Here a [`PrescribedAtmosphere`](@ref)
sits over both, on the same column:

```jldoctest esm
ocean = ocean_simulation(grid, timestepper = :QuasiAdamsBashforth2)
sea_ice = sea_ice_simulation(grid, ocean)
atmosphere = PrescribedAtmosphere(grid)
model = EarthSystemModel(; atmosphere, sea_ice, ocean)

# output
EarthSystemModel{CPU}(time = 0 seconds, iteration = 0)
├── atmosphere: 1×1×10×1 PrescribedAtmosphere{Float64}
├── sea_ice: SeaIceModel{CPU, RectilinearGrid}(time = 0 seconds, iteration = 0)
├── ocean: HydrostaticFreeSurfaceModel{CPU, RectilinearGrid}(time = 0 seconds, iteration = 0)
├── interfaces
│   ├── atmosphere_ocean
│   │   ├── grid: 1×1×10 RectilinearGrid{Float64, Flat, Flat, Bounded} on CPU with 0×0×3 halo
│   │   ├── formulation: AtmosphereSurfaceFluxes over WaterSurface
│   │   ├── partners: (upper = (:atmosphere,), lower = (:ocean,))
│   │   ├── active_cells: 1
│   │   └── state: sensible_heat, latent_heat, water_vapor, x_wind_stress, y_wind_stress, friction_velocity, temperature_scale, water_vapor_scale, interface_temperature, interface_specific_humidity, upwelling_longwave, absorbed_longwave, transmitted_shortwave, reflected_shortwave
│   ├── atmosphere_sea_ice
│   │   ├── grid: 1×1×10 RectilinearGrid{Float64, Flat, Flat, Bounded} on CPU with 0×0×3 halo
│   │   ├── formulation: AtmosphereSurfaceFluxes over IceSurface
│   │   ├── partners: (upper = (:atmosphere,), lower = (:sea_ice,), base = (:ocean,))
│   │   ├── active_cells: 1
│   │   └── state: sensible_heat, latent_heat, water_vapor, x_wind_stress, y_wind_stress, friction_velocity, temperature_scale, water_vapor_scale, interface_temperature, interface_specific_humidity, upwelling_longwave, absorbed_longwave, transmitted_shortwave, reflected_shortwave
│   └── sea_ice_ocean
│       ├── grid: 1×1×10 RectilinearGrid{Float64, Flat, Flat, Bounded} on CPU with 0×0×3 halo
│       ├── formulation: SeaIceOceanFluxes with ThreeEquationHeatFlux{ClimaSeaIce.SeaIceThermodynamics.ConductiveFlux{Float64, Nothing}}
│       ├── partners: (upper = (:sea_ice,), lower = (:ocean,))
│       ├── active_cells: 1
│       └── state: interface_heat, bottom_heat, freshwater, salt, meltwater_heat, interface_temperature, interface_salinity
└── exchanger
    ├── regridders
    │   ├── atmosphere: nothing
    │   ├── sea_ice: nothing
    │   └── ocean: nothing
    ├── values
    │   ├── atmosphere: temperature, specific_humidity, pressure, x_velocity, y_velocity, surface_layer_height, boundary_layer_height, thermodynamics_parameters, gravitational_acceleration, stefan_boltzmann_constant, temperature_units, downwelling_shortwave, downwelling_longwave
    │   ├── sea_ice: temperature, internal_temperature, salinity, ice_thickness, ice_consolidation_thickness, snow_thickness, internal_heat_flux, liquidus, reference_latent_heat, reference_density, heat_capacity, temperature_units, ice_mass_flux, snow_mass_flux, intercepted_snowfall, x_ice_stress, y_ice_stress, x_ice_stress_coefficient, y_ice_stress_coefficient, ice_momentum_squared, area_fraction
    │   └── ocean: temperature, conservative_temperature, salinity, x_velocity, y_velocity, sea_surface_height, vertical_diffusivity, reference_density, heat_capacity, latent_heat_of_fusion, temperature_units, frazil_heat, liquidus, area_fraction, surface_layer_x_velocity, surface_layer_y_velocity
    └── boundaries
        ├── atmosphere: (;)
        ├── sea_ice
        │   ├── atmosphere_sea_ice: sensible_heat, latent_heat, water_vapor, upwelling_longwave, absorbed_longwave, transmitted_shortwave, interface_temperature, x_wind_stress, y_wind_stress
        │   ├── sea_ice_ocean: bottom_heat
        │   ├── atmosphere: nothing reaches
        │   └── ocean: salinity, surface_layer_x_velocity, surface_layer_y_velocity, sea_surface_height
        └── ocean
            ├── atmosphere_ocean: sensible_heat, latent_heat, upwelling_longwave, absorbed_longwave, transmitted_shortwave, water_vapor, x_wind_stress, y_wind_stress
            ├── atmosphere_sea_ice: water_vapor
            ├── sea_ice_ocean: interface_heat, freshwater, salt, meltwater_heat
            ├── atmosphere: pressure; nothing reaches rainfall, snowfall
            ├── sea_ice: intercepted_snowfall, x_ice_stress, y_ice_stress, x_ice_stress_coefficient, y_ice_stress_coefficient
            └── rivers: nothing reaches
```

An interface exists when both its partners are present:

| Interface            | Upper partner | Lower partner |
|----------------------|---------------|---------------|
| `atmosphere_ocean`   | `atmosphere`  | `ocean`       |
| `atmosphere_sea_ice` | `atmosphere`  | `sea_ice`     |
| `atmosphere_land`    | `atmosphere`  | `land`        |
| `sea_ice_ocean`      | `sea_ice`     | `ocean`       |

The sea ice lies on the ocean, which the `atmosphere_sea_ice` interface names as its `base`. Each interface computes its
fluxes with the default formulation of its partners: similarity-theory `AtmosphereSurfaceFluxes` between the atmosphere
and the ocean or the sea ice, and `SeaIceOceanFluxes` with a three-equation heat flux between the sea ice and the ocean.
The sea ice keeps its surface temperature as its own state: the `atmosphere_sea_ice` interface starts its surface balance
from it, and the ice receives the solved temperature as its top boundary. The prescribed atmosphere receives nothing.

## Customizing the interfaces

The `interfaces` keyword replaces formulations by the interface's name. A formulation replaces the default; a `NamedTuple`
replaces the fields of the default it names, and a field given as a `NamedTuple` replaces only the entries it names:
`(; atmosphere_ocean = (; interface_state = (; specific_humidity)))` keeps the default interface temperature. For
example, constant transfer coefficients between the atmosphere and the ocean, and a smaller heat transfer coefficient
between the sea ice and the ocean:

```jldoctest esm
using NumericalEarth.EarthSystemModels: ThreeEquationHeatFlux

turbulent_fluxes = CoefficientBasedFluxes(transfer_coefficients = (2e-3, 2e-3, 2e-3))
heat_flux = ThreeEquationHeatFlux(sea_ice; heat_transfer_coefficient = 0.0057)
interfaces = (atmosphere_ocean = (; turbulent_fluxes), sea_ice_ocean = (; heat_flux))

model = EarthSystemModel(; atmosphere, sea_ice, ocean, interfaces)
model.interfaces.sea_ice_ocean.formulation.heat_flux

# output
ThreeEquationHeatFlux{ClimaSeaIce.SeaIceThermodynamics.ConductiveFlux{Float64, Nothing}}
├── heat_transfer_coefficient: 0.0057
├── salt_transfer_coefficient: 0.00016285714285714287
└── friction_velocity: 0.002
```

`ThreeEquationHeatFlux(sea_ice; ...)` takes the conduction through the ice from the sea ice simulation.

The fields of `AtmosphereSurfaceFluxes` are `surface`, `turbulent_fluxes`, `interface_state`, `velocity_difference`,
`radiative_properties` and `altitude_correction`; those of `SeaIceOceanFluxes` are `heat_flux`, `drag_reference_depth`
and `meltwater_enthalpy`, the temperature at which the ice's bottom meltwater joins the ocean:
`ZeroHeatContentMeltwater()` (default) or `InterfaceTemperatureMeltwater()`. The turbulent fluxes are `SimilarityTheoryFluxes` or `CoefficientBasedFluxes`. The choices of
stability functions for `SimilarityTheoryFluxes` are:
- `atmosphere_ocean_stability_functions`: based on Edson et al. (2013), the default for ocean surfaces.
- `atmosphere_sea_ice_stability_functions`: tuned for atmosphere--sea ice interactions.
- `nothing`: neutral boundary layer (no stability correction).

The sea ice--ocean heat flux is `ThreeEquationHeatFlux` (default) or `IceBathHeatFlux`. See the
[Interface fluxes](@ref "Turbulent fluxes at component interfaces") page for a full treatment.

## What happens at construction

1. The default stop callbacks of the component simulations (`stop_time_exceeded`, `stop_iteration_exceeded`,
   `wall_time_limit_exceeded`, `nan_checker`) are removed: the simulation of the coupled model decides when to stop.
   The model's clock starts at the time of the component simulations, which must all be at the same time.
2. The interfaces of the present components are found, each with the default formulation of its partners or the one
   given in `interfaces`.
3. Each component presents its values on its own grid. The interfaces' grid is built from the grids of the components
   that receive something or that an interface computes fluxes over: a single grid when their grids have the same
   horizontal cells, their overlay otherwise.
4. Each interface gets a field on its grid for each of its outputs, and each component its boundaries.
5. `update_state!` runs once with `Δt = 0`: the fluxes of the initial state are computed and the components receive
   them.

## How time stepping works

Each call to `time_step!` advances the coupled model by `Δt`:

1. Every component takes its own step of `Δt`.
2. The clock is ticked.
3. `update_state!` couples the components:
   1. `compute_values!`: the values of each component are interpolated to the interfaces' grid;
   2. `update_state!` of each interface: it computes its state, the fluxes among it;
   3. `compute_boundaries!`: the boundaries of each component are computed, and regridded from the interfaces' grid to
      its grid when the two differ;
   4. `apply_boundaries!`: each component applies its boundaries.

Before the first step, `update_state!` runs once with `Δt = 0`, so a state set after construction is coupled too.

## Checkpointing

`EarthSystemModel` supports Oceananigans' checkpointing infrastructure. `prognostic_state` captures the clock, the
state of every component and the state of every interface; `restore_prognostic_state!` restores them and recomputes the
values and the boundaries of the components from the restored interface state. A `Checkpointer` added to the simulation's output
writers saves the model, and `set!(simulation; checkpoint = :latest)` restarts from the last checkpoint.
