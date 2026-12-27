include("runtests_setup.jl")

using CUDA: @allowscalar
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Diagnostics: NaNChecker, nan_detected
using Oceananigans.Grids: MutableVerticalDiscretization, CenterFolded, FaceFolded
using Oceananigans.Operators: volume
using Oceananigans.Units
using NumericalEarth.Oceans: get_radiative_forcing
using NumericalEarth.EarthSystemModels: ThreeEquationHeatFlux, MomentumBasedFrictionVelocity

# Heat and freshwater have different noise floors, so they get separate tolerances.
function test_tracer_budget(coupled_model, Sᵒᶜ, Δt, nsteps; heat_rtol, freshwater_rtol)
    ocean = coupled_model.ocean
    grid  = ocean.model.grid

    ocean_properties = coupled_model.interfaces.ocean_properties
    ρᵒᶜ = ocean_properties.reference_density
    cᵒᶜ = ocean_properties.heat_capacity

    T = ocean.model.tracers.T
    S = ocean.model.tracers.S

    # The surface tracer fluxes are discrete boundary conditions (the virtual salt flux and heat
    # exchange are evaluated live), so the applied fluxes are read from the assembled net-flux
    # fields rather than integrated from the boundary condition.
    Jᵀ  = coupled_model.interfaces.net_fluxes.ocean.T   # surface heat flux (turbulent + radiative)
    Jʷ  = coupled_model.interfaces.net_fluxes.ocean.η   # freshwater volume flux
    Jᴴ = coupled_model.interfaces.net_fluxes.ocean.freshwater_heat_content # Σᵢ Tᵢ Jʷᵢ (rain − evap at SST)
    heat_rate     = Integral(ρᵒᶜ * cᵒᶜ * Jᵀ,  dims=(1, 2))
    enthalpy_rate = Integral(ρᵒᶜ * cᵒᶜ * Jᴴ, dims=(1, 2))
    volume_rate   = Integral(Jʷ, dims=(1, 2))

    penetrating_radiation = get_radiative_forcing(ocean)
    radiative_rate = if isnothing(penetrating_radiation)
        nothing
    else
        radiative_forcing = KernelFunctionOperation{Center, Center, Center}(penetrating_radiation, grid,
                                                                            ocean.model.clock,
                                                                            Oceananigans.fields(ocean.model))
        Integral(ρᵒᶜ * cᵒᶜ * radiative_forcing, dims=(1, 2, 3))
    end

    cell_volume = KernelFunctionOperation{Center, Center, Center}(volume, grid, Center(), Center(), Center())

    VT⁻ = CenterField(grid); ΔVT = Field(T * volume  - VT⁻)
    VV⁻ = CenterField(grid); ΔVV = Field(cell_volume - VV⁻)
    VS⁻ = CenterField(grid); ΔVS = Field(S * volume  - VS⁻)

    set!(VS⁻, S * volume)
    ∫S⁻ = sum(VS⁻)

    sea_ice = coupled_model.sea_ice
    sea_ice_fields = isnothing(sea_ice) ? NamedTuple() : Oceananigans.prognostic_fields(sea_ice.model)
    nan_checker = NaNChecker(fields = merge(Oceananigans.prognostic_fields(ocean.model), sea_ice_fields))

    for _ = 1:nsteps
        set!(VT⁻, T * volume)
        set!(VV⁻, cell_volume)

        previous_heat_flux      = @allowscalar first(Field(heat_rate))
        previous_enthalpy       = @allowscalar first(Field(enthalpy_rate))
        previous_volume_flux    = @allowscalar first(Field(volume_rate))
        previous_radiative_rate = isnothing(radiative_rate) ? zero(previous_heat_flux) : @allowscalar first(Field(radiative_rate))

        time_step!(coupled_model, Δt)
        last_Δt = ocean.model.clock.last_Δt

        nan_checker(ocean)
        @test !nan_detected(nan_checker)

        compute!(ΔVT)
        compute!(ΔVV)

        # Heat content changes by the surface heat flux plus the enthalpy carried by the freshwater
        # (rain − evaporation at SST). The live Tᴺ Jʷ exchange cancels the z-star ambient carry, so
        # the freshwater's own enthalpy Σᵢ Tᵢ Jʷᵢ is what remains.
        heat_content_tendency = ρᵒᶜ * cᵒᶜ * sum(ΔVT)
        expected_heat_content_tendency = (previous_radiative_rate - previous_heat_flux + previous_enthalpy) * last_Δt
        @test isapprox(heat_content_tendency, expected_heat_content_tendency; rtol=heat_rtol)

        # Volume grows by exactly the surface-integrated freshwater volume flux.
        volume_tendency = sum(ΔVV)
        expected_volume_tendency = previous_volume_flux * last_Δt
        @test isapprox(volume_tendency, expected_volume_tendency; rtol=freshwater_rtol)
    end

    # Freshwater carries no salt, so the total salt content is conserved over the run.
    compute!(ΔVS)
    @test abs(sum(ΔVS)) / ∫S⁻ < freshwater_rtol

    return nothing
end

@testset "Tracer budget closure under surface fluxes" begin
    for arch in test_architectures
        for z in (MutableVerticalDiscretization((-100, 0)), ) # TODO: Add a static grid
            for fold_topology in (FaceFolded, CenterFolded)

            @info ".. on $(typeof(arch)) with $(typeof(z)) and $fold_topology topology"
            underlying_grid = TripolarGrid(arch;
                                           size = (20, 20, 20),
                                           z,
                                           halo = (7, 7, 5),
                                           fold_topology)

            bottom_height = synthetic_bottom_height(underlying_grid;
                                                    minimum_depth=15,
                                                    interpolation_passes=1,
                                                    major_basins=1)

            grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom_height); active_cells_map = true)

            time_indices_in_memory = 4
            radiation  = synthetic_prescribed_radiation(arch; time_indices_in_memory)
            atmosphere = synthetic_prescribed_atmosphere(arch; time_indices_in_memory)

            # An idealized, stably stratified initial state
            Tᵢ(λ, φ, z) = 2 + 26 * cosd(φ)^2 * exp(z / 30)
            Sᵢ(λ, φ, z) = 35 - 1//2 * exp(z / 30)

            # Sea ice is largest at the poles and tapers to zero over 20° of latitude.
            polar_ice_fraction(φ) = clamp((abs(φ) - 70) / 20, 0, 1)
            hᵢ(λ, φ) = 2 * polar_ice_fraction(φ)
            ℵᵢ(λ, φ) = polar_ice_fraction(φ)

            Δt = 605seconds
            Sᵒᶜ = 35 # reference salinity [psu]
            free_surface = SplitExplicitFreeSurface(substeps=5)

            if fold_topology === FaceFolded # the partial budgets only, the full one runs on both
                # Without shortwave penetration
                @testset "Surface-only fluxes" begin
                    ocean = ocean_simulation(deepcopy(grid); free_surface, radiative_forcing=nothing)
                    set!(ocean.model, T=Tᵢ, S=Sᵢ)
                    coupled_model = OceanSeaIceModel(ocean, nothing; atmosphere, radiation)
                    test_tracer_budget(coupled_model, Sᵒᶜ, Δt, 4; heat_rtol=1e-11, freshwater_rtol=√eps(eltype(grid)))
                end

                # With penetrative shortwave radiation
                @testset "Surface fluxes + Penetrating shortwave radiation" begin
                    ocean = ocean_simulation(deepcopy(grid); free_surface)
                    set!(ocean.model, T=Tᵢ, S=Sᵢ)
                    coupled_model = OceanSeaIceModel(ocean, nothing; atmosphere, radiation)
                    test_tracer_budget(coupled_model, Sᵒᶜ, Δt, 4; heat_rtol=1e-11, freshwater_rtol=√eps(eltype(grid)))
                end
            end

            @testset "Surface fluxes + penetrating shortwave radiation + Sea ice" begin
                @info "    .. Surface fluxes + penetrating shortwave radiation + Sea ice"
                new_grid = deepcopy(grid) # because the grid is mutable
                ocean = ocean_simulation(new_grid; free_surface)
                sea_ice = sea_ice_simulation(new_grid, ocean; dynamics=nothing)
                set!(ocean.model, T=Tᵢ, S=Sᵢ)
                set!(sea_ice.model, h=hᵢ, ℵ=ℵᵢ)
                # Keep the previous constant u★ = 0.002 m/s (without dynamics u★ is the floor)
                friction_velocity = MomentumBasedFrictionVelocity(minimum_friction_velocity = 0.002)
                sea_ice_ocean_heat_flux = ThreeEquationHeatFlux(sea_ice; friction_velocity)
                coupled_model = OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation, sea_ice_ocean_heat_flux)
                tolerance = 2√eps(eltype(new_grid))
                test_tracer_budget(coupled_model, Sᵒᶜ, Δt, 4;
                                   heat_rtol=tolerance,
                                   freshwater_rtol=tolerance)
            end
        end
        end
    end
end
