using Oceananigans.Grids: Grids, topology
using Oceananigans.Fields: set!
using NumericalEarth: NumericalEarth

const veros_version = "1.6.2"
const veros_requirements_url = "https://raw.githubusercontent.com/team-ocean/veros/v$(veros_version)/requirements.txt"

"""
    install_veros()

Install the Veros ocean model Marine CLI using CondaPkg.
Returns a NamedTuple containing package information if successful.
Also patches Veros's signal handling to work with PythonCall.
"""
function install_veros()
    # Veros' setup.py rewrites every `==` pin in its requirements.txt into a `<=` cap,
    # and pixi treats conda-installed packages as hard pins during the pip solve, so any
    # conda-forge release newer than a veros cap makes the environment unsatisfiable.
    # Mirroring the caps as conda pins keeps the conda solve within what veros accepts.
    requirements = Downloads.download(veros_requirements_url, IOBuffer())
    for line in eachline(seekstart(requirements))
        # skip requirements with environment markers (`pkg==1.0; python_version < ...`)
        pinned_requirement = match(r"^([A-Za-z0-9._-]+)==([^;\s]+)$", strip(line))
        isnothing(pinned_requirement) && continue
        package_name, pinned_version = pinned_requirement.captures
        CondaPkg.add(package_name; version="<=" * pinned_version, channel="conda-forge", resolve=false)
    end

    CondaPkg.add_pip("veros", version="==" * veros_version)
    cli = CondaPkg.which("veros")

    # Patch signal handling as early as possible
    patch_veros_signal_handling()

    @info "... the veros CLI has been installed at $(cli)."
    return cli
end

"""
    patch_veros_signal_handling()

Patch Veros's signal handling to work with PythonCall.
This prevents TypeError when Veros tries to set signal handlers from within Julia/PythonCall context.
The issue is that Veros tries to set signal handlers, but PythonCall's wrapped Python objects aren't recognized
as valid callable handlers by Python's signal.signal() function. We work around this by monkey-patching
signal.signal() to accept any handler and convert invalid ones to SIG_DFL.
"""
function patch_veros_signal_handling()
    pyexec("""
    import signal

    # Monkey-patch signal.signal() to handle invalid handlers gracefully
    # This is needed because PythonCall-wrapped objects aren't recognized
    # as valid callable handlers by Python's signal.signal()
    if not hasattr(signal, '_NumericalEarth_patched'):
        _original_signal = signal.signal

        def _patched_signal(signum, handler):
            # Check if handler is valid according to Python's rules
            if handler in (signal.SIG_IGN, signal.SIG_DFL):
                # Standard handlers are always valid
                return _original_signal(signum, handler)
            elif callable(handler):
                # Try to use the original handler if it's callable
                try:
                    return _original_signal(signum, handler)
                except TypeError:
                    # If Python rejects it (e.g., PythonCall wrapper), use SIG_DFL
                    return _original_signal(signum, signal.SIG_DFL)
            else:
                # Invalid handler type - use SIG_DFL instead
                return _original_signal(signum, signal.SIG_DFL)

        signal.signal = _patched_signal
        signal._NumericalEarth_patched = True

    # Also patch Veros's signal wrapper to skip signal handling entirely
    try:
        import veros.signals
        # Only patch if not already patched
        if not hasattr(veros.signals, '_NumericalEarth_patched'):
            def _patched_dnd_wrapper():
                # Skip signal handling entirely when running from PythonCall
                # The signal handlers aren't needed when Veros is embedded in Julia
                pass

            veros.signals.dnd_wrapper = _patched_dnd_wrapper
            veros.signals._NumericalEarth_patched = True
    except (ImportError, AttributeError):
        # If veros.signals doesn't exist or can't be patched, that's okay
        # This might happen if Veros version doesn't have signal handling
        pass
    """, Main)
end

struct VerosOceanSimulation{S, C, G, F, A, J, Z}
    setup         :: S
    coupling      :: C   # the Python routines that couple Veros: its forcing, and its warming to the freezing point
    grid          :: G   # the surface grid, its land immersed
    surface       :: F   # the top level of Veros' u, v, temperature and salinity on `grid`
    area_fraction :: A   # Veros' wet cells at the surface
    fluxes        :: J   # the net surface fluxes of u, v, temperature and salinity Veros receives
    frazil        :: Z
end

# Veros' forcing is the coupler's: the routine replacing a setup's `set_forcing` keeps the surface fluxes the coupler
# writes and derives from its stress the surface forcing of Veros' TKE, with the formula of Veros' global setups.
const veros_coupling_routines = """
from veros import veros_routine, veros_kernel
from veros.core.operators import numpy as npx, update, at
from veros.core.thermodynamics import calc_eq_of_state

@veros_routine
def set_forcing(state):
    vs = state.variables
    settings = state.settings
    if settings.enable_tke:
        vs.forc_tke_surface = update(
            vs.forc_tke_surface,
            at[1:-1, 1:-1],
            npx.sqrt(
                (0.5 * (vs.surface_taux[1:-1, 1:-1] + vs.surface_taux[:-2, 1:-1]) / settings.rho_0) ** 2
                + (0.5 * (vs.surface_tauy[1:-1, 1:-1] + vs.surface_tauy[1:-1, :-2]) / settings.rho_0) ** 2
            ) ** 1.5,
        )

@veros_routine
def clear_temperature_sources(state):
    vs = state.variables
    vs.temp_source = update(vs.temp_source, at[...], 0.0)

@veros_routine
def set_surface_variable(state, name, value):
    vs = state.variables
    setattr(vs, name, npx.array(value, dtype=getattr(vs, name).dtype))

@veros_kernel
def frazil(state, freshwater_melting_temperature, salinity_slope, depth_slope, heat_factor):
    vs = state.variables
    temperature = vs.temp[..., vs.tau]
    melting_temperature = (freshwater_melting_temperature - salinity_slope * vs.salt[..., vs.tau]
                           + depth_slope * vs.zt[npx.newaxis, npx.newaxis, :])
    deficit = npx.maximum(0, melting_temperature - temperature) * vs.maskT
    heat = heat_factor * npx.sum(deficit * vs.dzt[npx.newaxis, npx.newaxis, :], axis=2)
    temp = update(vs.temp, at[..., vs.tau], npx.where(deficit > 0, melting_temperature, temperature))
    return temp, heat

@veros_routine
def warm_to_freezing(state, temperature):
    vs = state.variables
    vs.temp = temperature
    vs.update(calc_eq_of_state(state, vs.tau))

def top_level(array, tau=None):
    return array[:, :, -1] if tau is None else array[:, :, -1, tau]
"""

# The routines live in a Python module of their own: Veros names a routine after its module.
function veros_coupling_module()
    sys = pyimport("sys")
    pyin("numericalearth_veros_coupling", sys.modules) && return sys.modules["numericalearth_veros_coupling"]
    coupling = pyimport("types").ModuleType("numericalearth_veros_coupling")
    sys.modules["numericalearth_veros_coupling"] = coupling
    pybuiltins.exec(veros_coupling_routines, coupling.__dict__)
    return coupling
end

"""
$(SIGNATURES)

Return the Veros `setup` (set up) as the ocean of an Earth system model, its surface on `architecture`: its forcing
becomes the coupler's surface fluxes (the shortwave entering with the surface heat flux, Veros' penetrating
`temp_source` zero), and `frazil` warms it back to its freezing point after each step (`nothing` for none). Veros'
`temp` must be conservative temperature, its TEOS-10 equation of state (`eq_of_state_type = 5`). Veros runs on its own
backend and device (`VEROS_BACKEND`, `VEROS_DEVICE`), NumPy on the CPU or JAX on a GPU.
"""
function VerosOceanSimulation(setup::Py; architecture = CPU(), frazil = Frazil(Oceananigans.defaults.FloatType))
    settings = setup.state.settings
    pyconvert(Int, settings.eq_of_state_type) == 5 ||
        throw(ArgumentError("a coupled Veros needs the TEOS-10 equation of state, eq_of_state_type = 5"))

    coupling = veros_coupling_module()
    setup.set_forcing = coupling.set_forcing
    pyconvert(Bool, settings.enable_tempsalt_sources) && coupling.clear_temperature_sources(setup.state)

    grid = surface_grid(architecture, setup)

    surface = (u = Field{Face, Center, Nothing}(grid),
               v = Field{Center, Face, Nothing}(grid),
               T = Field{Center, Center, Nothing}(grid),
               S = Field{Center, Center, Nothing}(grid))

    fluxes  = (u             = Field{Face, Center, Nothing}(grid),
               v             = Field{Center, Face, Nothing}(grid),
               u_coefficient = Field{Face, Center, Nothing}(grid),
               v_coefficient = Field{Center, Face, Nothing}(grid),
               T             = Field{Center, Center, Nothing}(grid),
               S             = Field{Center, Center, Nothing}(grid),
               η             = Field{Center, Center, Nothing}(grid))

    area_fraction = Field{Center, Center, Nothing}(grid)
    set!(area_fraction, coupling.top_level(setup.state.variables.maskT))

    frazil = isnothing(frazil) ? nothing : Frazil(frazil.liquidus, Field{Center, Center, Nothing}(grid))

    ocean = VerosOceanSimulation(setup, coupling, grid, surface, area_fraction, fluxes, frazil)
    update_state!(ocean)
    return ocean
end

Oceananigans.initialize!(::VerosOceanSimulation) = nothing

# Veros' top level at its current time level, taken on Veros' device
function Oceananigans.TimeSteppers.update_state!(ocean::VerosOceanSimulation)
    variables = ocean.setup.state.variables
    top_level = ocean.coupling.top_level
    set!(ocean.surface.u, top_level(variables.u,    variables.tau))
    set!(ocean.surface.v, top_level(variables.v,    variables.tau))
    set!(ocean.surface.T, top_level(variables.temp, variables.tau))
    set!(ocean.surface.S, top_level(variables.salt, variables.tau))
    return nothing
end

function Oceananigans.TimeSteppers.time_step!(ocean::VerosOceanSimulation, Δt)
    settings = ocean.setup.state.settings
    if pyconvert(Float64, settings.dt_tracer) != Δt || pyconvert(Float64, settings.dt_mom) != Δt
        set!(ocean, "dt_tracer", Δt; path=:settings)
        set!(ocean, "dt_mom",    Δt; path=:settings)
    end

    ocean.setup.step(ocean.setup.state)
    warm_to_freezing!(ocean.frazil, ocean, Δt)
    update_state!(ocean)
    return nothing
end

warm_to_freezing!(::Nothing, ocean, Δt) = nothing

# The ocean below its freezing point warms back to it after the step, and the heat it draws, `𝒬ᶠʳᶻ ≤ 0`, goes to the
# sea ice, as the `Frazil` of an Oceananigans ocean. Veros computes both on its own device.
function warm_to_freezing!(frazil::Frazil{<:LinearLiquidus}, ocean, Δt)
    liquidus = frazil.liquidus
    state    = ocean.setup.state
    ρᵒᶜ = NumericalEarth.Oceans.reference_density(ocean)
    cᵒᶜ = NumericalEarth.Oceans.heat_capacity(ocean)

    temperature, 𝒬ᶠʳᶻ = ocean.coupling.frazil(state, liquidus.freshwater_melting_temperature, liquidus.salinity_slope,
                                               liquidus.depth_slope, - ρᵒᶜ * cᵒᶜ / Δt)
    ocean.coupling.warm_to_freezing(state, temperature)
    set!(frazil.heat, host_array(𝒬ᶠʳᶻ)[3:end-2, 3:end-2])
    return nothing
end

NumericalEarth.Oceans.frazil(ocean::VerosOceanSimulation) = ocean.frazil

NumericalEarth.Oceans.reference_density(ocean::VerosOceanSimulation) = pyconvert(eltype(ocean.grid), ocean.setup.state.settings.rho_0)
NumericalEarth.Oceans.heat_capacity(ocean::VerosOceanSimulation)     = convert(eltype(ocean.grid), 3995)

function remove_outputs(setup::Symbol)
    rm("$(setup).averages.nc", force=true)
    rm("$(setup).energy.nc", force=true)
    rm("$(setup).overturning.nc", force=true)
    rm("$(setup).snapshot.nc", force=true)
    return nothing
end

# Veros' arrays carry 2 halos in x and y. Our tracer cell `i` is Veros' Julia index `i + 2`; Veros' `u[i]` is the east
# face of its cell `i`, so our west face `i` is Veros' `i + 1`, and our south face `j` of `v` is Veros' `j + 1`.
const CCField2D = Field{<:Center, <:Center, <:Nothing}
const FCField2D = Field{<:Face,   <:Center, <:Nothing}
const CFField2D = Field{<:Center, <:Face,   <:Nothing}

# A Veros array on the host: a view of NumPy's, a copy of JAX's
host_array(pyarray) = PyArray(pyimport("numpy").asarray(pyarray))

function Oceananigans.Fields.set!(field::CCField2D, pyarray::Py)
    array = host_array(pyarray)
    Nx, Ny = size(array)
    set!(field, array[3:Nx-2, 3:Ny-2])
    return field
end

function Oceananigans.Fields.set!(field::FCField2D, pyarray::Py)
    array = host_array(pyarray)
    Nx, Ny = size(array)
    i_indices = topology(field.grid, 1) == Periodic ? UnitRange(2, Nx-3) : UnitRange(2, Nx-2)
    set!(field, array[i_indices, 3:Ny-2])
    return field
end

function Oceananigans.Fields.set!(field::CFField2D, pyarray::Py)
    array = host_array(pyarray)
    Nx, Ny = size(array)
    set!(field, array[3:Nx-2, 2:Ny-2])
    return field
end

"""
$(SIGNATURES)

The top level of `field` as a Veros surface array, `(nx + 4, ny + 4)`: Veros' Julia index `m` holds our cell `m - 2`, or
our face `m - 1` where `field` is on faces. Veros' halos take ours in a periodic direction and are zero otherwise.
"""
function veros_surface_array(field)
    grid   = field.grid
    Nx, Ny = size(grid, 1), size(grid, 2)
    ℓx, ℓy = location(field)
    fill_halo_regions!(field)

    i = (1:Nx+4) .- (ℓx == Face ? 1 : 2)
    j = (1:Ny+4) .- (ℓy == Face ? 1 : 2)
    inside_x = topology(grid, 1) == Periodic ? trues(Nx + 4) : 1 .≤ i .≤ Nx + (ℓx == Face)
    inside_y = 1 .≤ j .≤ Ny + (ℓy == Face)

    Hx, Hy = halo_size(grid)[1:2]
    values = Array(parent(field))[i .+ Hx, j .+ Hy, 1]
    return values .* inside_x .* inside_y'
end

"""
    VerosOceanSimulation(setup, setup_name::Symbol)

Creates and initializes a preconfigured Veros ocean simulation using the
specified setup module and setup name.

Arguments
==========
- `setup::AbstractString`: The name of the Veros setup module to import (e.g., `"global_4deg"`).
- `setup_name::Symbol`: The name of the setup class or function within the module to instantiate (e.g., `:GlobalFourDegreeSetup`).
"""
function VerosOceanSimulation(setup::String, setup_name::Symbol; kw...)
    # Patch signal handling BEFORE importing any Veros modules
    # Veros may set up signal handlers during module import
    patch_veros_signal_handling()

    setups = pyimport("veros.setups." * setup)
    ocean  = @eval $setups.$setup_name()

    # Patch again before setup() in case Veros imports more modules
    patch_veros_signal_handling()

    # Remove any existing output files to avoid "file exists" errors from Veros diagnostics
    remove_outputs(Symbol(setup))

    # instantiate the setup
    ocean.setup()

    return VerosOceanSimulation(ocean; kw...)
end

# We assume that if we pass a python object, this is a veros simulation
function NumericalEarth.Oceans.ocean_simulation(ocean::Py)
    # Patch Veros's signal handling before initializing
    patch_veros_signal_handling()

    # instantiate the setup
    ocean.setup()

    return VerosOceanSimulation(ocean)
end

Grids.grid(ocean::VerosOceanSimulation) = ocean.grid

"""
$(SIGNATURES)

The surface grid of the Veros `setup` on `architecture`: its latitude–longitude cells, periodic in longitude when Veros
is cyclic, one meter deep, with Veros' land immersed. Its halos are ours; Veros' own are 2.
"""
function surface_grid(architecture, setup)
    variables = setup.state.variables

    xf = Array(host_array(variables.xu))[2:end-2]
    yf = Array(host_array(variables.yu))[2:end-2]
    xc = Array(host_array(variables.xt))[3:end-2]
    yc = Array(host_array(variables.yt))[3:end-2]

    xf[1] = 2xc[1] - xf[2]
    yf[1] = 2yc[1] - yf[2]

    TX = pyconvert(Bool, setup.state.settings.enable_cyclic_x) ? Periodic : Bounded

    grid = LatitudeLongitudeGrid(architecture; size = (length(xc), length(yc), 1), longitude = xf, latitude = yf, z = (-1, 0),
                                 topology = (TX, Bounded, Bounded), halo = (4, 4, 1))

    maskT = host_array(variables.maskT)
    wet   = maskT[3:end-2, 3:end-2, end] .> 0
    return ImmersedBoundaryGrid(grid, GridFittedBottom(-1.0 .* wet))
end

"""
$(SIGNATURES)

Set the `v` variable in the `ocean` model to the value of `x`.
the path corresponds to the path inside the class where to locate the
variable `v` to set. It can be either `:variables` or `:settings`.
"""
function Oceananigans.Fields.set!(ocean::VerosOceanSimulation, v, x; path = :variables)
    setup = ocean.setup
    if path == :variables
        pyexec("""
        with setup.state.variables.unlock():
            setup.state.variables.__setattr__(y, t)
        """, Main, (y=v, t=x, setup=setup))
    elseif path == :settings
        pyexec("""
        with setup.state.settings.unlock():
            setup.state.settings.__setattr__(y, t)
        """, Main, (y=v, t=x, setup=setup))
    else
        error("path must be either :variable or :settings.")
    end
end

function Oceananigans.Simulations.reset_clock!(ocean::VerosOceanSimulation)
    set!(ocean, "time", 0)
    set!(ocean, "itt",  Int32(0))
    return ocean
end
