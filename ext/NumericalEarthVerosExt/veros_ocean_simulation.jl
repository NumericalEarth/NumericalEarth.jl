using Oceananigans.Grids: Grids, topology
using Oceananigans.Fields: set!
using NumericalEarth: NumericalEarth
using NumericalEarth.EarthSystemModels: EarthSystemModel, ocean_salinity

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

struct VerosOceanSimulation{S, G, F, J}
    setup   :: S
    grid    :: G # the surface grid
    surface :: F # the top level of Veros' u, v, temperature and salinity on `grid`
    fluxes  :: J # the net surface fluxes assembled for Veros
end

function VerosOceanSimulation(setup::Py)
    grid = surface_grid(setup)

    surface = (u = Field{Face,   Center, Nothing}(grid),
               v = Field{Center, Face,   Nothing}(grid),
               T = Field{Center, Center, Nothing}(grid),
               S = Field{Center, Center, Nothing}(grid))

    fluxes = (u = Field{Face,   Center, Nothing}(grid),
              v = Field{Center, Face,   Nothing}(grid),
              T = Field{Center, Center, Nothing}(grid),
              S = Field{Center, Center, Nothing}(grid),
              η = Field{Center, Center, Nothing}(grid),
              freshwater_heat_content = Field{Center, Center, Nothing}(grid),
              u_coefficient = nothing,
              v_coefficient = nothing)

    ocean = VerosOceanSimulation(setup, grid, surface, fluxes)
    update_state!(ocean)
    return ocean
end

Oceananigans.initialize!(::VerosOceanSimulation{Py}) = nothing
Oceananigans.Diagnostics.default_nan_checker(model::EarthSystemModel{<:Any, <:Any, <:VerosOceanSimulation}) = nothing

function Oceananigans.TimeSteppers.time_step!(ocean::VerosOceanSimulation, Δt)
    # Align the timesteps
    set!(ocean, "dt_tracer", Δt; path=:settings)
    set!(ocean, "dt_mom",    Δt; path=:settings)

    # Time-step
    ocean.setup.step(ocean.setup.state)
    update_state!(ocean)
end

function Oceananigans.TimeSteppers.update_state!(ocean::VerosOceanSimulation)
    variables = ocean.setup.state.variables
    set!(ocean.surface.u, variables.u)
    set!(ocean.surface.v, variables.v)
    set!(ocean.surface.T, variables.temp)
    set!(ocean.surface.S, variables.salt)
    return nothing
end

Base.eltype(model::EarthSystemModel{<:Any, <:Any, <:VerosOceanSimulation}) = Float64
Oceananigans.Architectures.architecture(model::EarthSystemModel{<:Any, <:Any, <:VerosOceanSimulation}) = CPU()

NumericalEarth.EarthSystemModels.reference_density(ocean::VerosOceanSimulation) = pyconvert(eltype(ocean), ocean.setup.state.settings.rho_0)
NumericalEarth.EarthSystemModels.heat_capacity(ocean::VerosOceanSimulation) = convert(eltype(ocean), 3995)

function NumericalEarth.EarthSystemModels.ocean_surface_velocities(ocean::VerosOceanSimulation)
    u = PyArray(ocean.setup.state.variables.u)
    v = PyArray(ocean.setup.state.variables.v)
    Nxu, Nyu, Nzu = size(u)
    Nxv, Nyv, Nzv = size(v)
    TX, TY, _  = topology(ocean.grid)
    i_indices  = TX == Periodic ? UnitRange(3, Nxu-2) : UnitRange(2, Nxu-2)

    u_view = view(u, i_indices, 3:Nyu-2, Nzu, 1)
    v_view = view(v, 3:Nxv-2,   2:Nyv-2, Nzv, 1)

    return u_view, v_view
end

function NumericalEarth.EarthSystemModels.ocean_surface_salinity(ocean::VerosOceanSimulation)
    S = ocean_salinity(ocean)
    Nx, Ny, Nz = size(S)
    return view(S, :, :, Nz)
end

# Veros hardcodes 2 halos in the x and y direction,
# and each prognostic variable is 4 dimensional, where the first three dimensions
# are x, y, z, and the last index differentiate between variable, tendency at n and tendency at n-1
function NumericalEarth.EarthSystemModels.ocean_temperature(ocean::VerosOceanSimulation)
    T = PyArray(ocean.setup.state.variables.temp)
    Nx, Ny, Nz = size(T)
    return view(T, 3:Nx-2, 3:Ny-2, 1:Nz, 1)
end

# Veros hardcodes 2 halos in the x and y direction,
# and each prognostic variable is 4 dimensional, where the first three dimensions
# are x, y, z, and the last index differentiate between variable, tendency at n and tendency at n-1
function NumericalEarth.EarthSystemModels.ocean_salinity(ocean::VerosOceanSimulation)
    S = PyArray(ocean.setup.state.variables.salt)
    Nx, Ny, Nz = size(S)
    return view(S, 3:Nx-2, 3:Ny-2, 1:Nz, 1)
end

function remove_outputs(setup::Symbol)
    rm("$(setup).averages.nc", force=true)
    rm("$(setup).energy.nc", force=true)
    rm("$(setup).overturning.nc", force=true)
    rm("$(setup).snapshot.nc", force=true)
    return nothing
end

const CCField2D = Field{<:Center, <:Center, <:Nothing}
const FCField2D = Field{<:Face,   <:Center, <:Nothing}
const CFField2D = Field{<:Center, <:Face,   <:Nothing}

function Oceananigans.Fields.set!(field::CCField2D, pyarray::Py, k=pyconvert(Int, pyarray.shape[2]))
    array = PyArray(pyarray)
    Nx, Ny, Nz = size(array)
    set!(field, view(array, 3:Nx-2, 3:Ny-2, k, 1))
    return field
end

function Oceananigans.Fields.set!(field::FCField2D, pyarray::Py, k=pyconvert(Int, pyarray.shape[2]))
    array = PyArray(pyarray)
    Nx, Ny, Nz = size(array)
    TX, TY, _  = topology(field.grid)
    i_indices  = TX == Periodic ? UnitRange(3, Nx-2) : UnitRange(2, Nx-2)
    set!(field, view(array, i_indices, 3:Ny-2, k, 1))
    return field
end

function Oceananigans.Fields.set!(field::CFField2D, pyarray::Py, k=pyconvert(Int, pyarray.shape[2]))
    array = PyArray(pyarray)
    Nx, Ny, Nz = size(array)
    set!(field, view(array, 3:Nx-2, 2:Ny-2, k, 1))
    return field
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
function VerosOceanSimulation(setup::String, setup_name::Symbol)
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

    return VerosOceanSimulation(ocean)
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

Constructs a `LatitudeLongitudeGrid` representing the surface grid of the given Veros `setup`.
Notes: Veros always uses a LatitudeLongitudeGrid with 2 halos in both the latitude and longitude directions.
Both latitude and longitude can be either stretched or uniform, depending on the setup, and while the meridional
direction (latitude) is always Bounded, the zonal direction (longitude) can be either Periodic or Bounded.

Arguments
==========
- `setup`: The Veros setup containing the grid state variables.
"""
function surface_grid(setup)

    xf = Array(PyArray(setup.state.variables.xu))
    yf = Array(PyArray(setup.state.variables.yu))

    xc = Array(PyArray(setup.state.variables.xt))
    yc = Array(PyArray(setup.state.variables.yt))

    xf = xf[2:end-2]
    yf = yf[2:end-2]

    xc = xc[3:end-2]
    yc = yc[3:end-2]

    xf[1] = xf[2] - 2xc[1]
    yf[1] = sign(yf[2]) * (yf[2] - 2yc[1])

    TX = if xf[1] == 0 && xf[end] == 360
        Periodic
    else
        Bounded
    end

    Nx = length(xc)
    Ny = length(yc)

    return LatitudeLongitudeGrid(size=(Nx, Ny), longitude=xf, latitude=yf, topology=(TX, Bounded, Flat), halo=(2, 2))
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
