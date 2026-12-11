using Documenter: doctest

# Doctest output prints types relative to `Main`, so `Main` needs the packages that docs/make.jl loads.
# PythonCall and CondaPkg (for the Veros extension) are left out: loading them resolves a Python
# environment, and the Veros extension has no doctests.
@eval Main begin
    using NumericalEarth
    using Breeze
    using SpeedyWeather, ConservativeRegridding
    using Terrarium
    using CUDA
end

extension_names = (:NumericalEarthBreezeExt,
                   :NumericalEarthSpeedyWeatherExt,
                   :NumericalEarthTerrariumExt)

modules = [Main.NumericalEarth; [Base.get_extension(Main.NumericalEarth, name) for name in extension_names]]

# The same filters as docs/make.jl used when it ran the doctests
doctestfilters = [r"┌ Warning:.*",  # remove standard warning lines
                  r"│ Use at own risk",
                  r"└ @ .*",        # remove the source location of warnings
                  r"(?s)(└── dir:).*" => s"\1"]

# docs/make.jl builds with `doctest = false`: the doctests of the docstrings and of the
# manual pages in docs/src run here instead.
manual = joinpath(@__DIR__, "..", "docs", "src")

doctest(manual, modules; doctestfilters, testset="Doctests")
