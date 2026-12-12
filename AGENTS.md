# NumericalEarth.jl — Agent Rules

## Project Overview

NumericalEarth.jl provides infrastructure for running Earth system model components—ocean, atmosphere, sea ice, and others—coupled together or driven by prescribed datasets. The coupling interface is generic: plug in [Oceananigans.jl](https://github.com/CliMA/Oceananigans.jl) for ocean dynamics, [ClimaSeaIce.jl](https://github.com/CliMA/ClimaSeaIce.jl) for sea ice, SpeedyWeather or other atmospheric models, or use reanalysis products like JRA55 and ERA5 as prescribed forcing.

## Language & Environment

- **Julia 1.10+** | CPU and GPU (CUDA)
- **Key packages**: Oceananigans.jl, ClimaSeaIce.jl, SpeedyWeather.jl,
                    KernelAbstractions.jl, CUDA.jl, Enzyme.jl, Reactant.jl
- **Style**: ExplicitImports.jl for source code; `using NumericalEarth` for examples
- **Testing**: ParallelTestRunner.jl for distributed testing

### Environments

- The root environment treats Breeze, Makie, and other extension triggers as **weakdeps** —
  `julia --project=.` cannot `using Breeze`. Run Breeze-coupled code with `--project=test`
  or `--project=docs`.
- Manifests go stale when compat bounds or `[sources]` pins change —
  re-resolve before diagnosing load errors or "undeclared at import time" warnings.
- Quick syntax check without loading packages:
  `julia -e 'Meta.parseall(read("file.jl", String))'`.

## Reactant compilation

- Launch Reactant workflows with `julia -O0 --project=...`, including precompilation,
  native reference runs, gradient tests, and resume jobs. Set the flag explicitly in launchers.
- Record `Base.JLOptions().opt_level`, Julia/package versions, and the launch command in run logs.
  Julia's host optimization level is separate from Reactant's MLIR/XLA backend settings.
- `-O0` avoids expensive Julia LLVM optimization of large model structs and generated wrappers.
  See [Reactant #3939](https://github.com/EnzymeAD/Reactant.jl/issues/3939#issuecomment-7658226987).
  Julia-executed code can run slower; measure package loading, construction, primal/reverse compilation,
  first execution, and GPU-synchronized warm runtime separately before claiming an overall speedup.
- When changing flags, use compatible package caches and record the level per process. Preserve running
  work; update future launches at a safe boundary. Slurm copies batch scripts at submission, so edits
  to a launcher do not update already-queued jobs.

## Critical Rules

### Kernel Functions (GPU compatibility)

- Use `@kernel` / `@index` (KernelAbstractions.jl)
- Kernels must be **type-stable** and **allocation-free**
- Use `ifelse` — never short-circuiting `if`/`else` or ternary `?`/`:` in kernels
- No error messages, no Models inside kernels
- Mark functions called inside kernels with `@inline`
- **Never loop over grid points outside kernels** — use `launch!`
- **Use literal zeros**: `max(0, a)` not `max(zero(FT), a)`. Julia handles type promotion.

### Type Stability & Memory

- All structs must be concretely typed. **Never use `Any` as a type parameter or field type.**
- Use the **materialization pattern**: user-facing constructor creates a "skeleton" struct with
  placeholder types (like `Nothing`), then `materialize_*` creates the fully-typed version.
- For mutable state within an immutable struct, use a `mutable struct` as the field type.
- Type annotations are for **dispatch**, not documentation
- Minimize allocation; favor inline computation

### Imports

- Source code: explicit imports (checked by tests). **Never write `import` in `src/` or `ext/`** —
  not to extend functions (`import ..DataWrangling: foo`), not to bring in a module (`import Dates`).
  Bring names in with `using Module: Module, name`, and extend with the qualified name:
  `Module.function_name(...) = ...` or `function Module.function_name() ... end`
  (e.g. `DataWrangling.metadata_filename(::GEBCO2026, ...) = ...`,
  `Oceananigans.Fields.set!(nm::NestedModel, ...) = ...`)
- Helpers shared by several dataset modules live in their common parent (e.g. `DataWrangling`),
  never in one sibling that the others reach into (e.g. `using ..ERA5: is_zip` from another dataset)
- Exports at the top of module files, before other code
- Import Oceananigans/NumericalEarth names first, then external packages
- Internal NumericalEarth imports use absolute paths, not relative
- Examples/docs: rely on `using Oceananigans` and `using NumericalEarth`

### Docstrings

- Use `$(TYPEDSIGNATURES)` or `$(SIGNATURES)` (never write explicit signatures), imported from
  `NumericalEarth`, not DocStringExtensions: they show default values with DocStringExtensions v0.10
  and plain signatures with v0.9
- **ALWAYS `jldoctest` blocks, NEVER plain `julia` blocks** — doctests are tested; plain blocks rot
- Include expected output after `# output`; prefer `show` methods over boolean comparisons
- **Citations**: Use inline `[Author (year)](@cite Key)` syntax woven into prose
- Use unicode for math (`θ`, `ρ`, `Π`), not LaTeX

### Documentation pages (`docs/src/**.md`)

- **ALWAYS `@example <label>` blocks, NEVER plain `julia` code fences** — `@example` blocks
  are executed by Documenter and their output is rendered into the page; plain `julia` blocks
  are dead text (no execution, no output) and silently rot
- Reuse the same `@example <label>` across blocks on one page to share state (imports, variables)

### Software Design

- **Never unpack a property immediately after a constructor** (`foo(args...).bar`). It means the
  constructor returns the wrong type for the call site — fix it by providing a constructor that
  returns what's needed (e.g. a model-level `atmosphere_model(grid; …)` alongside the simulation-level
  `atmosphere_simulation(grid; …)`), not by reaching into the result. Use constructors as designed.
- **The example drives the API**: when an example (or script) hand-rolls infrastructure — region
  padding, relaxation masks, terrain preparation, initialization, output slicing — push it into
  the library as a constructor keyword, dataset hook, or exported utility. Don't polish the
  hand-rolled version in place.
- **Constructors own their domain**: derive what is derivable instead of requiring precomputed
  inputs — regions from grids plus the dataset's `default_horizontal_padding`, anchors from the dataset,
  physics defaults internally. The user supplies intent (`grid`, `dataset`, `dates`), not plumbing.
- **Dataset objects carry product identity only** (cadence, levels, native grid) — never variable
  names, regions, or dates. Dataset-specific behavior enters through `DataWrangling` hooks
  (`default_horizontal_padding`, `matching_single_level_dataset`, `default_download_directory`, …)
  dispatched on the dataset type, so downstream packages can add datasets without touching
  NumericalEarth.
- **Date windows are `(start_date, end_date)` tuples**, expanded to the dataset's native cadence
  by `DataWrangling.expand_dates`. Don't add `start_date`/`end_date` keyword arguments to new code.
- **Put key identity in `Base.summary`** (e.g. a regional atmosphere's domain bounds) so composite
  models' displays inherit it — never manually print what `show`/`summary` already displays.
- **Extension-implemented API**: declare a stub with docstring and export in `src`
  (`function foo end`), define the method in the extension as `NumericalEarth.Module.foo(...) = ...`.
- **New extensions**: add the extension's trigger packages to `test/Project.toml` and load them with
  `using` in `test/test_quality_assurance.jl` — ExplicitImports checks only extensions that are loaded.
- Minimize code duplication (allow only for trivial one-liners)
- When something would be better in Oceananigans, add a detailed TODO note
- Almost always extend functions in source code, not in examples
- Coding style: consult `docs/src/appendix/notation.md` for variable names
- Use math or English consistently in expressions; don't mix
- Keyword arguments: no-space for inline `f(x=1)`, single-space for multiline `f(a = 1, b = 2)`

## Naming Conventions

- **Files**: snake_case — `atmosphere_model.jl`
- **Types/Constructors**: PascalCase — `AtmosphereModel`
- **Functions**: snake_case — `compute_pressure!`
- **Kernels**: may prefix with underscore — `_kernel_function`
- **Variables**: English long name or unicode from `notation.md`. Add new variables to that table.
- **Avoid abbreviations**: `latitude` not `lat`, `temperature` not `temp`
- **American English** in code, comments, docstrings, and docs: `center` not `centre`,
  `meter` not `metre`, `neighbor` not `neighbour`, `behavior` not `behaviour`, `-ize` not `-ise`.
  Proper nouns keep their own spelling (European **Centre** for Medium-Range Weather Forecasts).

## Module Structure

```
src/
├── NumericalEarth.jl         # Main module, exports
├── Atmospheres/              # Atmosphere components (prescribed, or Breeze via extension)
├── Bathymetry/               # Downloading, regridding, and smoothing bathymetry and topography
├── DataWrangling/            # Datasets for bathymetry, initialization, forcing, restoring, validation
├── Diagnostics/              # Diagnostics across model components
├── EarthSystemModels/        # Brings all Earth system model components together
├── Grids/                    # Pressure-level grids
├── Lands/                    # Land components (prescribed, slab, hydrology, river routing)
├── NestedModels/             # Nested regional models driven by a parent
├── Oceans/                   # Ocean components (Oceananigans simulations, slab, prescribed)
├── Radiations/               # Prescribed radiation and surface radiative properties
└── SeaIces/                  # Sea ice components
```

## Common Pitfalls

1. **Type instability** in kernels — ruins GPU performance
2. **Overconstraining types**: use annotations for dispatch, not documentation
3. **Missing imports**: tests will catch this — add explicit imports
4. **Plain `julia` blocks in docstrings**: always use `jldoctest`
5. **Subtle bugs from missing method imports**, especially in extensions
6. **Never extend `getproperty`** to fix undefined property bugs — fix the caller instead
7. **"Type is not callable"**: variable name shadows a function — rename or qualify
8. **Quick fixes that break correctness**: if a test fails after a change, revisit the original edit
9. **Scope creep in PRs**: keep changes focused on a single concern
10. **Modifying Project.toml dependencies**: never add, remove, or change `[deps]` or `[weakdeps]`
    in the root `Project.toml` unless the task absolutely requires it. Dependency changes have
    wide-reaching consequences — they affect CI, load time, and downstream compatibility.
    Only touch `[compat]` bounds when explicitly asked.

## Git Workflow & Whitespace

Follow [ColPrac](https://github.com/SciML/ColPrac). Feature branches, descriptive commits,
update tests and docs with code changes, check CI before merging.

Before committing: remove trailing whitespace, remove trailing blank lines, ensure each file
ends with exactly one newline.

## Agent Behavior

- **Before presenting any change, run the checklist in `.claude/rules/restraint-rules.md` over your own
  `git diff` and cut what it catches.** Report the result in one line. This is mandatory for every edit.
- Prioritize type stability and GPU compatibility
- Follow established patterns in existing code
- Add tests for new functionality; update exports when adding public API
- Reference physics equations in comments when implementing dynamics
- When unsure: study working examples in `examples/` first, look at similar
  Oceananigans implementations, review tests for usage patterns

## Further Reading

Detailed reference docs are in `.agents/` — read on demand:

| Document | Content |
|----------|---------|
| `.agents/cluster.md` | Slurm/GPU clusters: precompilation, MPI launches, job health, sysimages |

### Auto-loading Rules

Rules in `.claude/rules/` load automatically when you touch matching files:
- `kernel-rules.md` — GPU kernel requirements (src/)
- `docstring-rules.md` — docstring and jldoctest conventions (src/)
- `testing-rules.md` — test writing and running (test/)
- `docs-rules.md` — documentation building and style (docs/)
- `examples-rules.md` — Literate.jl example conventions (examples/)
- `style-rules.md` — naming, notation, and comment style (src/, test/, validation/, examples/)
- `julia-repl-rules.md` — prefer an MCP Julia REPL over Bash when available (always)
- `restraint-rules.md` — **keeping the code human-written**: diff size, one invariant one mechanism,
  no guards for unreachable states, comments that describe only this code (src/, test/, examples/)
