---
paths:
  - src/**/*.jl
  - test/**/*.jl
  - validation/**/*.jl
  - examples/**/*.jl
---

# Style Rules

These rules are **ALWAYS** in effect. Apply them in every file, every scope — no exceptions.

## Variable Naming

### Rule 1 — Never mix math and verbose notation in the same identifier

A single identifier is *either* fully math notation *or* fully verbose English. Never half-and-half.

- ❌ `T_air`, `temp_a`, `Nz_max`, `dt_start`
- ✅ math: `Tₐ`, `Tᵃ`, `Ta`, `Nz`, `dt`
- ✅ verbose: `air_temperature`, `maximum_vertical_grid_size`, `start_timestep`

In the same scope, pick one style and stay consistent — don't write `t_start` alongside `start_time`, or `t_s` next to `time_series`.

Default by context:
- **Inside kernels / computational inner loops**: prefer math notation (`τ`, `δT`, `Nz`, `φ`, `λ`)
- **Outside kernels (scripts, function signatures, keyword arguments, user-facing APIs)**: prefer verbose notation

### Rule 2 — Verbose variables read in English, no truncation, qualifier-first

Verbose names must read as natural English noun phrases. Adjectives/qualifiers come *before* the noun, and no word is truncated.

- ❌ `temp_air` (truncated + adjective after noun)
- ❌ `temperature_air` (adjective after noun)
- ❌ `air_temp` (truncated)
- ✅ `air_temperature`
- ❌ `vel_horiz_max` → ✅ `maximum_horizontal_velocity`
- ❌ `coeff_diff` → ✅ `diffusion_coefficient`

### Rule 3 — No underscores in math notation

Math-style identifiers never use `_`. Use sub/superscript Unicode or concatenation instead.

- ❌ `d_K`, `T_a`, `u_star`
- ✅ `dK`, `dᴷ`, `Ta`, `Tₐ`, `Tᵃ`, `u★`, `uₛ`

(This rule combined with Rule 1 means: if you see `_` in a name, the whole name must be verbose English.)

### Rule 4 — Leading `_` is reserved for `@kernel` functions

A name starting with `_` is reserved by convention for the `@kernel` form of a launching function (e.g., `compute_tendencies!` launches `_compute_tendencies!`). Never use a leading `_` for ordinary helpers, internal utilities, or "private" functions — pick a real name instead.

- ❌ `_helper`, `_compute_internal`, `_validate` (for non-kernel helpers)
- ✅ `compute_internal`, `validate_inputs`, `apply_boundary`
- ✅ `_compute_tendencies!` (only because it is the `@kernel` paired with `compute_tendencies!`)

### Rule 5 — `set!` keywords are the fields' symbols

The keywords of a `set!` are the short symbols of what they set, from `notation.md`, as `u`, `v`, `T`, `q`, `p` are.

- ❌ `set!(atmosphere; downwelling_shortwave = 300, downwelling_longwave = 350)`
- ✅ `set!(atmosphere; ℐꜜˢʷ = 300, ℐꜜˡʷ = 350)`

## Comments

Be synthetic with comments. Code should be self-documenting through clear names (see the variable naming rules above) and obvious structure — heavy commentary is a sign the code itself needs work, not more prose around it.

- Default to **no comment**. If a reader who knows the language and domain can follow the code from names and shape alone, the comment is noise.
- Add a comment only when the **logic is genuinely convoluted** and a one-line hint saves the reader real time: a non-obvious invariant, a subtle index trick, a workaround for a specific upstream bug, a numerical-stability detail, a sign convention that contradicts intuition.
- Keep such comments **surgical and minor**: one line, placed exactly at the confusing step. Never restate what the next line obviously does.
- Do not write block comments or multi-paragraph docstrings inside function bodies. Section banners that group a long function into labeled stages are fine. Do not narrate the task ("added for X", "fixes Y"), reference callers, or leave TODO-style commentary unless explicitly requested.
- ❌ `# increment counter` above `i += 1`
- ❌ `# loop over all cells` above `for cell in cells`
- ✅ `# offset by -1 because Fortran indexing is preserved in the on-disk layout`
- ✅ `# use Kahan summation here: naïve sum loses ~3 digits on long trajectories`
- A multi-branch `if` gets one short comment on each branch, saying which case it is.

## Plain Code

Write the obvious version, even when it is longer. A reader should understand it on first read.

- A condition on a type is resolved at compile time, so branch on it with a plain `if`, never with a `Val` helper.
  - ❌ `when_presented(Val(:x in names), land) do land ... end`
  - ✅ `if haskey(land, :x) ... else ... end`
- Loops, not generators or conditionals nested in tuples.
  - ❌ `Tuple(f(x) for x in xs if c(x))`
  - ✅ a `for` loop that builds the tuple
- No loop over a few named things of different types: write one call per thing.
  - ❌ `for tile in (interface.vegetated, interface.bare); validate_formulation(tile, roles, grid); end`
  - ✅ `validate_formulation(interface.vegetated, roles, grid)` then `validate_formulation(interface.bare, roles, grid)`
- A change that replaces a comparison replaces it where it is: keep the loop or call around it as it was.
  - ❌ a new index-tracking loop to swap `grid in distinct_grids` for another predicate
  - ✅ `if !any(same_horizontal_cells.(distinct_grids, Ref(grid)))`
- No helper for a one-liner used once or twice: write it at each site. A new name exists only for dispatch or for a
  concept a physicist would recognize.
- No lambdas that build values (`map(x -> ...)`): add a method to an existing function.
- Many nested loops with a branch on the type of each element mean the data comes in several shapes: give the data one
  shape instead of parsing it.
- Write the kernel a step needs; do not assemble the step from lazy operations (`KernelFunctionOperation`,
  `RegriddedOperation`) whose machinery a reader has to know.

## No Workarounds

- When an API lacks what you need, add it where it belongs (a method in `src/oceananigans_changes.jl` or the other patch
  files, marked for upstream), never route around it, and say so before writing it.
  - ❌ `contiguousrange(horizontally_extended_interior_kernel_parameters(underlying_grid(grid)))` to get a 2-D range
  - ✅ `surface_kernel_parameters(grid)`, the 2-D range Oceananigans has
- Never pass a placeholder for an argument because the callee happens to ignore it: call, or add, the method that takes
  only what it uses.
  - ❌ `interpolate(indices, source, cell_centers, nothing)`
  - ✅ `interpolate(indices, source)`
- Never reach into another package's internals (an extension's private function through `Base.get_extension`, a
  struct's work arrays). When it cannot be avoided yet, mark it with a TODO for upstream.
- A kernel's index dimensions match its kernel parameters: a 2-D kernel launches over 2-D parameters.
- Immersed cells never take part in a kernel: launch with the grid's own kernel parameters, which follow its active map,
  never with `underlying_grid(grid)` to get around them. A component placed on another component's immersed cells is a
  setup error, not a case for the core.
- No Reactant in the main code: what Reactant needs lives in the Reactant extension, or upstream where the limitation
  is. Never a branch, field or mask in `src` that exists for Reactant.
  - ❌ `if architecture(grid) isa ReactantState; cells = surface_kernel_parameters(grid); end` in `compute_fluxes!`, and
    an `is_present` field in `Coupling` to mask the cells it adds
  - ✅ the `IndexMap` Reactant cannot trace made traceable where it is defined, with the coupler unchanged

## Explicit Assumptions

- Every assumption a rule makes is stated where the rule is (its docstring), checked with a one-sentence error where it
  can fail, or removed by making the rule uniform.
- A data structure has the same shape in every configuration: no key that exists only for some grids, and no behavior
  decided by whether a key is present.
- Never cover a situation that cannot happen. Before adding a method for a case, check that the case exists.
  - ❌ a method for a sea ice without an ocean: `EarthSystemModel` rejects a sea ice whose ocean is absent
  - ✅ `η = ZeroField()` where `isnothing(model.free_surface)`: the nonhydrostatic ocean has a rigid lid

## Names

- No invented terminology: use the names the code or Oceananigans already has. Not "provider", not "cell" for a piece of
  the exchange grid, not "onto", "back" or "move" for interpolating and regridding.
