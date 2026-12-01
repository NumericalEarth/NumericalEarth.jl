# Shared by the test/reactant files, each of which includes it so that it also runs alone: the Reactant backend
# follows GPU_TEST.

using Reactant: Reactant
using CUDA

gpu_test = get(ENV, "GPU_TEST", "false") == "true"
Reactant.set_default_backend(gpu_test ? "gpu" : "cpu")

# TODO: `reactant_compile_options()` of OceananigansReactantExt once Oceananigans 0.119 is released
# (CliMA/Oceananigans.jl#6625); these are its options
compile_options = Reactant.CompileOptions(; raise = true, raise_first = true, sync = true,
                                          excluded_passes = ["remove_loop_carried_dependencies_from_while_load_operations",
                                                             "while_is_copy_simplify",
                                                             "loop_unswitch",
                                                             "while_elementwise_reduction_to_reduce",
                                                             "greedy_while_loop_batch_fission",
                                                             "zero_extent_tensor_canon"])

# Runs `f` under Reactant's profiler and saves the trace in REACTANT_PROFILE_DIR/`name`, to open at ui.perfetto.dev
profile_directory = get(ENV, "REACTANT_PROFILE_DIR", joinpath(@__DIR__, "profiles"))
with_profile(f, name) = Reactant.Profiler.with_profiler(f, mkpath(joinpath(profile_directory, name)))

# The largest resident memory of this process so far, for the progress messages of the long compiles
peak_memory() = Base.format_bytes(Sys.maxrss())

# Runs `expr` on a task with a larger stack (16 MiB by default), as Breeze's Reactant tests do: tracing a large
# model can overflow the default stack, often only on CI machines (JuliaLang/julia#54998).
macro with_stack_size(stack_size, expr)
    return quote
        local task = Task(() -> $(esc(expr)), $(esc(stack_size)))
        schedule(task)
        fetch(task)
    end
end

macro with_stack_size(expr)
    return :(@with_stack_size 16 << 20 $(esc(expr)))
end
