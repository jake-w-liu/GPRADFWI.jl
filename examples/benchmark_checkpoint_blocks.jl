# Block length of the reverse sweep against time and peak memory of the
# reverse-mode gradient for one shot.
#   julia --project=. examples/benchmark_checkpoint_blocks.jl primary blocks.csv 3
# Positional arguments: medium|primary, output CSV, repetitions, block lengths.
# Every block length is measured in a fresh process by the worker of
# benchmark_loop_structure.jl; the last row (block = nt) is a single sweep.
# The gradient is that of the package (`window`); GPR_BLOCK_LOOPS=regions
# measures the Enzyme gradient of the production step instead.
include(joinpath(@__DIR__, "benchmark_loop_structure.jl"))

if abspath(PROGRAM_FILE) == @__FILE__
    scale = get(ARGS, 1, "medium")
    path = get(ARGS, 2, "checkpoint_blocks_$scale.csv")
    reps = parse(Int, get(ARGS, 3, "3"))
    blocks = length(ARGS) > 3 ? ARGS[4:end] : ["4", "8", "16", "24", "33", "48", "64", "96", "128", "192", "257", "514", "nt"]
    loops = get(ENV, "GPR_BLOCK_LOOPS", "window")
    loop_report(scale, path, reps, [(loops, "ad", block) for block in blocks])
end
