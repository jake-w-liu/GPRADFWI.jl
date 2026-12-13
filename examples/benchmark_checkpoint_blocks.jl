# Block length of the reverse sweep against time and peak memory of the
# reverse-mode gradient for one shot.
#   julia --project=. examples/benchmark_checkpoint_blocks.jl primary blocks.csv 3
# Positional arguments: medium|primary, output CSV, repetitions, block lengths.
# Every block length is measured in a fresh process by the worker of
# benchmark_loop_structure.jl. The default series ends in a single sweep (nt).
# GPR_BLOCK_LOOPS selects the package gradient (window, the default), the
# production step (regions) or the step with per-cell tests (cell_tests).
include(joinpath(@__DIR__, "benchmark_loop_structure.jl"))

function checkpoint_block_arguments(args)
    scale = get(args, 1, "medium")
    path = get(args, 2, "checkpoint_blocks_$scale.csv")
    reps = parse(Int, get(args, 3, "3"))
    reps > 0 || throw(ArgumentError("repetitions must be positive"))
    loops = String(strip(get(ENV, "GPR_BLOCK_LOOPS", "window")))
    loops in ("window", "regions", "cell_tests") ||
        throw(ArgumentError("GPR_BLOCK_LOOPS must be window, regions or cell_tests"))

    if length(args) > 3
        # Check the entire list before the reference runs and the first CSV write.
        blocks = args[4:end]
        for block in blocks
            block in ("nt", "auto") && continue
            n = tryparse(Int, block)
            !isnothing(n) && n > 0 ||
                throw(ArgumentError("expected a positive block length, nt or auto, got $(repr(block))"))
        end
    else
        blocks = ["4", "8", "16", "24", "33", "48", "64", "96", "128", "192", "257"]
        # The worker caps 514 at nt on medium (456 steps). Keep just the final nt.
        scale == "medium" || push!(blocks, "514")
        push!(blocks, "nt")
    end
    return scale, path, reps, [(loops, "ad", block) for block in blocks]
end

if abspath(PROGRAM_FILE) == @__FILE__
    loop_report(checkpoint_block_arguments(ARGS)...)
end
