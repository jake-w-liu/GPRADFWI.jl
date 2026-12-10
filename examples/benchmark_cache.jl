# Cost per cell and time step of the forward solve and of the AD gradient of
# one shot of the primary 2D problem, with every cell divided into k x k cells
# for k = 1..4 (cells of 5, 2.5, 1.67 and 1.25 mm, for the same section and
# record length). The nine arrays that a forward step reads, four fields and
# five coefficients, grow from 2.4 MB to 39 MB over this range, so the series
# shows how the cost per cell changes as these arrays outgrow the caches of
# the processor.
#   julia --project=. examples/benchmark_cache.jl cache.csv [repetitions] [largest k of the gradient]
# All rows are measured in one process with one computing thread, which is
# compiled by the first call; every size is run once before it is timed. The
# AD gradient uses region loops and the default blocks, round(sqrt(nt/1.8)) steps. With
# GPR_BENCH_CPU=<n> the computing thread is bound to logical processor n. Every
# row gives the processors that the rest of the machine kept busy during its
# timed calls, and GPR_BENCH_MAX_OTHER_LOAD=<x> repeats a row with more than x
# (see peak_memory.jl).
using GPRADFWI, Enzyme, Statistics
include(joinpath(@__DIR__, "benchmark_loop_structure.jl"))

function cache_series(path, reps, kmax_gradient)
    cpu = bind_processor()
    base = loop_problem("primary")
    bound = isnothing(cpu) ? "" : " bound to logical processor $cpu"
    open(path, "w") do io
        println(io, "# The primary problem with cells divided k x k; one process with one computing thread$bound; Julia $VERSION, ",
                "Enzyme $(pkgversion(Enzyme)), $(Sys.cpu_info()[1].model), $(Sys.KERNEL).")
        println(io, "# working_set_bytes counts the nine arrays of a forward step in Float64; the gradient uses region loops and the default blocks of round(sqrt(nt/1.8)) steps.")
        println(io, "# other_load_processors is the number of processors that the rest of the machine kept busy during the timed calls of the row.")
        println(io, "k,nx,ny,nt,working_set_bytes,mode,block_size,repetitions,median_seconds,minimum_seconds,ns_per_cell_step,other_load_processors")
        for k in 1:4
            p = k == 1 ? base : refined_problem(base, k)
            nx, ny, nt = p.cfg.nx, p.cfg.ny, p.cfg.nt
            cells_steps = nx * ny * nt
            function row(mode, block, call)
                call()
                t, other_load = measure_quietly(last) do
                    with_other_load(() -> [(GC.gc(); @elapsed call()) for _ in 1:reps])
                end
                println(io, join((k, nx, ny, nt, 9 * nx * ny * sizeof(Float64), mode, block, reps,
                                  median(t), minimum(t), 1e9 * median(t) / cells_steps, round(other_load; digits=2)), ','))
                flush(io)
            end
            row("forward", 0, () -> forward_with(GPRADFWI._wave_step!, p))
            if k <= kmax_gradient
                block = GPRADFWI._default_block_size(nt)
                row("ad", block, () -> gradient_with(GPRADFWI._wave_step!, p, block))
            end
        end
    end
    return path
end

if abspath(PROGRAM_FILE) == @__FILE__
    cache_series(get(ARGS, 1, "cache_primary.csv"), parse(Int, get(ARGS, 2, "3")), parse(Int, get(ARGS, 3, "4")))
end
