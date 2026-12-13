# The AD gradient of the primary problem in a process with two default threads against one
# with one default thread. Enzyme 0.13 compiles the reverse sweep of every function with
# atomic updates of the derivatives when Julia has more than one default thread (its compiler
# sets `parallel = Threads.nthreads() > 1` and passes it as `atomicAdd`), although a shot runs
# on one thread. The table of the 2D costs therefore times every gradient with one default
# thread. Each process here is the worker of that table's AD row (examples/
# benchmark_loop_structure.jl --worker primary window ad auto <repetitions>): its computing
# thread is bound to the processor in GPR_BENCH_CPU (default: the first of GPR_BENCH_CPUS,
# 19 as for the cost table), it compiles on a small grid, records the memory of a first
# gradient, and every repetition times the forward solve, the hand adjoint and the AD gradient
# in turn. A row is one repetition; ad_over_forward divides the gradient by the forward solve
# of the same repetition. The processes run one after the other, with --threads=1,1 (the
# setting of the cost table) and --threads=2 (two default threads and one interactive thread).
# For each setting a further process compiles the AD gradient of a small problem with Enzyme's
# dump of the code that it generates, and atomic_fadd_instructions counts the atomic additions
# (atomicrmw fadd) in that code, a count that does not depend on the load of the machine.
#   julia +1.13.5 --project=$GPR_PACKAGE exp_threads.jl [repetitions]
include("common.jl")
using Serialization
if ARGS == ["--probe"]
    GPRADFWI.Enzyme.Compiler.DumpPostEnzyme[] = true
    n, p = 32, 10
    cfg = create_config(nx=n, ny=n, dx=0.005, fc=500e6, npml=p, src_ix=16, src_iy=13, rx_iy=13, rx_ix_list=[14, 18], nt=12)
    e, d, t, s = fill(4.0, n, n), fill(4.0, n, n), fill(0.3e-9, n, n), fill(0.005, n, n)
    mask = falses(n, n)
    mask[14:18, 14:18] .= true
    checkpointed_gradient(e[mask], cfg, zeros(cfg.nt, 2), create_source(cfg), e, d, t, s, mask)
    exit()
end
const WORKER = joinpath(PKG, "examples", "benchmark_loop_structure.jl")
repetitions = parse(Int, get(ARGS, 1, "3"))
cpu = get(ENV, "GPR_BENCH_CPU", first(split(get(ENV, "GPR_BENCH_CPUS", "19"), ',')))
project = dirname(Base.active_project())
julia = Base.julia_cmd()
pools(flag) = parse.(Int, split(readchomp(`$julia --startup-file=no --threads=$flag -e 'print(Threads.nthreads(:default), " ", Threads.nthreads(:interactive))'`)))
"Atomic additions in the code that Enzyme generates for the AD gradient of a small problem under `flag`."
function atomic_additions(flag)
    mktempdir() do tmp
        dump = joinpath(tmp, "dump.ll")
        probe = `$julia --startup-file=no --project=$project --threads=$flag $(@__FILE__) --probe`
        open(io -> run(pipeline(probe; stdout=devnull, stderr=io)), dump, "w")
        code = read(dump, String)
        occursin("define ", code) || error("Enzyme dumped no code under --threads=$flag")
        return count("atomicrmw fadd", code)
    end
end
measured = mktempdir() do tmp
    map(("1,1", "2")) do flag
        raw = joinpath(tmp, "threads_" * replace(flag, ',' => '_'))
        worker = `$julia --startup-file=no --project=$project --threads=$flag $WORKER --worker primary window ad auto $repetitions $raw`
        run(setenv(worker, merge(ENV, Dict("GPR_BENCH_CPU" => cpu))))
        (; flag, pools=pools(flag), atomics=atomic_additions(flag), result=deserialize(raw))
    end
end
reference = first(measured).result.gradient
rows = NamedTuple[]
for m in measured, k in 1:repetitions
    r = m.result
    push!(rows, (; default_threads=m.pools[1], interactive_threads=m.pools[2], repetition=k, nx=r.nx, ny=r.ny, nt=r.nt,
                   parameters=r.parameters, block_size=r.block, record_bytes=r.record_bytes,
                   ad_seconds=r.seconds[k], forward_seconds=r.forward_seconds[k], hand_seconds=r.hand_seconds[k],
                   ad_over_forward=r.seconds[k] / r.forward_seconds[k], ad_over_hand=r.seconds[k] / r.hand_seconds[k],
                   collector_seconds=r.collector[k], peak_memory_rise_bytes=r.peak_rise,
                   gradient_relative_difference=norm(r.gradient - reference) / norm(reference),
                   atomic_fadd_instructions=m.atomics,
                   processor=something(r.processor, -1), other_load_processors=round(r.other_load; digits=2)))
end
write_rows(joinpath(DATA, "bench", "threads_primary.csv"), rows;
           comment="One fresh process per thread setting, its computing thread bound to logical processor $cpu; " *
                   "Julia $VERSION, Enzyme $(pkgversion(GPRADFWI.Enzyme)), GPRADFWI $(pkgversion(GPRADFWI)) ($(package_commit())), " *
                   "$(Sys.cpu_info()[1].model), $(Sys.KERNEL). The worker of the AD row of loops_primary.csv; every repetition " *
                   "times the forward solve, the hand adjoint and the AD gradient in turn. gradient_relative_difference refers to " *
                   "the gradient of the process with one default thread. atomic_fadd_instructions counts the atomic additions " *
                   "in the code that Enzyme generates for the AD gradient of a small problem with the setting of the row. " *
                   "other_load_processors is the largest number of " *
                   "processors that the rest of the machine kept busy during a timed call of the process.")
foreach(println, rows)
