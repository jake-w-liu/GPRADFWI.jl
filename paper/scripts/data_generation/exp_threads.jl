# The AD gradient of the primary problem in a process with two default threads against one with one
# default thread. Enzyme 0.13 compiles the reverse sweep of every function with atomic updates of the
# derivatives when Julia has more than one default thread (its compiler sets
# `parallel = Threads.nthreads() > 1` and passes it as `atomicAdd`), although a shot runs on one thread.
# The cost tables therefore count every gradient with one default thread. Each process here is the
# worker of the AD row of the cost table (examples/benchmark_loop_structure.jl --worker primary window ad
# auto instructions), run with --threads=1,0 (the setting of the cost table) and --threads=2,0, together with the worker
# of the forward solve under the same setting; both count the instructions of one call. For each setting a
# further process compiles the AD gradient of a small problem with Enzyme's dump of the code that it
# generates, and atomic_fadd_instructions counts the atomic additions (atomicrmw fadd) in that code.
#   julia +1.13.5 --project=$GPR_PACKAGE exp_threads.jl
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
    map(("1,0", "2,0")) do flag
        worker(mode, block) = begin
            raw = joinpath(tmp, "threads_$(replace(flag, ',' => '_'))_$mode")
            run(`$julia --startup-file=no --project=$project --threads=$flag $WORKER --worker primary window $mode $block instructions $raw`)
            deserialize(raw)
        end
        (; flag, pools=pools(flag), atomics=atomic_additions(flag), ad=worker("ad", "auto"), forward=worker("forward", "nt"))
    end
end
reference = first(measured).ad.gradient
rows = map(measured) do m
    r = m.ad
    (; default_threads=m.pools[1], interactive_threads=m.pools[2], nx=r.nx, ny=r.ny, nt=r.nt,
       parameters=r.parameters, block_size=r.block, record_bytes=r.record_bytes,
       ad_instructions=r.instructions, forward_instructions=m.forward.instructions,
       ad_over_forward=r.instructions / m.forward.instructions,
       gradient_relative_difference=norm(r.gradient - reference) / norm(reference),
       atomic_fadd_instructions=m.atomics)
end
write_rows(joinpath(DATA, "bench", "threads_primary.csv"), rows;
           comment="One fresh process per thread setting and method, counted with one counting thread; $(provenance(threads=false)), " *
                   "$(Sys.KERNEL). The workers of the AD and forward rows of loops_primary.csv; gradient_relative_difference refers to " *
                   "the gradient of the process with one default thread. atomic_fadd_instructions counts the atomic additions " *
                   "in the code that Enzyme generates for the AD gradient of a small problem with the setting of the row.")
foreach(println, rows)
