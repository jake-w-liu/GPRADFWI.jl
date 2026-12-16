# Why the reverse sweep of the AD gradient costs more than that of the hand-derived adjoint:
# the interior 2D TM step on the primary grid (200 x 170 cells, 1028 steps; no CPML, no pole),
# written three ways with plain Julia loops and no AD tool.
#   julia --project=. examples/benchmark_scatter.jl output.csv [repetitions]
# `forward` is the step (each update gathers the values of neighbouring cells). `scatter` is its
# reverse written update by update in reverse order, as reverse-mode AD transposes it: each update
# adds the sensitivity of its result to every value that it read. `gather` computes the same
# sensitivities, each once per step from its neighbours, as the hand-derived adjoint of the
# package does. Stores per interior cell and step, counted in the loop bodies below: forward 3
# (hx, hy, ez); scatter 11 (5 in the reversed E update, 1 in its shifted loop, 3 and 2 in the
# reversed Hy and Hx updates); gather 5 (hyb, hxb, and eb three times).
# One process with one computing thread (bound as in peak_memory.jl); every timed run records the
# processors that the rest of the machine kept busy, and the table gives the fastest and the
# median of the repetitions, which run in turn.
using GPRADFWI, LinearAlgebra, Random, Statistics
include(joinpath(@__DIR__, "peak_memory.jl"))
include(joinpath(@__DIR__, "provenance.jl"))
const NX, NY, NT = 200, 170, 1028
const STORES = (forward=3, scatter=11, gather=5)

function forward!(ez, hx, hy, ca, cb, db)
    @inbounds for j in 1:NY-1, i in 1:NX
        hx[i, j] -= db * (ez[i, j+1] - ez[i, j])
    end
    @inbounds for j in 1:NY, i in 1:NX-1
        hy[i, j] += db * (ez[i+1, j] - ez[i, j])
    end
    @inbounds for j in 2:NY, i in 2:NX
        ez[i, j] = ca[i, j] * ez[i, j] + cb[i, j] * ((hy[i, j] - hy[i-1, j]) - (hx[i, j] - hx[i, j-1]))
    end
end
# Reverse of `forward!` statement by statement, in reverse order: each update adds the sensitivity of
# its result to every value it read. The x-differences use a shifted second loop so that every loop
# vectorizes, as the row buffer of the AD step does.
function reverse_scatter!(eb, hxb, hyb, ca, cb, db, g)
    @inbounds for j in NY:-1:2
        for i in 2:NX
            g[i] = cb[i, j] * eb[i, j]
            hyb[i, j] += g[i]
            hxb[i, j] -= g[i]
            hxb[i, j-1] += g[i]
            eb[i, j] *= ca[i, j]
        end
        for i in 2:NX
            hyb[i-1, j] -= g[i]
        end
    end
    @inbounds for j in NY:-1:1
        for i in 1:NX-1
            g[i] = db * hyb[i, j]
            eb[i, j] -= g[i]
        end
        for i in 1:NX-1
            eb[i+1, j] += g[i]
        end
    end
    @inbounds for j in NY-1:-1:1, i in 1:NX
        d = db * hxb[i, j]
        eb[i, j+1] -= d
        eb[i, j] += d
    end
end
# The same reverse as gather updates, written with region loops (no test in a loop body): the
# sensitivity of each field is computed once per step from its neighbours.
function reverse_gather!(eb, hxb, hyb, ca, cb, db)
    # E update reversed: hy[i,j] is read by the cells (i,j) and (i+1,j), hx[i,j] by (i,j) and (i,j+1),
    # of the rows j >= 2 and columns i >= 2 that the update writes.
    @inbounds for j in 2:NY
        hyb[1, j] -= cb[2, j] * eb[2, j]
        for i in 2:NX-1
            hyb[i, j] += cb[i, j] * eb[i, j] - cb[i+1, j] * eb[i+1, j]
        end
        hyb[NX, j] += cb[NX, j] * eb[NX, j]
    end
    @inbounds for i in 2:NX
        hxb[i, 1] += cb[i, 2] * eb[i, 2]
    end
    @inbounds for j in 2:NY-1, i in 2:NX
        hxb[i, j] += cb[i, j+1] * eb[i, j+1] - cb[i, j] * eb[i, j]
    end
    @inbounds for i in 2:NX
        hxb[i, NY] -= cb[i, NY] * eb[i, NY]
    end
    @inbounds for j in 2:NY, i in 2:NX
        eb[i, j] *= ca[i, j]
    end
    # H updates reversed: ez[i,j] is read by hy[i-1,j] (+) and hy[i,j] (-) for 1 <= i <= NX-1,
    # and by hx[i,j-1] (-) and hx[i,j] (+) for 1 <= j <= NY-1.
    @inbounds for j in 1:NY
        eb[1, j] -= db * hyb[1, j]
        for i in 2:NX-1
            eb[i, j] += db * (hyb[i-1, j] - hyb[i, j])
        end
        eb[NX, j] += db * hyb[NX-1, j]
    end
    @inbounds for i in 1:NX
        eb[i, 1] += db * hxb[i, 1]
    end
    @inbounds for j in 2:NY-1, i in 1:NX
        eb[i, j] += db * (hxb[i, j] - hxb[i, j-1])
    end
    @inbounds for i in 1:NX
        eb[i, NY] -= db * hxb[i, NY-1]
    end
end

run_steps(f!, a...) = (for _ in 1:NT; f!(a...); end)

function scatter_report(path, reps)
    processor = bind_processor()
    rng = Xoshiro(3)
    ca, cb, db = 0.9 .+ 0.1 .* rand(rng, NX, NY), 0.3 .* rand(rng, NX, NY), 0.25
    fields() = (randn(rng, NX, NY), randn(rng, NX, NY), randn(rng, NX, NY))
    g = zeros(NX)
    # The two reverse forms give the same sensitivities, and they are the transpose of the step.
    e1, x1, y1 = fields(); e2, x2, y2 = copy(e1), copy(x1), copy(y1)
    for _ in 1:5
        reverse_scatter!(e1, x1, y1, ca, cb, db, g); reverse_gather!(e2, x2, y2, ca, cb, db)
    end
    same = maximum(norm(a - b) / norm(b) for (a, b) in ((e1, e2), (x1, x2), (y1, y2)))
    same < 1e-14 || error("the scatter and gather reverses differ by $same")
    u, v = fields(), fields()
    fu = map(copy, u); forward!(fu..., ca, cb, db)
    rv = map(copy, v); reverse_scatter!(rv..., ca, cb, db, g)
    lhs, rhs = sum(dot.(fu, v)), sum(dot.(u, rv))
    transpose = abs(lhs - rhs) / abs(lhs)
    transpose < 1e-14 || error("the scatter reverse is not the transpose of the step ($transpose)")
    ez, hx, hy = fields(); eb, hxb, hyb = fields()
    runs = (forward = () -> run_steps(forward!, ez, hx, hy, ca, cb, db),
            scatter = () -> run_steps(reverse_scatter!, eb, hxb, hyb, ca, cb, db, g),
            gather = () -> run_steps(reverse_gather!, eb, hxb, hyb, ca, cb, db))
    reset() = foreach(a -> fill!(a, 0.0), (ez, hx, hy, eb, hxb, hyb))
    for _ in 1:2, f in runs
        f()
    end
    seconds = Dict(k => Float64[] for k in keys(runs))
    load = Dict(k => 0.0 for k in keys(runs))
    for _ in 1:reps, k in keys(runs)
        reset()
        run, other = timed_quietly(runs[k])
        push!(seconds[k], run.time)
        load[k] = max(load[k], other)
    end
    fastest, middle = minimum(seconds[:forward]), median(seconds[:forward])
    bound = isnothing(processor) ? "" : " bound to logical processor $processor"
    open(path, "w") do io
        println(io, "# One process with one computing thread$bound; $(provenance(threads=false)), $(Sys.KERNEL). ",
                "The two reverse forms agree to $(round(same; sigdigits=2)); the scatter is the transpose of the step to $(round(transpose; sigdigits=2)).")
        println(io, "# Ratios refer to the forward step (fastest against fastest, median against median); every repetition times the three forms in turn, ",
                "and paired_over_forward is the median over the repetitions of the ratio to the forward step of the same repetition. other_load_processors is the ",
                "largest number of processors that the rest of the machine kept busy during a timed run.")
        println(io, "form,nx,ny,nt,stores_per_cell,repetitions,minimum_seconds,median_seconds,minimum_over_forward,median_over_forward,other_load_processors,paired_over_forward")
        for k in keys(runs)
            t = seconds[k]
            println(io, join((k, NX, NY, NT, STORES[k], length(t), minimum(t), median(t), minimum(t) / fastest,
                              median(t) / middle, round(load[k]; digits=2), median(t ./ seconds[:forward])), ','))
        end
    end
    return path
end

if abspath(PROGRAM_FILE) == @__FILE__
    scatter_report(get(ARGS, 1, "scatter_primary.csv"), parse(Int, get(ARGS, 2, "9")))
end
