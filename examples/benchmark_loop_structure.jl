# Cost of one gradient of the 2D Maxwell–Debye–CPML time loop for one shot:
# time and peak memory of the hand-derived adjoint and of the reverse-mode
# gradient with three forms of the time step and two reverse sweeps.
#   julia --project=. examples/benchmark_loop_structure.jl primary loops.csv 3
# Scales: medium (80 x 64 cells), primary (200 x 170) and fine, the primary
# model on cells of a quarter of the size (800 x 680), whose arrays no longer
# fit in the processor cache.
# The package advances each field over rectangular regions, so no loop body
# tests where a cell lies (`regions`). `cell_test_step!` applies the same
# arithmetic in one loop per field and decides the CPML strip at every cell
# (`cell_tests`). For both, Enzyme differentiates the step with the
# coefficients of every cell. `window` is the gradient of the package,
# `checkpointed_gradient`: Enzyme differentiates the step of `ad_step.jl`,
# which records three values per cell of the bounding box of the inverted
# cells and step and stores nothing else. All three steps produce identical
# fields. The record and restart columns are counts of the method, not
# measurements: record_bytes is the explicit record of `window` (0 for the
# other two, whose record Enzyme keeps outside the Julia heap and which only
# the memory columns show), restart_states the stored block boundaries and
# replayed_steps the forward steps computed twice. Each row is measured in a fresh process with one
# computing thread. The process compiles on a small grid, so the rise of its
# resident memory during the first full gradient is the memory of that
# gradient (see peak_memory.jl). Every process also times the forward solve of
# its loop structure and the hand-derived adjoint, in alternation with the
# measured call, and the two time ratios of a row refer to these. Other work
# on the machine can only lengthen a call, most of all the reverse-mode
# gradient, whose record does not fit in the processor cache; the fastest of
# the repetitions of every call is therefore written next to the median, and
# every row gives the processors that the rest of the machine kept busy during
# its timed calls (other_load_processors; GPR_BENCH_MAX_OTHER_LOAD=<x> repeats
# a timed call with more than x, see peak_memory.jl). With GPR_BENCH_CPUS=<n> the
# computing thread is bound to logical processor n.
using GPRADFWI, Enzyme, LinearAlgebra, Serialization, Statistics
include(joinpath(@__DIR__, "peak_memory.jl"))
include(joinpath(@__DIR__, "provenance.jl"))

module LoopPrimary
include("full_domain_problem.jl")
end
module LoopMedium
include("revision_reduced_common.jl")
end

@inline function _strip_h(h, delta, scale, kappa, b, c, memory, i, j)
    @inbounds begin
        base = h + (scale / kappa) * delta
        value = b * memory[i, j] + c * delta
        memory[i, j] = value
        return base + scale * value
    end
end

@inline function _strip_e(b, c, memory, i, j, d)
    @inbounds begin
        value = b * memory[i, j] + c * d
        memory[i, j] = value
        return value
    end
end

function cell_test_step!(state, dc, cp, config, source_value, polarization=dc)
    nx, ny, dx, dy, dt = config.nx, config.ny, config.dx, config.dy, config.dt
    ax, ay = dt / (GPRADFWI.mu0 * dx), dt / (GPRADFWI.mu0 * dy)
    Ez, Hx, Hy, Pz = state.Ez, state.Hx, state.Hy, state.Pz
    p = size(state.psi_ezx_x1, 1)
    @inbounds for j in 1:(ny-1), i in 1:nx
        delta = Ez[i, j+1] - Ez[i, j]
        if j <= p
            Hx[i, j] = _strip_h(Hx[i, j], delta, -ay, cp.kappa_hy[j], cp.bh_y[j], cp.ch_y[j],
                                state.psi_hxy_y1, i, j)
        elseif j >= ny - p
            Hx[i, j] = _strip_h(Hx[i, j], delta, -ay, cp.kappa_hy[j], cp.bh_y[j], cp.ch_y[j],
                                state.psi_hxy_y2, i, j - (ny - p - 1))
        else
            Hx[i, j] += -ay * delta
        end
    end
    @inbounds for j in 1:ny, i in 1:(nx-1)
        delta = Ez[i+1, j] - Ez[i, j]
        if i <= p
            Hy[i, j] = _strip_h(Hy[i, j], delta, ax, cp.kappa_hx[i], cp.bh_x[i], cp.ch_x[i],
                                state.psi_hyx_x1, i, j)
        elseif i >= nx - p
            Hy[i, j] = _strip_h(Hy[i, j], delta, ax, cp.kappa_hx[i], cp.bh_x[i], cp.ch_x[i],
                                state.psi_hyx_x2, i - (nx - p - 1), j)
        else
            Hy[i, j] += ax * delta
        end
    end
    @inbounds for j in 2:(ny-1), i in 2:(nx-1)
        dHy = Hy[i, j] - Hy[i-1, j]
        dHx = Hx[i, j] - Hx[i, j-1]
        xlow, xhigh = i <= p, i >= nx - p + 1
        ylow, yhigh = j <= p, j >= ny - p + 1
        # Inverse effective spacings, as in the region loops of the package.
        rx = xlow || xhigh ? inv(cp.kappa_ex[i] * dx) : inv(dx)
        ry = ylow || yhigh ? inv(cp.kappa_ey[j] * dy) : inv(dy)
        curl = dHy * rx - dHx * ry
        correction = 0.0
        if xlow
            correction += _strip_e(cp.be_x[i], cp.ce_x[i], state.psi_ezx_x1, i, j, dHy) * inv(dx)
        elseif xhigh
            correction += _strip_e(cp.be_x[i], cp.ce_x[i], state.psi_ezx_x2, i - (nx - p), j, dHy) * inv(dx)
        end
        if ylow
            correction -= _strip_e(cp.be_y[j], cp.ce_y[j], state.psi_ezy_y1, i, j, dHx) * inv(dy)
        elseif yhigh
            correction -= _strip_e(cp.be_y[j], cp.ce_y[j], state.psi_ezy_y2, i, j - (ny - p), dHx) * inv(dy)
        end
        GPRADFWI._debye_cell!(Ez, Pz, dc, polarization, i, j, curl + correction)
    end
    GPRADFWI._inject_source_debye!(Ez, Pz, dc, config.source.ix, config.source.iy,
                                   source_value, (dx, dy), polarization)
    return nothing
end

function loop_problem(scale, steps=nothing)
    scale in ("medium", "primary", "fine") || throw(ArgumentError("scale must be medium, primary or fine"))
    module_ = scale == "medium" ? LoopMedium : LoopPrimary
    ctx = scale == "medium" ? module_.build_reduced_multisource_context() :
          module_.build_full_domain_context()
    e, d, t, s = module_.build_initial_model(ctx)
    shot = cld(length(ctx.configs), 2)
    cfg, obs, wave = ctx.configs[shot], ctx.obs_datas_clean[shot], ctx.src_waveforms[shot]
    p = (; cfg, obs, wave, e, d, t, s, mask=ctx.param_mask, x=e[ctx.param_mask])
    return scale == "fine" ? refined_problem(p, 4) : p
end

# The model of `p` with every cell divided into k x k cells, for the same
# section, CPML thickness and record length. The observed traces are zero, so
# the residual is the simulated field; the cost of a gradient does not depend
# on them.
function refined_problem(p, k)
    c = p.cfg
    refine(a) = repeat(a; inner=(k, k))
    cfg = create_config(nx=k * c.nx, ny=k * c.ny, dx=c.dx / k, fc=c.source.fc, npml=k * c.cpml.npml,
                        src_ix=k * c.source.ix, src_iy=k * c.source.iy, rx_iy=k * first(c.rx_iy),
                        rx_ix_list=k .* c.rx_ix, nt=k * c.nt)
    e, mask = refine(p.e), refine(p.mask)
    return (; cfg, obs=zeros(cfg.nt, length(cfg.rx_ix)), wave=create_source(cfg), e, d=refine(p.d), t=refine(p.t),
            s=refine(p.s), mask, x=e[mask])
end

# All three controls invert permittivity alone. The fixed conductivity
# is read-only, and only selected cells enter the material pullback.
loop_material_maps(p) = GPRADFWI._unpack_material_maps(p.x, p.e, p.s, p.mask, :eps_inf; borrow_fixed=true)

function loop_material_gradient(p, dmaterial)
    G = GPRADFWI
    (e,d,t,s), active, bars = G._pullback_inputs(p.mask, (p.e,p.d,p.t,p.s), dmaterial)
    gradient = zeros(length(p.x))
    Enzyme.autodiff(Enzyme.Reverse, G._material_pairing, Enzyme.Active,
                    Enzyme.Duplicated(p.x, gradient), Enzyme.Const(e), Enzyme.Const(d),
                    Enzyme.Const(t), Enzyme.Const(s), Enzyme.Const(active),
                    Enzyme.Const(:eps_inf), Enzyme.Const(p.cfg.dt), Enzyme.Const(bars))
    return gradient
end

# The block-checkpointed reverse sweep of the package with a chosen step.
function gradient_with(step!, p, block_size)
    G = GPRADFWI
    G._validate_objective_inputs(p.x, p.cfg, p.obs, p.wave, p.e, p.d, p.t, p.s, p.mask, :eps_inf)
    schedule = checkpoint_schedule(p.cfg; block_size)
    eps_inf, sigma = loop_material_maps(p)
    dc = G._forward_coefficients(p.cfg, eps_inf, p.d, p.t, sigma)
    material, polarization = (; dc.ca, dc.cb, dc.cp), (; dc.c1, dc.c2)
    state, profiles = G._wave_workspace(p.cfg)
    reverse = G._checkpoint_blocks(step!, state, material, polarization, profiles, p.cfg,
                                   p.wave, p.obs, schedule)
    gradient = loop_material_gradient(p, reverse.dmaterial)
    return (; reverse.misfit, gradient)
end

# Time each method and its reference with the native 2D field arithmetic.
function forward_with(step!, p)
    G = GPRADFWI
    eps_inf, sigma = loop_material_maps(p)
    G._validate_forward_inputs(p.cfg, eps_inf, p.d, p.t, sigma, p.wave)
    dc = G._forward_coefficients(p.cfg, eps_inf, p.d, p.t, sigma)
    state, profiles = G._wave_workspace(p.cfg)
    # The package step visits the CPML strips as `run_forward!` does, the
    # layout of the forward stages of the gradients; the cell-branch step of
    # this file takes no layout.
    layout = G._native_layout(step!)
    traces = G._field_mode_2d(p.cfg.dt) do
        # Time a complete shot including the receiver gathers, as in run_forward!.
        record = Matrix{Float64}(undef, p.cfg.nt, length(p.cfg.rx_ix))
        @inbounds for n in 1:p.cfg.nt
            step!(state, dc, profiles, p.cfg, p.wave[n], dc, layout...)
            for r in eachindex(p.cfg.rx_ix)
                record[n,r] = state.Ez[p.cfg.rx_ix[r],p.cfg.rx_iy[r]]
            end
        end
        G._checked_wavefield(record)
    end
    return (; state..., traces)
end

# A problem of the same types on the smallest grid that holds the CPML.
function compile_problem(p)
    npml = p.cfg.cpml.npml
    n, steps = 2 * npml + 12, 12
    cfg = create_config(nx=n, ny=n, dx=p.cfg.dx, npml=npml, fc=p.cfg.source.fc, src_ix=n ÷ 2,
                        src_iy=npml + 3, rx_iy=npml + 3, rx_ix_list=[n ÷ 2 - 2, n ÷ 2 + 2], nt=steps)
    constant(a) = fill!(similar(a, n, n), first(a))
    mask = fill!(similar(p.mask, n, n), false)
    mask[(n÷2-2):(n÷2+2), (n÷2-2):(n÷2+2)] .= true
    e = constant(p.e)
    return (; cfg, obs=fill!(similar(p.obs, steps, 2), 0), wave=p.wave[1:steps], e, d=constant(p.d),
            t=constant(p.t), s=constant(p.s), mask, x=e[mask])
end

# Warm the sampler and its callback on the small problem too. Compiling the
# sampling task during the first full solve adds unrelated resident pages.
function first_loop_sample(work::F, small, full, sample::S=with_peak_memory) where {F,S}
    measure(q) = sample(() -> work(q))
    measure(small)
    GC.gc()
    first_call = @timed measure(full)
    first_call.compile_time < 0.1 ||
        error("the first full call compiled for $(first_call.compile_time) s, so its memory is not that of the method")
    return first_call.value
end

# mode: forward, hand (hand-derived adjoint) or ad (reverse mode with blocks
# of `block` steps; block = nt is a single reverse sweep).
function loop_worker(scale, loops, mode, block, reps, path)
    processor = bind_processor()
    p = loop_problem(scale)
    window = loops == "window"
    step! = loops == "cell_tests" ? cell_test_step! : GPRADFWI._wave_step!
    nt = p.cfg.nt
    # "auto" is the default block length of each method.
    span(q) = block == "nt" ? q.cfg.nt : block != "auto" ? min(parse(Int, block), q.cfg.nt) :
              window ? checkpoint_schedule(q.cfg, q.mask).block_size : GPRADFWI._default_block_size(q.cfg.nt)
    forward(q) = forward_with(step!, q)
    hand(q) = hand_adjoint_gradient(q.x, q.cfg, q.obs, q.wave, q.e, q.d, q.t, q.s, q.mask; return_value=true)
    package(q) = checkpointed_gradient(q.x, q.cfg, q.obs, q.wave, q.e, q.d, q.t, q.s, q.mask; block_size=span(q))
    work(q) = mode == "forward" ? forward(q) : mode == "hand" ? hand(q) :
              window ? package(q) : gradient_with(step!, q, span(q))
    # Compile on a small grid with the same types, so that the memory it leaves
    # resident is negligible against the gradient measured next.
    small = compile_problem(p)
    work(small)
    for f in (forward, hand), _ in 1:2
        f(small)
    end
    first_result, peak_rise = first_loop_sample(work, small, p)
    forward_seconds, hand_seconds = Float64[], Float64[]
    # With a load limit, each timed call waits for a quiet machine and repeats if disturbed.
    # Only the final fields or gradient enter the comparison. Release earlier
    # results before the next repetition's collection.
    last_result = Ref{typeof(first_result)}()
    rows = map(1:reps) do i
        reference, forward_load = timed_quietly(() -> forward(p))
        push!(forward_seconds, reference.time)
        reference, hand_load = timed_quietly(() -> hand(p))
        push!(hand_seconds, reference.time)
        trial, load = timed_quietly() do
            before = Base.gc_num()
            value = work(p)
            (; value, counted=Base.GC_Diff(Base.gc_num(), before))
        end
        i == reps && (last_result[] = trial.value.value)
        (; seconds=trial.time, bytes=trial.bytes, collector=trial.gctime,
           large_arrays=trial.value.counted.bigalloc, other_load=max(forward_load, hand_load, load))
    end
    # The largest load of the rest of the machine during a timed call of this row.
    other_load = maximum(r.other_load for r in rows)
    result = last_result[]
    schedule = mode != "ad" ? nothing : window ? checkpoint_schedule(p.cfg, p.mask; block_size=span(p)) :
               checkpoint_schedule(p.cfg; block_size=span(p))
    state_bytes = sum(sizeof, first(GPRADFWI._wave_workspace(p.cfg)))
    serialize(path, (; seconds=[r.seconds for r in rows], forward_seconds, hand_seconds, processor, other_load,
                     bytes=[r.bytes for r in rows],
                     collector=[r.collector for r in rows], large_arrays=[r.large_arrays for r in rows],
                     fields=mode == "forward" ? (result.Ez, result.Hx, result.Hy, result.Pz) : nothing,
                     gradient=mode == "forward" ? nothing : result.gradient,
                     misfit=mode == "forward" ? nothing : result.misfit,
                     nx=p.cfg.nx, ny=p.cfg.ny, nt, parameters=length(p.x),
                     block=mode == "ad" ? span(p) : 0,
                     restart_states=mode == "ad" ? schedule.checkpoints : 0, state_bytes,
                     replayed_steps=mode == "ad" ? schedule.replayed_steps : 0,
                     record_bytes=window && mode == "ad" ? schedule.record_bytes : 0,
                     peak_rise, rss=Int(Sys.maxrss())))
end

# `collector_seconds` is the time in the garbage collector within `median_seconds`, and
# `large_arrays_per_step` the number of large arrays taken from the Julia heap per time step.
const LOOP_HEADER = "scale,loops,mode,nx,ny,nt,parameters,repetitions,block_size,restart_states,state_bytes," *
                    "replayed_steps,record_bytes,median_seconds," *
                    "minimum_seconds,time_over_own_forward,time_over_hand_adjoint,collector_seconds," *
                    "julia_allocated_bytes,large_arrays_per_step,peak_memory_rise_bytes,process_high_water_bytes," *
                    "gradient_relative_l2,own_forward_seconds,hand_adjoint_seconds," *
                    "own_forward_minimum_seconds,hand_adjoint_minimum_seconds,other_load_processors," *
                    "paired_over_forward,paired_over_hand"

"Measure the cases `(loops, mode, block)` in fresh processes and write one row for each."
function loop_report(scale, path, reps, cases)
    project = dirname(Base.active_project())
    mktempdir() do tmp
        function measure(loops, mode, block)
            raw = joinpath(tmp, "$(loops)_$(mode)_$(block)")
            worker = `$(Base.julia_cmd()) --startup-file=no --project=$project --threads=1,1 $(@__FILE__) --worker $scale $loops $mode $block $reps $raw`
            # The worker waits before timed calls only with GPR_BENCH_MAX_OTHER_LOAD set.
            run(setenv(worker, processor_environment()))
            return deserialize(raw)
        end
        # The forward solve of `window` is that of `regions` (the package step).
        forward = Dict(loops => measure(loops, "forward", "nt") for loops in unique(first.(cases)) if loops != "window")
        identical = ""
        if haskey(forward, "cell_tests") && haskey(forward, "regions")
            forward["cell_tests"].fields == forward["regions"].fields || error("the two loop structures produce different fields")
            identical = " The final fields of the two loop structures are bitwise identical."
        end
        hand = measure("regions", "hand", "nt")
        bound = isnothing(hand.processor) ? "" : " bound to logical processor $(hand.processor)"
        open(path, "w") do io
            println(io, "# One shot per row, fresh processes with one computing thread$bound; ",
                    "$(provenance(threads=false)), $(Sys.KERNEL).", identical)
            println(io, "# The two time ratios of a row are ratios of medians and refer to the forward solve and the hand-derived adjoint timed in the process of the row; ",
                    "the minimum columns give the fastest repetition of the row and of these two references. ",
                    "Every repetition times the forward solve, the hand-derived adjoint and the row in turn; paired_over_forward and ",
                    "paired_over_hand are the medians over the repetitions of the ratio of the row to each reference of the same repetition. ",
                    "other_load_processors is the largest number of processors that the rest of the machine kept busy during a timed call of the row.")
            println(io, LOOP_HEADER)
            function line(loops, mode, out)
                own, t_hand = median(out.forward_seconds), median(out.hand_seconds)
                difference = isnothing(out.gradient) ? NaN : norm(out.gradient - hand.gradient) / norm(hand.gradient)
                # A row without a gradient writes NaN; a gradient must match the hand adjoint
                # (a NaN in it fails the comparison).
                isnothing(out.gradient) || difference < 1e-10 || error("gradient of $loops $mode differs from the hand adjoint")
                println(io, join((scale, loops, mode, out.nx, out.ny, out.nt, out.parameters, length(out.seconds), out.block, out.restart_states,
                                  out.state_bytes, out.replayed_steps, out.record_bytes, median(out.seconds), minimum(out.seconds), median(out.seconds) / own,
                                  median(out.seconds) / t_hand, median(out.collector), round(Int,median(out.bytes)),
                                  median(out.large_arrays) / out.nt, out.peak_rise, out.rss, difference, own, t_hand,
                                  minimum(out.forward_seconds), minimum(out.hand_seconds), round(out.other_load; digits=2),
                                  median(out.seconds ./ out.forward_seconds), median(out.seconds ./ out.hand_seconds)), ','))
                flush(io)
            end
            foreach(loops -> line(loops, "forward", forward[loops]), sort(collect(keys(forward)); rev=true))
            line("regions", "hand", hand)
            for (loops, mode, block) in cases
                line(loops, mode, measure(loops, mode, block))
            end
        end
    end
    return path
end

if abspath(PROGRAM_FILE) == @__FILE__
    if !isempty(ARGS) && first(ARGS) == "--worker"
        loop_worker(ARGS[2], ARGS[3], ARGS[4], ARGS[5], parse(Int, ARGS[6]), ARGS[7])
    else
        scale = get(ARGS, 1, "medium")
        # A single sweep and the cell-test loops are too large on the fine grid.
        cases = scale == "fine" ? [("window", "ad", "auto"), ("regions", "ad", "auto")] :
                [(loops, "ad", block) for loops in ("window", "regions", "cell_tests") for block in ("auto", "nt")]
        loop_report(scale, get(ARGS, 2, "loop_structure_$scale.csv"), parse(Int, get(ARGS, 3, "3")), cases)
    end
end
