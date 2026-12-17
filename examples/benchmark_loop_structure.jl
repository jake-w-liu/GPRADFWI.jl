# Work of one gradient of the 2D Maxwell–Debye–CPML time loop for one shot: the instructions that
# the hand-derived adjoint and the reverse-mode gradient execute, with three forms of the time step and
# two reverse sweeps, counted with block calibration (instruction_count.jl), and the bytes that each allocates.
#   julia --project=. examples/benchmark_loop_structure.jl primary loops.csv
# Scales: medium (80 x 64 cells), primary (200 x 170) and fine, the primary
# model on cells of a quarter of the size (800 x 680).
# The package advances each field over rectangular regions, so no loop body
# tests where a cell lies (`regions`). `cell_test_step!` applies the same
# arithmetic in one loop per field and decides the CPML strip at every cell
# (`cell_tests`). For both, Enzyme differentiates the step with the
# coefficients of every cell. `window` is the gradient of the package,
# `checkpointed_gradient`: Enzyme differentiates the step of `ad_step.jl`,
# which records three values per cell of the bounding box of the inverted
# cells and step and stores nothing else. All three steps produce identical
# fields. The record and restart columns are counts of the method:
# record_bytes is the explicit record of `window` (0 for the other two, whose
# record Enzyme keeps itself; exp_enzyme_record.jl measures it),
# restart_states the stored block boundaries and replayed_steps the forward
# steps computed twice. Each row is counted in a fresh process with one thread,
# after a first call of the same work; instructions_over_forward divides by the
# forward solve of the same loop structure and instructions_over_hand by the
# hand-derived adjoint. For blocks of at least two steps in a reverse sweep,
# the count is estimated as an affine function of the block length, a + b * B, which the
# process counts on blocks of 2 and 4 steps first and checks on 3 (calibrate_blocks! in
# instruction_count.jl). The single sweep of `window` requested as nt is
# counted in full, which checks this prediction at 1,028 steps; with
# GPR_COUNT_PREDICT=0 every row is counted in full. A second fresh process measures the memory of the same
# call (memory_count.jl): allocated_bytes are the bytes allocated in one call,
# Enzyme's records included, and held_bytes the memory that the call holds.
# With GPR_COUNT_REPEATS=2 every row is counted twice. GPR_COUNT_JOBS sets how
# many rows are counted side by side.
using GPRADFWI, Enzyme, LinearAlgebra, Serialization, Statistics
include(joinpath(@__DIR__, "provenance.jl"))
include(joinpath(@__DIR__, "instruction_count.jl"))
using .InstructionCount
include(joinpath(@__DIR__, "memory_count.jl"))
using .MemoryCount

module LoopPrimary
include("full_domain_problem.jl")
end
module LoopMedium
include("reduced_problem.jl")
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

# The forward loop below marks each step for a process that counts executed instructions
# (GPRADFWI._count_point; examples/instruction_count.jl).
const POINT_LOOP_FORWARD_2D = 25

# The forward solve of a loop structure with the native 2D field arithmetic.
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
        # A complete shot including the receiver gathers, as in run_forward!.
        record = Matrix{Float64}(undef, p.cfg.nt, length(p.cfg.rx_ix))
        @inbounds for n in 1:p.cfg.nt
            G._count_point(POINT_LOOP_FORWARD_2D, 1, 0)
            step!(state, dc, profiles, p.cfg, p.wave[n], dc, layout...)
            for r in eachindex(p.cfg.rx_ix)
                record[n,r] = state.Ez[p.cfg.rx_ix[r],p.cfg.rx_iy[r]]
            end
            G._count_point(POINT_LOOP_FORWARD_2D, 1, 1)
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

# mode: forward, hand (hand-derived adjoint) or ad (reverse mode with blocks
# of `block` steps; block = nt is a single reverse sweep).
# The first `steps` steps of a problem, on which the blocks of its gradients are calibrated: a block executes
# the same instructions for every record length on the same grid, whereas blocks of 2 steps over the whole
# record of the fine grid would store 2,056 states (about 37 GB).
const CALIBRATION_STEPS = 12
function short_problem(p, steps=CALIBRATION_STEPS)
    c = p.cfg
    cfg = GPRADFWI.FDTDConfig(c.nx, c.ny, c.dx, c.dy, c.dt, steps, c.cpml, c.source, c.rx_ix, c.rx_iy)
    return (; p..., cfg, obs=p.obs[1:steps, :], wave=p.wave[1:steps])
end

function loop_worker(scale, loops, mode, block, measure, path)
    measure in ("instructions", "memory") || throw(ArgumentError("measure instructions or memory"))
    # Enzyme's records of numbers are counted only in the memory process, before any gradient is compiled.
    measure == "memory" ? count_records!() : load_counter(; hook=GPRADFWI._COUNT_POINT, point=GPRADFWI._count_point)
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
    # Compile on a small grid with the same types; the measurement then calls the full work once more first.
    work(compile_problem(p))
    if measure == "memory"
        memory = held_memory(() -> work(p); hook=GPRADFWI._COUNT_POINT,
                             transient=(GPRADFWI._POINT_AD_BLOCK_2D, GPRADFWI._POINT_NATIVE_BLOCK_2D))
        serialize(path, (; held=memory.held, allocated=memory.allocated))
        return
    end
    calibration = nothing
    if mode == "ad" && !(window && block == "nt") && get(ENV, "GPR_COUNT_PREDICT", "1") != "0"
        kind = window ? GPRADFWI._POINT_AD_BLOCK_2D : GPRADFWI._POINT_NATIVE_BLOCK_2D
        with_blocks(q, L) = window ? checkpointed_gradient(q.x, q.cfg, q.obs, q.wave, q.e, q.d, q.t, q.s, q.mask; block_size=L) :
                            gradient_with(step!, q, L)
        short = short_problem(p)
        calibration = calibrate_blocks!(L -> with_blocks(short, L), kind)
    end
    repeats = parse(Int, get(ENV, "GPR_COUNT_REPEATS", "1"))
    repeats in (1, 2) || throw(ArgumentError("GPR_COUNT_REPEATS must be 1 or 2"))
    count = repeats == 2 ? counted_twice(() -> work(p)) : (; counted(() -> work(p))..., difference=NaN)
    result = count.value
    schedule = mode != "ad" ? nothing : window ? checkpoint_schedule(p.cfg, p.mask; block_size=span(p)) :
               checkpoint_schedule(p.cfg; block_size=span(p))
    state_bytes = sum(sizeof, first(GPRADFWI._wave_workspace(p.cfg)))
    predicted = sum(q -> q.state === :predicted ? q.skipped : 0, count.parts; init=0)
    serialize(path, (; count.instructions, count.difference, count.parts,
                     block_intercept=isnothing(calibration) ? NaN : calibration.intercept,
                     block_slope=isnothing(calibration) ? NaN : calibration.slope, predicted_blocks=predicted,
                     fields=mode == "forward" ? (result.Ez, result.Hx, result.Hy, result.Pz) : nothing,
                     gradient=mode == "forward" ? nothing : result.gradient,
                     misfit=mode == "forward" ? nothing : result.misfit,
                     nx=p.cfg.nx, ny=p.cfg.ny, nt, parameters=length(p.x),
                     block=mode == "ad" ? span(p) : 0,
                     restart_states=mode == "ad" ? schedule.checkpoints : 0, state_bytes,
                     replayed_steps=mode == "ad" ? schedule.replayed_steps : 0,
                     record_bytes=window && mode == "ad" ? schedule.record_bytes : 0))
end

const LOOP_HEADER = "scale,loops,mode,nx,ny,nt,parameters,block_size,restart_states,state_bytes,replayed_steps," *
                    "record_bytes,instructions,instructions_over_forward,instructions_over_hand,repeat_difference," *
                    "block_intercept,block_slope,predicted_blocks,held_bytes,allocated_bytes,gradient_relative_l2"

"Processes that count side by side (GPR_COUNT_JOBS, default 4); a count does not depend on the load."
count_jobs() = something(tryparse(Int, get(ENV, "GPR_COUNT_JOBS", "4")), 0) >= 1 ?
               parse(Int, get(ENV, "GPR_COUNT_JOBS", "4")) : throw(ArgumentError("GPR_COUNT_JOBS must be a positive integer"))

"Count the cases `(loops, mode, block)` in fresh processes and write one row for each."
function loop_report(scale, path, cases)
    project = dirname(Base.active_project())
    jobs = count_jobs()
    mktempdir() do tmp
        # The instructions and the memory of a row, each from a fresh process.
        function measure(loops, mode, block)
            raw = joinpath(tmp, "$(loops)_$(mode)_$(block)")
            for kind in ("instructions", "memory")
                run(`$(Base.julia_cmd()) --startup-file=no --project=$project --threads=1,0 $(@__FILE__) --worker $scale $loops $mode $block $kind $(raw)_$kind`)
            end
            return (; deserialize(raw * "_instructions")..., deserialize(raw * "_memory")...)
        end
        # Every row, the references included, in `jobs` processes at a time. The forward solve of
        # `window` is that of `regions` (the package step).
        forwards = [(loops, "forward", "nt") for loops in unique(c[1] == "window" ? "regions" : c[1] for c in cases)]
        todo = unique(vcat(forwards, [("regions", "hand", "nt")], cases))
        done = Dict(zip(todo, asyncmap(c -> measure(c...), todo; ntasks=jobs)))
        forward = Dict(c[1] => done[c] for c in forwards)
        identical = ""
        if haskey(forward, "cell_tests") && haskey(forward, "regions")
            forward["cell_tests"].fields == forward["regions"].fields || error("the two loop structures produce different fields")
            identical = " The final fields of the two loop structures are bitwise identical."
        end
        hand = done[("regions", "hand", "nt")]
        open(path, "w") do io
            println(io, "# One shot per row, counted in a fresh process with one thread; $(provenance(threads=false)), $(Sys.KERNEL).", identical)
            println(io, "# instructions are those of one call (instruction_count.jl); instructions_over_forward divides them by the forward ",
                    "solve of the same loop structure and instructions_over_hand by the hand-derived adjoint. repeat_difference is the ",
                    "relative difference of two counts (NaN when counted once). predicted_blocks is the number of blocks whose count ",
                    "block_intercept + block_slope * B came from blocks of 2 and 4 steps on the first 12 steps of the record ",
                    "(calibrate_blocks!, checked on 3). held_bytes is the memory ",
                    "that the call holds and allocated_bytes the bytes that it allocates, Enzyme's records included (memory_count.jl).")
            println(io, LOOP_HEADER)
            function line(loops, mode, out)
                own = forward[loops == "window" ? "regions" : loops].instructions
                difference = isnothing(out.gradient) ? NaN : norm(out.gradient - hand.gradient) / norm(hand.gradient)
                # A row without a gradient writes NaN; a gradient must match the hand adjoint
                # (a NaN in it fails the comparison).
                isnothing(out.gradient) || difference < 1e-10 || error("gradient of $loops $mode differs from the hand adjoint")
                println(io, join((scale, loops, mode, out.nx, out.ny, out.nt, out.parameters, out.block, out.restart_states,
                                  out.state_bytes, out.replayed_steps, out.record_bytes, out.instructions, out.instructions / own,
                                  out.instructions / hand.instructions, out.difference, out.block_intercept, out.block_slope,
                                  out.predicted_blocks, out.held, out.allocated, difference), ','))
                flush(io)
            end
            foreach(loops -> line(loops, "forward", forward[loops]), sort(collect(keys(forward)); rev=true))
            line("regions", "hand", hand)
            for (loops, mode, block) in cases
                line(loops, mode, done[(loops, mode, block)])
            end
        end
    end
    return path
end

if abspath(PROGRAM_FILE) == @__FILE__
    if !isempty(ARGS) && first(ARGS) == "--worker"
        loop_worker(ARGS[2], ARGS[3], ARGS[4], ARGS[5], ARGS[6], ARGS[7])
    else
        scale = get(ARGS, 1, "medium")
        # A single sweep and the cell-test loops are too large on the fine grid.
        cases = scale == "fine" ? [("window", "ad", "auto"), ("regions", "ad", "auto")] :
                [(loops, "ad", block) for loops in ("window", "regions", "cell_tests") for block in ("auto", "nt")]
        loop_report(scale, get(ARGS, 2, "loop_structure_$scale.csv"), cases)
    end
end
