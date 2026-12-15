# The two passes of the single-sweep AD gradient and of the hand-derived adjoint,
# each against the forward solve timed in the same process.
#   julia +1.13.5 --threads=1,1 --project=. examples/benchmark_split.jl primary output.csv 7
# Replace primary with medium for the other grid.
# One process with one computing thread (bound as in peak_memory.jl). Every timed call
# records the processors that the rest of the machine kept busy during it, and the table
# gives the fastest and the median of the repetitions, which run in turn.
# Parts: `forward` is the forward solve of the package; `ad_step` the time step of the AD
# gradient run without differentiation, writing its record; `ad_forward` and `ad_reverse`
# the two passes of the single sweep of `checkpointed_gradient`, run by Enzyme in split
# mode on the same function and arguments; `hand_forward` and `hand_reverse` the forward
# solve that keeps the window history and the reverse sweep of `hand_adjoint_gradient`.
using GPRADFWI, Enzyme, LinearAlgebra, Serialization, Statistics
include(joinpath(@__DIR__, "benchmark_loop_structure.jl"))

const SPLIT_HEADER = "scale,part,nx,ny,nt,parameters,repetitions,minimum_seconds,median_seconds," *
                     "minimum_over_forward,median_over_forward,other_load_processors,paired_over_forward"

"The arguments of the single sweep of `_ad_sweep` for the problem `q` (one block of all steps)."
function split_arguments(q)
    G = GPRADFWI
    eps_inf, sigma = loop_material_maps(q)
    dc = G._forward_coefficients(q.cfg, eps_inf, q.d, q.t, sigma)
    material, polarization = (; dc.ca, dc.cb, dc.cp), (; dc.c1, dc.c2)
    state, profiles = G._wave_workspace(q.cfg)
    nx, nt = q.cfg.nx, q.cfg.nt
    window = G._ad_window(q.cfg, q.mask)
    record = G._reuse_record!(nothing, 6, G._ad_window_cells(window) * nt)
    rows = (; buffer=zeros(nx), work=zeros(nx))
    receivers = [(q.cfg.rx_iy[r] - 1) * nx + q.cfg.rx_ix[r] - 1 for r in eachindex(q.cfg.rx_ix)]
    # These shots use the ordinary seed branch of _ad_sweep. Reject drives
    # requiring its separate scale probe instead of timing a different sweep.
    maximum(abs,q.wave) <= 0x1p256 || throw(ArgumentError("split benchmark requires an ordinary drive"))
    return (; state, dstate=map(zero, state), material, dmaterial=map(zero, material), rows, drows=map(zero, rows),
              fixed=map(copy, material), polarization, prof=G._ad_profiles(q.cfg, profiles), window, record,
              receivers, parts=zeros(2), seed_scale=0x1p128, groups=G._collocated_receivers(q.cfg))
end

function enzyme_arguments(a, q)
    return (Enzyme.Duplicated(a.state, a.dstate), Enzyme.Duplicated(a.material, a.dmaterial),
            Enzyme.Duplicated(a.rows, a.drows), Enzyme.Const(a.fixed), Enzyme.Const(a.polarization),
            Enzyme.Const(a.prof), Enzyme.Const(q.cfg), Enzyme.Const(q.wave), Enzyme.Const(q.obs),
            Enzyme.Const(a.window), Enzyme.Const(a.record), Enzyme.Const(a.receivers),
            Enzyme.Const(1), Enzyme.Const(q.cfg.nt), Enzyme.Const(a.parts), Enzyme.Const(Val(:single)),
            Enzyme.Const(nothing), Enzyme.Const(a.seed_scale), Enzyme.Const(a.groups))
end

"Reset the arrays of one sweep: zero state and shadows, as `_ad_sweep` leaves them before its single block."
function reset!(a)
    foreach(x -> fill!(x, 0.0), (a.state..., a.dstate..., a.dmaterial..., a.drows...))
    return a
end

"The two passes of Enzyme's single sweep, with the arguments unchanged between them as in the combined sweep."
function split_thunks(a, q)
    args = enzyme_arguments(a, q)
    mode = Enzyme.ReverseSplitModified(Enzyme.ReverseSplitNoPrimal, Val(ntuple(_ -> false, length(args) + 1)))
    forward, reverse = Enzyme.autodiff_thunk(mode, Enzyme.Const{typeof(GPRADFWI._ad_block_loss!)}, Enzyme.Active,
                                             map(typeof, args)...)
    return forward, reverse, args
end

function timed_split_part(f, k)
    # The first reverse uses the timed forward. Each retry needs clean shadows and a new tape.
    on_retry = k === :ad_reverse ? f.ad_forward : nothing
    return timed_quietly(getproperty(f, k); on_retry)
end

# Match the per-step record layout of _ad_block_loss! without evaluating
# receiver residuals. The slot is a zero-based offset in each history array.
function split_steps!(a, q)
    G = GPRADFWI
    G._field_mode_2d(q.cfg.dt) do
        reset!(a)
        cells = G._ad_window_cells(a.window)
        for n in 1:q.cfg.nt
            G._ad_step!(a.state, a.material, a.fixed, a.polarization, a.prof, q.cfg, a.rows, a.window,
                        a.record, (n - 1) * cells, q.wave[n])
        end
    end
end

function split_hand_parts(q)
    G = GPRADFWI
    # Both methods start with prepared coefficients, state storage and
    # history arrays. As for the split AD pass, time resetting the state.
    runs, ncells = G._hand_cell_runs(q.mask)
    eps_inf, sigma = loop_material_maps(q)
    dc = G._forward_coefficients(q.cfg, eps_inf, q.d, q.t, sigma)
    workspace = G._wave_workspace(q.cfg)
    traces = Matrix{Float64}(undef,ncells,q.cfg.nt+1)
    hand = Ref{Any}(nothing)
    function hand_forward()
        foreach(x -> fill!(x,0.), first(workspace))
        hand[] = G._hand_record_shot(q.cfg, q.obs, q.wave, dc, runs, ncells, workspace, traces)
    end
    hand_reverse() = G._hand_shot_reverse(q.cfg, hand[], runs, ncells, :eps_inf)
    return (; hand_forward, hand_reverse)
end

function split_worker(scale, reps, path)
    processor = bind_processor()
    G = GPRADFWI
    p = loop_problem(scale)
    function parts(q)
        a = split_arguments(q)
        fwd, rev, args = split_thunks(a, q)
        tape = Ref{Any}(nothing)
        return (; a,
            forward = () -> forward_with(G._wave_step!, q),
            ad_step = () -> split_steps!(a, q),
            ad_forward = () -> G._field_mode_2d(q.cfg.dt) do
                reset!(a)
                tape[] = fwd(Enzyme.Const(G._ad_block_loss!), args...)[1]
            end,
            ad_reverse = () -> G._field_mode_2d(q.cfg.dt) do
                rev(Enzyme.Const(G._ad_block_loss!), args..., 1.0, tape[])
            end,
            split_hand_parts(q)...)
    end
    order = (:forward, :ad_step, :ad_forward, :ad_reverse, :hand_forward, :hand_reverse)
    small = compile_problem(p)
    s = parts(small)
    for _ in 1:2, k in order
        getproperty(s, k)()
    end
    f = parts(p)
    for k in order
        getproperty(f, k)()
    end
    # The split sweep returns the coefficient sensitivities of the combined sweep.
    combined = checkpointed_gradient(p.x, p.cfg, p.obs, p.wave, p.e, p.d, p.t, p.s, p.mask)
    pairing = loop_material_gradient(p, f.a.dmaterial) ./ f.a.seed_scale
    difference = norm(pairing - combined.gradient) / norm(combined.gradient)
    difference < 1e-12 || error("the split sweep differs from checkpointed_gradient by $difference")
    seconds = Dict(k => Float64[] for k in order)
    load = Dict(k => 0.0 for k in order)
    for _ in 1:reps, k in order
        run, other = timed_split_part(f, k)
        push!(seconds[k], run.time)
        load[k] = max(load[k], other)
    end
    serialize(path, (; processor, seconds, load, order, nx=p.cfg.nx, ny=p.cfg.ny, nt=p.cfg.nt,
                     parameters=length(p.x), difference))
end

function split_report(scale, path, reps)
    project = dirname(Base.active_project())
    mktempdir() do tmp
        raw = joinpath(tmp, "split")
        worker = `$(Base.julia_cmd()) --startup-file=no --project=$project --threads=1,1 $(@__FILE__) --worker $scale $reps $raw`
        run(setenv(worker, processor_environment()))
        out = deserialize(raw)
        bound = isnothing(out.processor) ? "" : " bound to logical processor $(out.processor)"
        fastest, middle = minimum(out.seconds[:forward]), median(out.seconds[:forward])
        open(path, "w") do io
            println(io, "# One process with one computing thread$bound; Julia $VERSION, Enzyme $(pkgversion(Enzyme)), ",
                    "$(Sys.cpu_info()[1].model), $(Sys.KERNEL). The split sweep equals checkpointed_gradient to ",
                    "$(round(out.difference; sigdigits=2)).")
            println(io, "# Ratios refer to the forward solve of the same process (fastest against fastest, median against median); ",
                    "every repetition times the parts in turn, and paired_over_forward is the median over the repetitions of the ratio of a part to the forward solve of the same repetition. ",
                    "other_load_processors is the largest number of processors that the rest of the machine kept busy during a timed call of the part.")
            println(io, SPLIT_HEADER)
            for k in out.order
                t = out.seconds[k]
                println(io, join((scale, k, out.nx, out.ny, out.nt, out.parameters, length(t), minimum(t), median(t),
                                  minimum(t) / fastest, median(t) / middle, round(out.load[k]; digits=2),
                                  median(t ./ out.seconds[:forward])), ','))
            end
        end
    end
    return path
end

if abspath(PROGRAM_FILE) == @__FILE__
    if !isempty(ARGS) && first(ARGS) == "--worker"
        split_worker(ARGS[2], parse(Int, ARGS[3]), ARGS[4])
    else
        split_report(get(ARGS, 1, "primary"), get(ARGS, 2, "split_primary.csv"), parse(Int, get(ARGS, 3, "7")))
    end
end
