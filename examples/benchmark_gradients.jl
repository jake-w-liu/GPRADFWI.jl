# Matched CPU gradients for the layered single-pole Debye/CPML survey.
# julia --project=. examples/benchmark_gradients.jl primary results.csv 3
# Positional arguments: medium|primary, output CSV, repetitions, block size,
# optional previous package checkout (with its Julia environment instantiated).
# Each backend runs in a fresh process with one solver thread. The second thread
# samples RSS during a separate post-compilation solve. The timed samples then
# run without the sampler. RSS includes the runtime, compiler, data and solve.
# With GPR_BENCH_MAX_OTHER_LOAD set, timed samples use the quiet check in
# peak_memory.jl and the CSV includes other_load_processors for each accepted call.
using GPRADFWI, Enzyme, LinearAlgebra, Random, Serialization, SHA, Statistics
include(joinpath(@__DIR__, "provenance.jl"))

module MediumSurvey
include("revision_reduced_common.jl")
end
module PrimarySurvey
include("full_domain_problem.jl")
end

function benchmark_context(scale)
    if scale == "primary"
        ctx = PrimarySurvey.build_full_domain_context()
        e, d, t, s = PrimarySurvey.build_initial_model(ctx)
    elseif scale == "medium"
        ctx = MediumSurvey.build_reduced_multisource_context()
        e, d, t, s = MediumSurvey.build_initial_model(ctx)
    else
        throw(ArgumentError("scale must be primary or medium"))
    end
    return (; configs=ctx.configs, obs=ctx.obs_datas_clean, waves=ctx.src_waveforms,
            e, d, t, s, mask=ctx.param_mask, x=e[ctx.param_mask])
end

function compilation_context()
    cfg = create_config(nx=18, ny=16, dx=0.01, npml=3, fc=1e9, src_ix=9, src_iy=5,
                        rx_iy=6, rx_ix_list=[6, 8, 11], nt=33)
    e = fill(4., cfg.nx, cfg.ny)
    d, t, s = fill(2., size(e)), fill(3e-10, size(e)), fill(0.005, size(e))
    mask = falses(size(e))
    mask[8:10,7:9] .= true
    wave = create_source(cfg)
    return (; configs=[cfg], obs=[run_forward!(cfg, e .+ mask, d, t, s, wave)],
            waves=[wave], e, d, t, s, mask, x=e[mask])
end

# The reference revision exposes its synthetic data through the diagnostics
# API. Limit the lifetime of the returned full wavefield tape to one shot.
function previous_hand_shot(x, args)
    result = hand_adjoint_gradient(x, args...; diagnostics=true)
    return (; value=compute_misfit(result.synthetic, args[2]),
            gradient=result.gradient, bytes=result.store_all_bytes)
end

function survey_evaluation(method, ctx, x, block_size)
    value = 0.0
    gradient = zeros(length(x))
    kept_bytes = method === :direct ? missing : 0
    replay_steps = 0
    for k in eachindex(ctx.configs)
        cfg = ctx.configs[k]
        args = (cfg, ctx.obs[k], ctx.waves[k], ctx.e, ctx.d, ctx.t, ctx.s, ctx.mask)
        if method === :forward
            # In the floating-point mode of `run_forward!` and of the gradients below.
            # The previous-forward worker loads this script with the previous
            # checkout, which may predate time-step-dependent field modes.
            @static if isdefined(GPRADFWI, :_field_mode_2d)
                value += GPRADFWI._field_mode_2d(forward_misfit, cfg.dt, x, args..., :eps_inf)
            else
                value += GPRADFWI._flush_subnormals(() -> forward_misfit(x, args..., :eps_inf))
            end
        elseif method === :direct
            # The duplicated shadow accumulates gradients across sequential shots.
            _, loss = Enzyme.autodiff(ReverseWithPrimal, forward_misfit, Active,
                                      Duplicated(x, gradient), map(Const, args)..., Const(:eps_inf))
            value += loss
        elseif method === :hand
            result = hand_adjoint_gradient(x, args...; return_value=true)
            gradient .+= result.gradient
            value += result.misfit
            kept_bytes = max(kept_bytes, sizeof(Float64)*count(ctx.mask)*(cfg.nt+1))
        elseif method === :previous_hand
            result = previous_hand_shot(x, args)
            gradient .+= result.gradient
            value += result.value
            kept_bytes = max(kept_bytes, result.bytes)
        elseif method === :one_block || method === :checkpoint
            steps = method === :one_block ? cfg.nt : block_size
            result = checkpointed_gradient(x, args..., :eps_inf; block_size=steps)
            gradient .+= result.gradient
            value += result.misfit
            kept_bytes = max(kept_bytes, result.stats.checkpoint_bytes)
            replay_steps += result.stats.replayed_steps
        else
            throw(ArgumentError("unknown benchmark method $method"))
        end
    end
    return (; value, gradient, kept_bytes, replay_steps)
end

include(joinpath(@__DIR__, "peak_memory.jl"))

# Resident memory before the call and its sampled peak during the call.
sample_memory(f; read_rss=resident_bytes) = sampled_memory(f; interval=0.005, read_rss)

function solver_fingerprint()
    srcdir = dirname(pathof(GPRADFWI))
    # Include the filenames and normalize line endings across checkouts.
    files = ("GPRADFWI.jl", "types.jl", "sources.jl", "debye.jl", "cpml.jl", "fdtd.jl",
             "hand_adjoint.jl", "checkpoint.jl", "ad_step.jl")
    return bytes2hex(sha256(join(name * "\n" *
        replace(read(joinpath(srcdir, name), String), "\r\n" => "\n")
        for name in files if isfile(joinpath(srcdir, name)))))
end

observation_hash(data) = bytes2hex(sha256(reduce(vcat, (reinterpret(UInt8, vec(a)) for a in data))))

function benchmark_worker(method, scale, reps, block_size, path, shared_observations=nothing)
    # With GPR_BENCH_CPUS the driver gives the worker a processor (peak_memory.jl).
    bound_processor = something(bind_processor(), -1)
    limited = !isnothing(other_load_limit())
    source_sha256 = solver_fingerprint()
    ctx = benchmark_context(scale)
    if !isnothing(shared_observations)
        obs = deserialize(shared_observations)
        size.(ctx.obs) == size.(obs) || error("reference acquisitions differ in size")
        ctx = (; ctx..., obs)
    end
    cfg = first(ctx.configs)
    # Only the checkpointed solve uses the mask-aware schedule. The other
    # workers can load a previous checkout without that API.
    if method === :checkpoint && isnothing(block_size)
        block_size = checkpoint_schedule(cfg, ctx.mask).block_size
    end
    small = compilation_context()
    survey_evaluation(method, small, small.x, 6)
    # Compile the sampler itself before observing the real survey.
    sample_memory(() -> nothing)
    solve() = survey_evaluation(method, ctx, ctx.x, block_size)
    GC.gc()
    startup_high_water = Int(Sys.maxrss())
    result, rss_start, rss_sampled_peak = sample_memory(solve)
    memory_trial_high_water = Int(Sys.maxrss())
    rows = map(1:reps) do replicate
        if limited
            trial, load = timed_quietly(solve)
        else
            GC.gc()
            trial = @timed solve()
        end
        trial.value.value == result.value && trial.value.gradient == result.gradient ||
            error("nonreproducible $method value/gradient on replicate $replicate")
        row = (; replicate, warm_seconds=trial.time, gc_seconds=trial.gctime,
                 compilation_seconds=trial.compile_time, allocated_bytes=trial.bytes)
        limited ? (; row..., other_load_processors=max(0.0, load)) : row
    end
    nrx = length(cfg.rx_ix)
    metadata = (; nx=cfg.nx, ny=cfg.ny, nt=cfg.nt, dx_m=cfg.dx, dy_m=cfg.dy,
                dt_s=cfg.dt, source_hz=cfg.source.fc, npml=cfg.cpml.npml,
                poles=1, parameter_type=:eps_inf,
                shots=length(ctx.configs), receivers_per_shot=nrx, parameters=length(ctx.x),
                forward_steps=length(ctx.configs)*cfg.nt, rss_start_bytes=rss_start,
                rss_sampled_peak_bytes=rss_sampled_peak,
                warmup_high_water_bytes=startup_high_water,
                post_memory_trial_high_water_bytes=memory_trial_high_water,
                process_high_water_bytes=Int(Sys.maxrss()),
                full_state_history_bytes_per_shot=hand_adjoint_store_all_bytes(cfg),
                julia=VERSION, enzyme=pkgversion(Enzyme), package_commit=package_commit(), source_sha256,
                cpu=Sys.cpu_info()[1].model, os=Sys.KERNEL, arch=Sys.ARCH,
                solver_threads=Threads.nthreads(:default), bound_processor, rss_poll_ms=5)
    # Central differences differentiate the concatenated data objective in a
    # seeded direction independent of either reverse-mode implementation.
    direction = randn(MersenneTwister(92026), length(ctx.x))
    direction ./= norm(direction)
    function difference(h)
        plus = survey_evaluation(:forward, ctx, ctx.x .+ h .* direction, block_size).value
        minus = survey_evaluation(:forward, ctx, ctx.x .- h .* direction, block_size).value
        return (plus - minus) / (2h)
    end
    fd = method === :forward ? (difference(0.002), difference(0.001)) : nothing
    source_sha256 == solver_fingerprint() || error("solver files changed during the $method trial")
    serialize(path, (; result, metadata, rows, fd, directional=dot(result.gradient, direction),
                     observations_sha256=observation_hash(ctx.obs)))
end

function report_gradients(scale, path, reps, block_size, previous_project=nothing)
    scale in ("primary", "medium") || throw(ArgumentError("choose medium or primary"))
    reps > 0 && (isnothing(block_size) || block_size > 0) ||
        throw(ArgumentError("repetitions and block size must be positive"))
    methods = [:forward, :hand, :direct, :one_block, :checkpoint]
    if !isnothing(previous_project)
        isfile(joinpath(previous_project, "Project.toml")) ||
            throw(ArgumentError("previous package checkout is missing Project.toml"))
        append!(methods, (:previous_forward, :previous_hand, :previous_direct))
    end
    observed = benchmark_context(scale).obs
    data_sha = observation_hash(observed)
    outputs = mktempdir() do tmp
        shared_observations = joinpath(tmp, "observed.jls")
        serialize(shared_observations, observed)
        map(methods) do method
            raw = joinpath(tmp, string(method))
            @info "Measuring survey" method scale reps block_size
            previous = method in (:previous_forward, :previous_hand, :previous_direct)
            backend = method === :previous_forward ? :forward :
                      method === :previous_direct ? :direct : method
            project = previous ? abspath(previous_project) : dirname(Base.active_project())
            steps_arg = isnothing(block_size) ? "auto" : string(block_size)
            worker = `$(Base.julia_cmd()) --startup-file=no --project=$project --threads=1,1 $(@__FILE__) --worker $backend $scale $reps $steps_arg $raw $shared_observations`
            run(setenv(worker, processor_environment()))
            result = deserialize(raw)
            result.observations_sha256 == data_sha || error("observations differ for $method")
            result
        end
    end
    return write_gradient_report(path, scale, block_size, methods, outputs, data_sha)
end

function write_gradient_report(path, scale, block_size, methods, outputs,
                               data_sha=observation_hash(benchmark_context(scale).obs))
    forward, hand = outputs[1:2]
    if isnothing(block_size)
        reference = benchmark_context(scale)
        block_size = checkpoint_schedule(first(reference.configs), reference.mask).block_size
    end
    fd, fd_half = forward.fd
    t_forward = median(row.warm_seconds for row in forward.rows)
    previous = findfirst(==(:previous_direct), methods)
    t_previous = isnothing(previous) ? missing :
                 median(row.warm_seconds for row in outputs[previous].rows)
    previous_forward = findfirst(==(:previous_forward), methods)
    t_previous_forward = isnothing(previous_forward) ? missing :
                         median(row.warm_seconds for row in outputs[previous_forward].rows)
    fixture = (:nx, :ny, :nt, :dx_m, :dy_m, :dt_s, :source_hz, :npml, :poles,
               :parameter_type, :shots, :receivers_per_shot, :parameters)
    isfinite(fd_half) && fd_half != 0 || error("directional oracle is nonfinite or zero")
    norm(hand.result.gradient) > 0 || error("hand gradient is zero")
    for (method, out) in zip(methods, outputs)
        all(k -> out.metadata[k] == forward.metadata[k], fixture) || error("survey differs for $method")
        out.observations_sha256 == data_sha || error("observations differ for $method")
        reference = method in (:previous_forward, :previous_hand, :previous_direct) ? outputs[previous] : forward
        out.metadata.source_sha256 == reference.metadata.source_sha256 ||
            error("solver files changed between measurements for $method")
        isapprox(out.result.value, forward.result.value; rtol=1e-10) ||
            error("inconsistent $method objective")
        method in (:forward, :previous_forward) && continue
        norm(out.result.gradient - hand.result.gradient) / norm(hand.result.gradient) < 1e-8 ||
            error("$method and hand gradients disagree")
        maximum(abs.((out.directional-fd, out.directional-fd_half))) / abs(fd_half) < 2e-4 ||
            error("$method and independent directional differences disagree")
    end
    target = abspath(path)
    mktemp(dirname(target)) do temp_path, io
        for (method, out) in zip(methods, outputs), row in out.rows
            effective_block = method === :checkpoint ? min(block_size, out.metadata.nt) :
                              method === :one_block ? out.metadata.nt : missing
            bytes_per_state = out.metadata.full_state_history_bytes_per_shot ÷ (out.metadata.nt+1)
            restarts = ismissing(effective_block) ? missing : out.result.kept_bytes ÷ bytes_per_state
            t_method = median(row.warm_seconds for row in out.rows)
            has_gradient = !(method in (:forward, :previous_forward))
            revision_forward = method in (:previous_forward, :previous_hand, :previous_direct) ?
                               t_previous_forward : t_forward
            history_kind = if !has_gradient
                :none
            elseif method === :hand
                :selected_electric_traces
            elseif method === :previous_hand
                :full_wavefield_trajectory
            elseif !ismissing(effective_block)
                :persistent_restart_states
            else
                :opaque_compiler_tape
            end
            summary = (; scale, method, row..., median_seconds=t_method,
                       median_time_over_current_forward=t_method/t_forward,
                       median_time_over_own_forward=t_method/revision_forward,
                       speedup_over_previous_direct=has_gradient ? t_previous/t_method : missing,
                       out.metadata..., observations_sha256=data_sha, host_physical_bytes=Int(Sys.total_memory()),
                       block_size=effective_block, restarts_per_shot=restarts,
                       explicit_history_kind=history_kind, explicit_history_bytes=out.result.kept_bytes,
                       replayed_steps=out.result.replay_steps,
                       objective=out.result.value,
                       gradient_norm=has_gradient ? norm(out.result.gradient) : missing,
                       gradient_relative_l2=!has_gradient ? missing :
                           norm(out.result.gradient-hand.result.gradient)/norm(hand.result.gradient),
                       gradient_dot_direction=has_gradient ? out.directional : missing,
                       fd_step=0.001, fd_directional=fd_half,
                       coarse_fd_step=0.002, coarse_fd_directional=fd,
                       directional_relative_error=!has_gradient ? missing :
                           abs(out.directional-fd_half)/abs(fd_half))
            position(io) == 0 && println(io, join(keys(summary), ','))
            println(io, join(csv_field.(values(summary)), ','))
        end
        close(io)
        Base.Filesystem.rename(temp_path, target)
    end
    return path
end

function csv_field(value)
    ismissing(value) && return "NaN"
    s = string(value)
    if any(ch -> ch in (',', '"', '\r', '\n'), s)
        return string('"', replace(s, "\"" => "\"\""), '"')
    end
    return s
end

if abspath(PROGRAM_FILE) == @__FILE__
    parse_steps(s) = s == "auto" ? nothing : parse(Int, s)
    if !isempty(ARGS) && first(ARGS) == "--worker"
        benchmark_worker(Symbol(ARGS[2]), ARGS[3], parse(Int, ARGS[4]), parse_steps(ARGS[5]),
                         ARGS[6], get(ARGS, 7, nothing))
    else
        length(ARGS) <= 5 || error("usage: benchmark_gradients.jl [medium|primary] [csv] [reps] [block size] [previous checkout]")
        scale = get(ARGS, 1, "medium")
        path = get(ARGS, 2, "matched_gradients_$scale.csv")
        report_gradients(scale, path, parse(Int, get(ARGS, 3, "3")),
                         parse_steps(get(ARGS, 4, "auto")), get(ARGS, 5, nothing))
    end
end
