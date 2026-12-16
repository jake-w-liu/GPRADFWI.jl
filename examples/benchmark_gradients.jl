# Matched CPU gradients for the layered single-pole Debye/CPML survey: the objective and the
# gradient of every backend, their agreement with the hand-derived adjoint, and the directional
# derivative against central differences of the five-shot objective along a seeded direction.
# julia --project=. examples/benchmark_gradients.jl primary results.csv
# Positional arguments: medium|primary, output CSV, block size.
# Each backend runs in a fresh process with one thread and computes its survey gradient twice;
# the two calls must agree bit for bit.
using GPRADFWI, Enzyme, LinearAlgebra, Random, Serialization, SHA, Statistics
include(joinpath(@__DIR__, "provenance.jl"))

module MediumSurvey
include("reduced_problem.jl")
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
            value += GPRADFWI._field_mode_2d(forward_misfit, cfg.dt, x, args..., :eps_inf)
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

function benchmark_worker(method, scale, block_size, path, shared_observations=nothing)
    source_sha256 = solver_fingerprint()
    ctx = benchmark_context(scale)
    if !isnothing(shared_observations)
        obs = deserialize(shared_observations)
        size.(ctx.obs) == size.(obs) || error("reference acquisitions differ in size")
        ctx = (; ctx..., obs)
    end
    cfg = first(ctx.configs)
    # Only the checkpointed solve uses the mask-aware schedule.
    if method === :checkpoint && isnothing(block_size)
        block_size = checkpoint_schedule(cfg, ctx.mask).block_size
    end
    small = compilation_context()
    survey_evaluation(method, small, small.x, 6)
    solve() = survey_evaluation(method, ctx, ctx.x, block_size)
    result = solve()
    again = solve()
    again.value == result.value && again.gradient == result.gradient ||
        error("two calls of the $method survey gradient differ")
    nrx = length(cfg.rx_ix)
    metadata = (; nx=cfg.nx, ny=cfg.ny, nt=cfg.nt, dx_m=cfg.dx, dy_m=cfg.dy,
                dt_s=cfg.dt, source_hz=cfg.source.fc, npml=cfg.cpml.npml,
                poles=1, parameter_type=:eps_inf,
                shots=length(ctx.configs), receivers_per_shot=nrx, parameters=length(ctx.x),
                forward_steps=length(ctx.configs)*cfg.nt,
                full_state_history_bytes_per_shot=hand_adjoint_store_all_bytes(cfg),
                julia=VERSION, enzyme=pkgversion(Enzyme), package_commit=package_commit(), source_sha256,
                cpu=Sys.cpu_info()[1].model, os=Sys.KERNEL, arch=Sys.ARCH)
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
    serialize(path, (; result, metadata, fd, directional=dot(result.gradient, direction),
                     observations_sha256=observation_hash(ctx.obs)))
end

function report_gradients(scale, path, block_size)
    scale in ("primary", "medium") || throw(ArgumentError("choose medium or primary"))
    isnothing(block_size) || block_size > 0 || throw(ArgumentError("the block size must be positive"))
    methods = [:forward, :hand, :direct, :one_block, :checkpoint]
    observed = benchmark_context(scale).obs
    data_sha = observation_hash(observed)
    outputs = mktempdir() do tmp
        shared_observations = joinpath(tmp, "observed.jls")
        serialize(shared_observations, observed)
        map(methods) do method
            raw = joinpath(tmp, string(method))
            @info "Survey gradient" method scale block_size
            project = dirname(Base.active_project())
            steps_arg = isnothing(block_size) ? "auto" : string(block_size)
            worker = `$(Base.julia_cmd()) --startup-file=no --project=$project --threads=1,0 $(@__FILE__) --worker $method $scale $steps_arg $raw $shared_observations`
            run(worker)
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
    fixture = (:nx, :ny, :nt, :dx_m, :dy_m, :dt_s, :source_hz, :npml, :poles,
               :parameter_type, :shots, :receivers_per_shot, :parameters)
    isfinite(fd_half) && fd_half != 0 || error("directional oracle is nonfinite or zero")
    norm(hand.result.gradient) > 0 || error("hand gradient is zero")
    for (method, out) in zip(methods, outputs)
        all(k -> out.metadata[k] == forward.metadata[k], fixture) || error("survey differs for $method")
        out.observations_sha256 == data_sha || error("observations differ for $method")
        out.metadata.source_sha256 == forward.metadata.source_sha256 ||
            error("solver files changed between measurements for $method")
        isapprox(out.result.value, forward.result.value; rtol=1e-10) ||
            error("inconsistent $method objective")
        method === :forward && continue
        norm(out.result.gradient - hand.result.gradient) / norm(hand.result.gradient) < 1e-8 ||
            error("$method and hand gradients disagree")
        maximum(abs.((out.directional-fd, out.directional-fd_half))) / abs(fd_half) < 2e-4 ||
            error("$method and independent directional differences disagree")
    end
    target = abspath(path)
    mktemp(dirname(target)) do temp_path, io
        for (method, out) in zip(methods, outputs)
            effective_block = method === :checkpoint ? min(block_size, out.metadata.nt) :
                              method === :one_block ? out.metadata.nt : missing
            bytes_per_state = out.metadata.full_state_history_bytes_per_shot ÷ (out.metadata.nt+1)
            restarts = ismissing(effective_block) ? missing : out.result.kept_bytes ÷ bytes_per_state
            has_gradient = method !== :forward
            history_kind = if !has_gradient
                :none
            elseif method === :hand
                :selected_electric_traces
            elseif !ismissing(effective_block)
                :persistent_restart_states
            else
                :opaque_compiler_tape
            end
            summary = (; scale, method, out.metadata..., observations_sha256=data_sha,
                       host_physical_bytes=Int(Sys.total_memory()),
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
        benchmark_worker(Symbol(ARGS[2]), ARGS[3], parse_steps(ARGS[4]), ARGS[5], get(ARGS, 6, nothing))
    else
        length(ARGS) <= 3 || error("usage: benchmark_gradients.jl [medium|primary] [csv] [block size]")
        scale = get(ARGS, 1, "medium")
        path = get(ARGS, 2, "matched_gradients_$scale.csv")
        report_gradients(scale, path, parse_steps(get(ARGS, 3, "auto")))
    end
end
