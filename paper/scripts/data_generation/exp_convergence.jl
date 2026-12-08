# An inversion with the image scored after every iteration, for the scenes
# that differ from the primary problem in the window or the targets and for
# other weights of the smoothness penalty.
#   julia exp_convergence.jl [iterations] [scene] [lambda]
# GPR_GRADIENT=adjoint replaces the AD gradient by the hand adjoint (common.jl).
# scene: primary (default), window (the larger inversion window) or
# two_targets. lambda is the weight of the smoothness penalty (default 1).
include("common.jl")
iterations = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : MAX_ITER
scene = length(ARGS) >= 2 ? ARGS[2] : "primary"
lambda = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 1.0
ctx = Primary.build_full_domain_context()
host = Primary.build_initial_model(ctx)

# Truth, inversion window, observations and the cells of each target.
truth, mask, obs, targets = if scene == "two_targets"
    s = two_target_scene(ctx, host)
    data = [run_forward!(c, s.truth..., w) for (c, w) in zip(ctx.configs, ctx.src_waveforms)]
    s.truth[1], s.mask, data, [t.name => s.cells(t) for t in s.targets]
elseif scene in ("primary", "window")
    window = scene == "window" ? large_window(ctx) : ctx.param_mask
    ctx.eps_inf_true, window, ctx.obs_datas_clean, ["target" => (ctx.eps_inf_true .!= host[1])]
else
    error("choose primary, window or two_targets")
end

rows = NamedTuple[]
function record(state)
    est = copy(host[1])
    est[mask] .= state.params
    scores = map(targets) do (name, cells)
        r = target_recovery(est, truth, host[1], cells)
        (Symbol(name, "_mean") => r.target_mean, Symbol(name, "_extreme") => r.target_extreme,
         Symbol(name, "_recovery_pct") => r.contrast_recovery_pct)
    end
    push!(rows, (; iteration=state.iteration, total=state.loss_total, data=state.loss_data,
                   regularization=state.loss_reg_eps, gradient_norm=state.grad_norm,
                   rmse=sqrt(mean(abs2, (est .- truth)[mask])), Iterators.flatten(scores)...))
end
seconds = @elapsed r = run_fwi_multisource(
    ctx.configs, obs, ctx.src_waveforms, host..., mask;
    max_iter=iterations, param_type=:eps_inf, gradient_backend=GRADIENT, lambda,
    verbose=false, callback=record)

# A run with another cap than the common one keeps its own tables.
label = (lambda == 1.0 ? scene : "$(scene)_lambda$(lambda)") * (iterations == MAX_ITER ? "" : "_$(iterations)")
write_rows(joinpath(DATA, "$(label)_convergence.csv"), rows;
           comment=provenance() * "; gradient=$(GRADIENT); lambda=$(lambda); parameters=$(count(mask)); " *
                   "iterations completed=$(r.n_iter); seconds=$(seconds)")
i_lo, i_hi = extrema(I -> I[1], findall(mask))
j_lo, j_hi = extrema(I -> I[2], findall(mask))
write_rows(joinpath(DATA, "$(label)_convergence_maps.csv"),
    [(; i, j, x_m=cell_x(ctx, i), depth_m=cell_depth(ctx, j), eps_true=truth[i, j],
        eps_host=host[1][i, j], eps_est=r.eps_inf_est[i, j]) for j in j_lo:j_hi for i in i_lo:i_hi])
println(last(rows))
