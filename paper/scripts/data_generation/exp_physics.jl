# The primary data inverted with forward models that have no Debye pole.
# Argument:
#   eps_inf    pole removed
#   eps_static pole strength added to the permittivity
#   effective  permittivity and conductivity of the Debye medium at the centre
#              frequency of the source
include("common.jl")
ctx = Primary.build_full_domain_context()
host = Primary.build_initial_model(ctx)
case = only(ARGS)
w = 2pi * first(ctx.configs).source.fc
storage(strength, tau) = strength / (1 + (w * tau)^2)
loss(strength, tau) = GPRADFWI.eps0 * strength * w^2 * tau / (1 + (w * tau)^2)
# Permittivity and conductivity that the pole-free model assigns to a Debye medium.
function pole_free(eps_inf, strength, tau, sigma)
    case == "eps_inf" && return eps_inf, sigma
    case == "eps_static" && return eps_inf .+ strength, sigma
    case == "effective" && return eps_inf .+ storage.(strength, tau), sigma .+ loss.(strength, tau)
    error("choose eps_inf, eps_static or effective")
end
eps_model, sigma_model = pole_free(host...)
eps_target, _ = pole_free(ctx.eps_inf_true, ctx.deps_true, ctx.tau_true, ctx.sigma_true)
none = zeros(size(eps_model))
seconds = @elapsed r = run_fwi_multisource(
    ctx.configs, ctx.obs_datas_clean, ctx.src_waveforms, eps_model, none, none, sigma_model,
    ctx.param_mask; max_iter=MAX_ITER, param_type=:eps_inf, gradient_backend=:checkpointed,
    lambda=1.0, verbose=false)
target = ctx.param_mask .& (ctx.eps_inf_true .!= host[1])
start, goal, found = mean(eps_model[target]), mean(eps_target[target]), mean(r.eps_inf_est[target])
row = (; model=case, iterations=r.n_iter, data_initial=first(r.loss_data_history),
         data_final=last(r.loss_data_history), data_reduction_pct=reduction_pct(r.loss_data_history),
         host_sigma_layer1=sigma_model[ctx.pipe_cx, ctx.layer1_top + 5],
         target_start=start, target_goal=goal, target_mean=found,
         contrast_recovery_pct=100 * (found - start) / (goal - start), wall_seconds=seconds)
write_rows(joinpath(DATA, "physics_$(case).csv"), [row]; comment=provenance() * "; host_sigma_layer1 in S/m")
write_rows(joinpath(DATA, "physics_$(case)_history.csv"), history_rows(r); comment=provenance())
write_rows(joinpath(DATA, "physics_$(case)_profile.csv"),
    [(; depth_m=cell_depth(ctx, j), eps_start=eps_model[ctx.pipe_cx, j], eps_est=r.eps_inf_est[ctx.pipe_cx, j],
        eps_goal=eps_target[ctx.pipe_cx, j]) for j in ctx.inv_y_lo:ctx.inv_y_hi]; comment=provenance())
println(row)
