# Primary five-shot inversion of the high-frequency permittivity with the
# checkpointed reverse-mode gradient, repeated with the hand-derived adjoint.
include("common.jl")
ctx = Primary.build_full_domain_context()
host = Primary.build_initial_model(ctx)

function invert(backend)
    reason = Ref{Symbol}()
    seconds = @elapsed result = run_fwi_multisource(
        ctx.configs, ctx.obs_datas_clean, ctx.src_waveforms, host..., ctx.param_mask;
        max_iter=MAX_ITER, param_type=:eps_inf, gradient_backend=backend, lambda=1.0, verbose=false,
        on_stop=why -> (reason[]=why))
    return result, seconds, reason[]
end

write_geometry(ctx)
ad, t_ad, ad_stop = invert(:checkpointed)
hand, t_hand, hand_stop = invert(:adjoint)
rows = map((("checkpointed_ad", ad, t_ad, ad_stop), ("hand_adjoint", hand, t_hand, hand_stop))) do (name, r, t, reason)
    (; gradient=name, parameters=count(ctx.param_mask), iterations=r.n_iter,
       iteration_cap=MAX_ITER, stop_reason=reason,
       loss_initial=first(r.loss_history), loss_final=last(r.loss_history),
       loss_reduction_pct=reduction_pct(r.loss_history),
       data_initial=first(r.loss_data_history), data_final=last(r.loss_data_history),
       data_reduction_pct=reduction_pct(r.loss_data_history),
       recovery(r.eps_inf_est, ctx.eps_inf_true, host[1], ctx.param_mask)...,
       wall_seconds=t, max_abs_difference_from_ad=maximum(abs, r.eps_inf_est - ad.eps_inf_est))
end
write_rows(joinpath(DATA, "primary_summary.csv"), rows; comment=provenance())
write_rows(joinpath(DATA, "primary_history.csv"), history_rows(ad); comment=provenance() * "; checkpointed AD")
write_rows(joinpath(DATA, "primary_maps.csv"),
    [(; i, j, x_m=cell_x(ctx, i), depth_m=cell_depth(ctx, j), eps_true=ctx.eps_inf_true[i, j],
        eps_host=host[1][i, j], eps_ad=ad.eps_inf_est[i, j], eps_hand=hand.eps_inf_est[i, j],
        deps_true=ctx.deps_true[i, j], tau_true_ns=1e9ctx.tau_true[i, j],
        sigma_true=ctx.sigma_true[i, j], in_window=Int(ctx.param_mask[i, j]))
     for j in 1:ctx.ny for i in 1:ctx.nx]; comment=provenance() * "; sigma_true in S/m")
# Centre-shot gather before and after the inversion.
k = 3
cfg, wave = ctx.configs[k], ctx.src_waveforms[k]
initial = run_forward!(cfg, host..., wave)
final = run_forward!(cfg, ad.eps_inf_est, host[2], host[3], host[4], wave)
write_rows(joinpath(DATA, "primary_gather.csv"),
    [(; time_ns=1e9 * n * cfg.dt, receiver_x_m=cell_x(ctx, cfg.rx_ix[r]),
        observed=ctx.obs_datas_clean[k][n, r], initial=initial[n, r], final=final[n, r])
     for r in eachindex(cfg.rx_ix) for n in 1:cfg.nt]; comment=provenance() * "; source x = $(cell_x(ctx, cfg.source.ix)) m")
println(rows)
