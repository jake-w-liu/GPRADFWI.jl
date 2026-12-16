# Inversion with a wrong layered host, and after six host parameters are
# estimated from four shots. The fifth shot scores the estimated host.
include("common.jl")
import GPRADFWI: TraceFit
ctx = Primary.build_full_domain_context()
true_host = Primary.build_initial_model(ctx)

function host_maps(x, grid=ctx)
    upper, lower, interface, strength, relaxation, conductivity = x
    e = ones(grid.nx, grid.ny)
    d, t, s = zero(e), zero(e), zero(e)
    for j in grid.surface_j:grid.ny
        w = clamp((j - interface + 3.5) / 7, 0, 1)
        e[:, j] .= (1 - w) * upper + w * lower
        d[:, j] .= strength * ((1 - w) * 4 + w * 12)
        t[:, j] .= relaxation * ((1 - w) * 0.3e-9 + w * 1e-9)
        s[:, j] .= conductivity * ((1 - w) * 0.005 + w * 0.02)
    end
    return e, d, t, s
end

train, holdout = [1, 2, 4, 5], 3
train_configs, train_waves = ctx.configs[train], ctx.src_waveforms[train]
predict(x) = packed_traces(train_configs, train_waves, host_maps(x))
obs = reduce(vcat, vec.(ctx.obs_datas_clean[train]))
# Wrong host: both permittivities, the interface depth (5 cm shallower) and
# the scales of pole strength, relaxation time and conductivity are off.
initial = [4.4, 5.4, 135.5, 0.8, 1.25, 1.2]
lo, hi = [2.0, 2.0, 115.0, 0.4, 0.4, 0.4], [8.0, 14.0, 158.0, 2.0, 2.0, 2.0]
calibrated, history = TraceFit.fit_traces(predict, obs, initial, [1.0, 1.0, 8.0, 0.2, 0.2, 0.2], lo, hi;
                                          max_iter=haskey(ENV, "GPR_SMOKE") ? 1 : 8, ridge=1e-2)
target = ctx.param_mask .& (ctx.eps_inf_true .== 15)
cy = (ctx.inv_y_lo + ctx.inv_y_hi) ÷ 2
ring = [ctx.param_mask[i, j] && 12^2 <= (i - ctx.pipe_cx)^2 + (j - cy)^2 <= 16^2
        for i in 1:ctx.nx, j in 1:ctx.ny]
contrast(m) = median(m[target]) - median(m[ring])
rows = map((("wrong_host", initial), ("estimated_host", calibrated))) do (label, x)
    m = host_maps(x)
    held = compute_misfit(run_forward!(ctx.configs[holdout], m..., ctx.src_waveforms[holdout]),
                          ctx.obs_datas_clean[holdout])
    seconds = @elapsed fit = run_fwi_multisource(ctx.configs, ctx.obs_datas_clean, ctx.src_waveforms,
        m..., ctx.param_mask; gradient_backend=:checkpointed, lambda=1.0, max_iter=MAX_ITER, verbose=false)
    write_rows(joinpath(DATA, "background_$(label)_history.csv"), history_rows(fit); comment=provenance())
    write_rows(joinpath(DATA, "background_$(label)_maps.csv"),
        [(; i, j, x_m=cell_x(ctx, i), depth_m=cell_depth(ctx, j), eps_true=ctx.eps_inf_true[i, j],
            eps_start=m[1][i, j], eps_est=fit.eps_inf_est[i, j])
         for j in ctx.inv_y_lo:ctx.inv_y_hi for i in ctx.inv_x_lo:ctx.inv_x_hi]; comment=provenance())
    # The transition is halfway at row x[3]. Its material is sampled at the cell centre.
    (; case=label, eps_upper=x[1], eps_lower=x[2], interface_depth_m=cell_depth(ctx, x[3]) + ctx.grid_dx / 2,
       strength_scale=x[4], tau_scale=x[5], sigma_scale=x[6],
       host_train_loss=label == "wrong_host" ? first(history) : last(history), host_holdout_loss=held,
       iterations=fit.n_iter, data_initial=first(fit.loss_data_history),
       data_final=last(fit.loss_data_history), data_reduction_pct=reduction_pct(fit.loss_data_history),
       recovery(fit.eps_inf_est, ctx.eps_inf_true, true_host[1], ctx.param_mask)...,
       ring_contrast_recovery_pct=100 * contrast(fit.eps_inf_est) / contrast(ctx.eps_inf_true),
       wall_seconds=seconds)
end
write_rows(joinpath(DATA, "background_summary.csv"), collect(rows);
           comment=provenance() * "; true host (4, 6, $(cell_depth(ctx, ctx.layer2_top)) m, 1, 1, 1)")
println(rows)
