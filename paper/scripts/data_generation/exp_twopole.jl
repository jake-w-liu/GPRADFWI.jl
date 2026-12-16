# Two-pole Debye version of the primary scene. Argument: two_pole (the model
# used to generate the data), one_pole (second pole omitted in the inversion) or
# one_pole_loss (second pole omitted, its loss added to the conductivity).
include("common.jl")
ctx = Primary.build_full_domain_context()
host1 = Primary.build_initial_model(ctx)
truth, host = pole_maps(ctx, true), pole_maps(ctx, false)
obs = [run_forward_multipole!(c, ctx.eps_inf_true, truth, ctx.sigma_true, w)
       for (c, w) in zip(ctx.configs, ctx.src_waveforms)]
case = only(ARGS)
case in ("two_pole", "one_pole", "one_pole_loss") || error("choose two_pole, one_pole or one_pole_loss")
# The conductivity whose conduction loss equals the relaxation loss of the second pole at
# the centre frequency: omega*eps0 times the imaginary part of the susceptibility of the pole.
omega = 2pi * first(ctx.configs).source.fc
second_pole_loss = omega * eps0 .* host.deps[:, :, 2] .* (omega .* host.tau[:, :, 2]) ./ (1 .+ (omega .* host.tau[:, :, 2]) .^ 2)
sigma_model = case == "one_pole_loss" ? host1[4] .+ second_pole_loss : host1[4]
seconds = @elapsed result = if case == "two_pole"
    run_fwi_multipole(ctx.configs, obs, ctx.src_waveforms, host1[1], host, host1[4], ctx.param_mask;
                      lambda=1.0, max_iter=MAX_ITER, verbose=false, gradient_backend=:checkpointed)
else
    run_fwi_multisource(ctx.configs, obs, ctx.src_waveforms, host1[1], host.deps[:, :, 1],
                        host.tau[:, :, 1], sigma_model, ctx.param_mask; max_iter=MAX_ITER,
                        param_type=:eps_inf, gradient_backend=:checkpointed, lambda=1.0, verbose=false)
end
# Misfit that the forward model of this case has without any target: the
# host model of the case against the two-pole host model.
host_gap = case == "two_pole" ? 0.0 :
    sum(compute_misfit(run_forward!(c, host1[1], host.deps[:, :, 1], host.tau[:, :, 1], sigma_model, w),
                       run_forward_multipole!(c, host1[1], host, host1[4], w))
        for (c, w) in zip(ctx.configs, ctx.src_waveforms))
row = (; model=case, iterations=result.n_iter, data_initial=first(result.loss_data_history),
         data_final=last(result.loss_data_history),
         data_reduction_pct=reduction_pct(result.loss_data_history),
         recovery(result.eps_inf_est, ctx.eps_inf_true, host1[1], ctx.param_mask)...,
         host_only_misfit=host_gap, wall_seconds=seconds)
write_rows(joinpath(DATA, "twopole_$(case).csv"), [row];
           comment=provenance() * "; poles $(POLES)")
write_rows(joinpath(DATA, "twopole_$(case)_history.csv"), history_rows(result); comment=provenance())
write_rows(joinpath(DATA, "twopole_$(case)_maps.csv"),
    [(; i, j, x_m=cell_x(ctx, i), depth_m=cell_depth(ctx, j), eps_true=ctx.eps_inf_true[i, j],
        eps_host=host1[1][i, j], eps_est=result.eps_inf_est[i, j])
     for j in ctx.inv_y_lo:ctx.inv_y_hi for i in ctx.inv_x_lo:ctx.inv_x_hi]; comment=provenance())
println(row)
