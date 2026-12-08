# Two-pole Debye version of the primary scene. Argument: two_pole (the model
# used to generate the data) or one_pole (second pole omitted in the inversion).
include("common.jl")
ctx = Primary.build_full_domain_context()
host1 = Primary.build_initial_model(ctx)
nx, ny = ctx.nx, ctx.ny
# (strength, relaxation time) of the two poles in each material.
const POLES = (layer1=((3.0, 0.3e-9), (1.0, 2.0e-9)), layer2=((9.0, 1.0e-9), (3.0, 5.0e-9)),
               target=((7.0, 0.5e-9), (3.0, 2.5e-9)))
function pole_maps(with_target)
    deps, tau = zeros(nx, ny, 2), zeros(nx, ny, 2)
    for j in 1:ny, i in 1:nx
        material = with_target && ctx.eps_inf_true[i, j] == 15.0 ? POLES.target :
                   j >= ctx.layer2_top ? POLES.layer2 : j >= ctx.layer1_top ? POLES.layer1 : nothing
        isnothing(material) && continue
        for p in 1:2
            deps[i, j, p], tau[i, j, p] = material[p]
        end
    end
    return MultiPoleDebyeMedium(deps, tau)
end
truth, host = pole_maps(true), pole_maps(false)
obs = [run_forward_multipole!(c, ctx.eps_inf_true, truth, ctx.sigma_true, w)
       for (c, w) in zip(ctx.configs, ctx.src_waveforms)]
case = only(ARGS)
seconds = @elapsed result = if case == "two_pole"
    run_fwi_multipole(ctx.configs, obs, ctx.src_waveforms, host1[1], host, host1[4], ctx.param_mask;
                      lambda=1.0, max_iter=MAX_ITER, verbose=false, gradient_backend=:checkpointed)
elseif case == "one_pole"
    run_fwi_multisource(ctx.configs, obs, ctx.src_waveforms, host1[1], host.deps[:, :, 1],
                        host.tau[:, :, 1], host1[4], ctx.param_mask; max_iter=MAX_ITER,
                        param_type=:eps_inf, gradient_backend=:checkpointed, lambda=1.0, verbose=false)
else
    error("choose two_pole or one_pole")
end
# Misfit that the forward model of this case has without any target: the
# host model of the case against the two-pole host model.
host_gap = case == "two_pole" ? 0.0 :
    sum(compute_misfit(run_forward!(c, host1[1], host.deps[:, :, 1], host.tau[:, :, 1], host1[4], w),
                       run_forward_multipole!(c, host1[1], host, host1[4], w))
        for (c, w) in zip(ctx.configs, ctx.src_waveforms))
row = (; model=case, iterations=result.n_iter, data_initial=first(result.loss_data_history),
         data_final=last(result.loss_data_history),
         data_reduction_pct=reduction_pct(result.loss_data_history),
         recovery(result.eps_inf_est, ctx.eps_inf_true, host1[1], ctx.param_mask)...,
         host_only_misfit=host_gap, wall_seconds=seconds)
write_rows(joinpath(DATA, "twopole_$(case).csv"), [row];
           comment=provenance() * "; poles $(POLES)")
write_rows(joinpath(DATA, "twopole_$(case)_history.csv"), history_rows(result))
write_rows(joinpath(DATA, "twopole_$(case)_maps.csv"),
    [(; i, j, x_m=cell_x(ctx, i), depth_m=cell_depth(ctx, j), eps_true=ctx.eps_inf_true[i, j],
        eps_host=host1[1][i, j], eps_est=result.eps_inf_est[i, j])
     for j in ctx.inv_y_lo:ctx.inv_y_hi for i in ctx.inv_x_lo:ctx.inv_x_hi])
println(row)
