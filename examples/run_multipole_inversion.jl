# julia --project=. examples/run_multipole_inversion.jl [output_directory]
module MultipoleInversionExample

using GPRADFWI
using Enzyme
using LinearAlgebra, Statistics
import GPRADFWI: TraceFit

function survey()
    # Three surface transmitters fit the model, two interleaved transmitters
    # supply genuinely unused observations for prediction error.
    positions = [14, 32, 50, 23, 41]
    configs = [create_config(nx=64, ny=52, dx=0.01, npml=6, fc=550e6,
                             src_ix=sx, src_iy=10, rx_iy=10, rx_ix_list=collect(9:2:55),
                             nt=500) for sx in positions]
    return configs, create_source.(configs)
end

function layered_model(config, host)
    upper_eps, lower_eps, interface_cell, strength = host
    nx, ny = config.nx, config.ny
    eps_inf = ones(nx, ny)
    sigma = zeros(nx, ny)
    deps, tau = zeros(nx, ny, 2), zeros(nx, ny, 2)
    for j in 12:ny, i in 1:nx
        # A finite-width transition lets depth vary continuously during the
        # trace fit. Air has zero conductivity and zero pole strengths.
        t = (1 + tanh((j - interface_cell) / 1.2)) / 2
        eps_inf[i, j] = (1 - t) * upper_eps + t * lower_eps
        sigma[i, j] = (1 - t) * 0.003 + t * 0.011
        deps[i, j, 1] = strength * ((1 - t) * 1.6 + t * 3.0)
        deps[i, j, 2] = strength * ((1 - t) * 1.0 + t * 2.3)
        tau[i, j, 1] = (1 - t) * 0.12e-9 + t * 0.25e-9
        tau[i, j, 2] = (1 - t) * 0.90e-9 + t * 1.60e-9
    end
    return eps_inf, MultiPoleDebyeMedium(deps, tau), sigma
end

function signed_contrast(field, target, ring)
    return mean(field[target]) - mean(field[ring])
end

function coarse_target_basis(mask)
    ix, iy = findall(vec(any(mask; dims=2))), findall(vec(any(mask; dims=1)))
    nx, ny = size(mask)
    # Eight overlapping functions cover the entire search window. Their
    # centers and widths depend only on its extent, independent of the truth.
    wx, wy = (length(ix)-1)/8, (length(iy)-1)/4
    xc = range(first(ix) + wx, last(ix) - wx; length=4)
    yc = range(first(iy) + wy, last(iy) - wy; length=2)
    B = zeros(nx*ny, length(xc)*length(yc))
    selected = findall(mask)
    for (k,(cx,cy)) in enumerate(Iterators.product(xc,yc))
        for cell in selected
            i, j = Tuple(cell)
            B[i + (j-1)*nx,k] = exp(-0.5 * (((i-cx)/wx)^2 + ((j-cy)/wy)^2))
        end
    end
    B ./= max.(sum(B; dims=2), 1.0)
    return B
end

function warmed_measurement(f)
    f()
    samples = map(1:3) do _
        GC.gc()
        run = @timed f()
        return (seconds=run.time, bytes=run.bytes)
    end
    return (seconds=median(s.seconds for s in samples), bytes=median(s.bytes for s in samples))
end

function benchmark_gradient(c, data, source, eps_bg, medium, sigma, mask)
    x = eps_bg[mask]
    function direct()
        g = zeros(length(x))
        _, loss = Enzyme.autodiff(Enzyme.ReverseWithPrimal, multipole_forward_misfit_eps,
                                  Enzyme.Active, Enzyme.Duplicated(x,g), Enzyme.Const(c),
                                  Enzyme.Const(data), Enzyme.Const(source), Enzyme.Const(eps_bg),
                                  Enzyme.Const(medium), Enzyme.Const(sigma), Enzyme.Const(mask))
        return (misfit=loss, gradient=g)
    end
    # The default schedule of the package (`checkpoint_schedule(c, mask; npoles)`).
    block = checkpoint_schedule(c, mask; npoles=size(medium.deps,3)).block_size
    blocks() = checkpointed_gradient(x,c,data,source,eps_bg,medium,sigma,mask)
    reference, candidate = direct(), blocks()
    gradient_error = norm(reference.gradient - candidate.gradient) / norm(reference.gradient)
    gradient_error < 1e-10 || error("checkpointed and direct AD differ by $gradient_error")
    isapprox(reference.misfit, candidate.misfit; rtol=1e-12) || error("checkpointed loss mismatch")
    fwd = warmed_measurement(() -> run_forward_multipole!(c,eps_bg,medium,sigma,source))
    full = warmed_measurement(direct)
    cp = warmed_measurement(blocks)
    return [(nx=c.nx, ny=c.ny, nt=c.nt, n_parameters=length(x), n_receivers=length(c.rx_ix),
             npoles=size(medium.deps,3), block_size=block, repeats=3, julia_version=string(VERSION),
             forward_s=fwd.seconds, direct_gradient_s=full.seconds, checkpoint_gradient_s=cp.seconds,
             forward_julia_allocated_bytes=Int(fwd.bytes), direct_julia_allocated_bytes=Int(full.bytes),
             checkpoint_julia_allocated_bytes=Int(cp.bytes), saved_state_bytes=candidate.stats.checkpoint_bytes,
             replayed_steps=candidate.stats.replayed_steps, gradient_relative_error=gradient_error)]
end

function generate(; max_iter=12, backend=nothing, precision=Float64)
    configs, waves = survey()
    cfg = first(configs)
    true_host = [4.2, 6.4, 32.5, 1.0]
    guessed_host = [4.8, 5.7, 35.5, 0.85]
    eps_true, true_medium, sigma_true = layered_model(cfg, true_host)
    radii2 = [(i - 35)^2 + (j - 23)^2 for i in 1:cfg.nx, j in 1:cfg.ny]
    target = radii2 .<= 4^2
    ring = 5^2 .<= radii2 .<= 7^2
    eps_true[target] .+= 3.5
    mask = falses(cfg.nx, cfg.ny)
    mask[16:49, 15:30] .= true
    observations = [run_forward_multipole!(c, eps_true, true_medium, sigma_true, w)
                    for (c,w) in zip(configs, waves)]
    train, heldout = 1:3, 4:5
    B = coarse_target_basis(mask)
    function trial_model(x)
        eps_host, medium, sigma = layered_model(cfg, @view x[1:4])
        if length(x) > 4
            mul!(vec(eps_host), B, @view(x[5:end]), 1.0, 1.0)
        end
        return eps_host, medium, sigma
    end
    function background_traces(x)
        eps_host, medium, sigma = trial_model(x)
        return reduce(vcat, [vec(run_forward_multipole!(configs[k], eps_host, medium,
                                                        sigma, waves[k])) for k in train])
    end
    calibration_data = reduce(vcat, vec.(observations[train]))
    # Only the gathers estimate these four global quantities. The starting
    # background has no target or target mask.
    scales, lo, hi = [1.,1.,3.,0.2], [2.,3.,25.,0.5], [8.,10.,42.,1.6]
    fit_host, host_loss = TraceFit.fit_traces(background_traces, calibration_data,
                                              guessed_host, scales, lo, hi; max_iter=8)
    # The nuisance functions let non-layered scattering enter calibration.
    # Both fits see the same traces; the later field inversion still has 544
    # independent variables irrespective of the number of coarse functions.
    nb = size(B,2)
    fit_coarse, coarse_loss = TraceFit.fit_traces(background_traces, calibration_data,
        vcat(guessed_host, zeros(nb)), vcat(scales, ones(nb)), vcat(lo, fill(-1.,nb)),
        vcat(hi, fill(10.,nb)); max_iter=8)
    rows = NamedTuple[]
    models = NamedTuple[]
    histories = NamedTuple[]
    truth_contrast = signed_contrast(eps_true, target, ring)
    ref_eps, ref_medium, ref_sigma = layered_model(cfg, guessed_host)
    # Normalize every held-out residual by the same initial prediction error.
    # All samples, including direct arrivals, enter both residuals.
    reference_holdout = sum(compute_misfit(run_forward_multipole!(
        configs[k], ref_eps, ref_medium, ref_sigma, waves[k]), observations[k]) for k in heldout)
    for (name, host) in (("known_host", true_host), ("fixed_wrong_host", guessed_host),
                         ("estimated_host", fit_host), ("estimated_host_and_target", fit_coarse))
        e0, medium, sigma = trial_model(host)
        fit = run_fwi_multipole(configs[train], observations[train], waves[train], e0,
                                medium, sigma, mask; lower_bound=1.0, upper_bound=12.0,
                                lambda=0.05, max_iter, verbose=false, backend, precision)
        lost = sum(compute_misfit(run_forward_multipole!(
            configs[k], fit.eps_inf_est, medium, sigma, waves[k]), observations[k]) for k in heldout)
        estimate_contrast = signed_contrast(fit.eps_inf_est, target, ring)
        row = (case_id=name, nx=cfg.nx, ny=cfg.ny, nt=cfg.nt, n_train=length(train),
               n_test=length(heldout), n_receivers=length(cfg.rx_ix), n_poles=2,
               n_cell_parameters=count(mask), iterations=fit.n_iter,
               n_coarse_target_parameters=length(host)-4,
               upper_eps=host[1], lower_eps=host[2], interface_cell=host[3],
               strength_multiplier=host[4], initial_data_loss=first(fit.loss_data_history),
               final_data_loss=last(fit.loss_data_history),
               data_reduction_pct=100 * (1 - last(fit.loss_data_history)/first(fit.loss_data_history)),
               initial_rmse=sqrt(mean(abs2, e0[mask] .- eps_true[mask])),
               final_rmse=sqrt(mean(abs2, fit.eps_inf_est[mask] .- eps_true[mask])),
               true_contrast=truth_contrast, estimated_contrast=estimate_contrast,
               contrast_recovery_pct=100 * estimate_contrast / truth_contrast,
               heldout_relative_residual=sqrt(lost / reference_holdout))
        push!(rows, row)
        for t in eachindex(fit.loss_history)
            push!(histories, (case_id=name, iteration=t-1, loss=fit.loss_history[t],
                              data=fit.loss_data_history[t], regularization=fit.loss_reg_eps_history[t]))
        end
        for idx in findall(mask)
            push!(models, (case_id=name, x_cell=idx[1], y_cell=idx[2], true_eps=eps_true[idx],
                           initial_eps=e0[idx], estimated_eps=fit.eps_inf_est[idx]))
        end
        println(row)
        flush(stdout)
    end
    host_steps = [(case_id=name, iteration=k-1, data_loss=f)
                  for (name, hist) in (("estimated_host",host_loss), ("estimated_host_and_target",coarse_loss))
                  for (k,f) in enumerate(hist)]
    timings = benchmark_gradient(cfg, first(observations), first(waves), ref_eps, ref_medium, ref_sigma, mask)
    println(first(timings))
    return (; rows, models, histories, host_steps, timings)
end

function main(args=ARGS)
    length(args) <= 1 || throw(ArgumentError("expected at most one output directory"))
    out = isempty(args) ? get(ENV, "GPR_DATADIR", nothing) : only(args)
    result = generate()
    if out !== nothing
        mkpath(out)
        for (filename, table) in (("multipole_inversion_summary", result.rows),
                                  ("multipole_inversion_models", result.models),
                                  ("multipole_inversion_history", result.histories),
                                  ("multipole_host_fit", result.host_steps),
                                  ("multipole_cpu_timings", result.timings))
            open(joinpath(out, filename * ".csv"), "w") do io
                println(io, join(keys(first(table)), ','))
                foreach(row -> println(io, join(values(row), ',')), table)
            end
        end
    end
    return result
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    MultipoleInversionExample.main()
end
