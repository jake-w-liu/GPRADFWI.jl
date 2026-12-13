# Noise seeds for the primary inversion.
# Arguments: comma-separated noise levels in dB, then seed numbers.
# The noise level is set against the energy of the whole recorded gather,
# which the direct wave dominates. The ratio to the scattered field is recorded.
# The sixty inversions use the hand-derived adjoint: its gradient equals the
# reverse-mode gradient to rounding error and the two lead to the same model
# (exp_primary.jl), at a fraction of the cost.
length(ARGS) >= 2 || error("supply comma-separated noise levels in dB and at least one seed")
levels = parse.(Int, split(ARGS[1], ','))
seeds = parse.(Int, ARGS[2:end])
include("common.jl")
ctx = Primary.build_full_domain_context()
host = Primary.build_initial_model(ctx)
scattered = sum(k -> sum(abs2, ctx.obs_datas_clean[k] .-
    run_forward!(ctx.configs[k], host..., ctx.src_waveforms[k])), eachindex(ctx.configs))
for seed in seeds, snr in levels
    rng = MersenneTwister(100_000 * snr + seed)
    pairs = [noisy(d, snr, rng) for d in ctx.obs_datas_clean]
    obs, noise = first.(pairs), last.(pairs)
    floor = sum(n -> 0.5 * sum(abs2, n), noise)
    seconds = @elapsed r = run_fwi_multisource(
        ctx.configs, obs, ctx.src_waveforms, host..., ctx.param_mask;
        max_iter=MAX_ITER, param_type=:eps_inf, gradient_backend=:adjoint,
        lambda=1.0, verbose=false)
    row = (; snr_db=snr, seed, gradient="hand_adjoint", scattered_snr_db=10log10(scattered / sum(n -> sum(abs2, n), noise)),
             iterations=r.n_iter, data_initial=first(r.loss_data_history),
             data_final=last(r.loss_data_history), noise_floor=floor,
             data_final_over_noise_floor=last(r.loss_data_history) / floor,
             data_reduction_pct=reduction_pct(r.loss_data_history),
             recovery(r.eps_inf_est, ctx.eps_inf_true, host[1], ctx.param_mask)..., wall_seconds=seconds)
    write_rows(joinpath(DATA, "noise_runs", "noise_$(snr)dB_seed_$(seed).csv"), [row]; comment=provenance())
    println(row)
end
