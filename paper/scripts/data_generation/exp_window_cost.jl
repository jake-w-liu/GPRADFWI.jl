# Cost of the AD gradient and of the hand adjoint for the inversion window of the primary
# problem and for a window over its whole subsurface (Section 3.1): the center shot on one
# thread. Each repetition times the forward solve, the AD gradient and the hand adjoint in
# turn, with the processors that other work kept busy (timed_quietly of the package's
# examples/peak_memory.jl), and a ratio is the median over the repetitions of the ratio
# within one. The launcher sets GPR_BENCH_CPU to the first entry of GPR_BENCH_CPUS.
#   julia --threads=1 --project=<package> exp_window_cost.jl
include("common.jl")
include(joinpath(PKG, "examples", "peak_memory.jl"))
using Statistics
processor = bind_processor()   # the logical processor of the computing thread, or nothing
ctx = Primary.build_full_domain_context()
host = Primary.build_initial_model(ctx)
k = cld(length(ctx.configs), 2)
cfg, obs, wave = ctx.configs[k], ctx.obs_datas_clean[k], ctx.src_waveforms[k]
nx, ny, p = cfg.nx, cfg.ny, cfg.cpml.npml
interior = falses(nx, ny); interior[p+1:nx-p, p+1:ny-p] .= true
windows = [("inversion_window", ctx.param_mask), ("whole_subsurface", interior .& (ctx.eps_inf_true .!= 1.0))]
repetitions = parse(Int, get(ENV, "GPR_BENCH_REPS", "7"))
rows = map(windows) do (name, mask)
    x = host[1][mask]
    schedule = checkpoint_schedule(cfg, mask)
    forward() = run_forward!(cfg, host..., wave)
    ad() = checkpointed_gradient(x, cfg, obs, wave, host..., mask)
    hand() = hand_adjoint_gradient(x, cfg, obs, wave, host..., mask; return_value=true)
    forward(); g = ad(); h = hand()   # compilation
    loads = Float64[]
    seconds = map(1:repetitions) do _
        map((forward, ad, hand)) do f
            run, load = timed_quietly(f)
            push!(loads, load)
            run.time
        end
    end
    ad_over = [s[2] / s[1] for s in seconds]
    hand_over = [s[3] / s[1] for s in seconds]
    (; window=name, nx, ny, nt=cfg.nt, cells=count(mask), grid_share=count(mask) / (nx * ny), repetitions,
       block_size=schedule.block_size, record_bytes=schedule.record_bytes,
       hand_history_bytes=8 * count(mask) * (cfg.nt + 1),
       forward_minimum_seconds=minimum(first.(seconds)),
       paired_ad_over_forward=median(ad_over), ad_over_forward_low=minimum(ad_over), ad_over_forward_high=maximum(ad_over),
       paired_hand_over_forward=median(hand_over), hand_over_forward_low=minimum(hand_over),
       hand_over_forward_high=maximum(hand_over),
       gradient_relative_difference=maximum(abs.(g.gradient .- h.gradient)) / maximum(abs.(h.gradient)),
       other_load_processors=maximum(loads), processor=something(processor, -1))
end
write_rows(joinpath(DATA, "bench", "window_cost_primary.csv"), rows; comment=provenance())
foreach(println, rows)
