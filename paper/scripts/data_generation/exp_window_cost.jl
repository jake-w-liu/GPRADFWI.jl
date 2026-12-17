# Work of the AD gradient and of the hand adjoint for the inversion window of the primary problem and for
# a window over its whole subsurface (Section 3.1): the instructions that the forward solve and both
# gradients of the center shot execute (the package's instruction_count.jl), counted in one process
# with one thread. The blocks of the AD gradient are predicted from blocks of 2 and 4 steps of the
# same window on the first 12 steps of the record (calibrate_blocks!), as in the cost table.
# Set GPR_COUNT_PREDICT=0 to count every block and time step directly.
#   julia --threads=1,0 --project=<package> exp_window_cost.jl
include("common.jl")
include(joinpath(PKG, "examples", "instruction_count.jl"))
using .InstructionCount
load_counter(; hook=GPRADFWI._COUNT_POINT, point=GPRADFWI._count_point)
ctx = Primary.build_full_domain_context()
host = Primary.build_initial_model(ctx)
k = cld(length(ctx.configs), 2)
cfg, obs, wave = ctx.configs[k], ctx.obs_datas_clean[k], ctx.src_waveforms[k]
nx, ny, p = cfg.nx, cfg.ny, cfg.cpml.npml
interior = falses(nx, ny); interior[p+1:nx-p, p+1:ny-p] .= true
windows = [("inversion_window", ctx.param_mask), ("whole_subsurface", interior .& (ctx.eps_inf_true .!= 1.0))]
rows = map(windows) do (name, mask)
    x = host[1][mask]
    schedule = checkpoint_schedule(cfg, mask)
    forward = counted(() -> run_forward!(cfg, host..., wave)).instructions
    ad = try
        if predicting()
            short = GPRADFWI.FDTDConfig(cfg.nx, cfg.ny, cfg.dx, cfg.dy, cfg.dt, 12, cfg.cpml, cfg.source, cfg.rx_ix, cfg.rx_iy)
            calibrate_blocks!(L -> checkpointed_gradient(x, short, obs[1:12, :], wave[1:12], host..., mask; block_size=L),
                              GPRADFWI._POINT_AD_BLOCK_2D)
        end
        counted(() -> checkpointed_gradient(x, cfg, obs, wave, host..., mask))
    finally
        InstructionCount.clear_predictions!()
    end
    hand = counted(() -> hand_adjoint_gradient(x, cfg, obs, wave, host..., mask; return_value=true))
    g, h = ad.value, hand.value
    (; window=name, nx, ny, nt=cfg.nt, cells=count(mask), grid_share=count(mask) / (nx * ny),
       block_size=schedule.block_size, record_bytes=schedule.record_bytes,
       hand_history_bytes=8 * count(mask) * (cfg.nt + 1),
       forward_instructions=forward, ad_instructions=ad.instructions, hand_instructions=hand.instructions,
       ad_over_forward=ad.instructions / forward, hand_over_forward=hand.instructions / forward,
       gradient_relative_difference=maximum(abs.(g.gradient .- h.gradient)) / maximum(abs.(h.gradient)))
end
write_rows(joinpath(DATA, "bench", "window_cost_primary.csv"), rows; comment=provenance())
foreach(println, rows)
