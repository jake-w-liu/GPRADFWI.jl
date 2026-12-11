# Child process of test_ad_step.jl, started with `--threads=1,1`: the rise of the resident
# memory during one gradient. Enzyme allocates its tape outside Julia's heap, so only the
# memory of the process shows it; a thread of its own samples it every millisecond.
# The Enzyme sweep of the production step, which tapes the fields, shows that the
# measure sees a tape. Printed: the rises, the record, and the bytes of one field per step.
using GPRADFWI, Enzyme

include(joinpath(@__DIR__, "ad_tape_child_sampler.jl"))

nx, ny, p = 160, 130, 10
mask = falses(nx, ny)
mask[75:84, 60:69] .= true
function shot(nt)
    cfg = create_config(nx=nx, ny=ny, dx=0.01, fc=600e6, npml=p, src_ix=40, src_iy=65,
                        rx_ix_list=collect(30:10:130), rx_iy=70, nt=nt)
    e, d, t, s = fill(4.0, nx, ny), fill(1.5, nx, ny), fill(0.3e-9, nx, ny), fill(0.004, nx, ny)
    truth = copy(e)
    truth[mask] .+= 0.5
    wave = create_source(cfg)
    obs = run_forward!(cfg, truth, d, t, s, wave)
    return (e[mask], cfg, obs, wave, e, d, t, s, mask)
end

# The production step through the generic sweep in one block.
function production_sweep(x, cfg, obs, wave, e, d, t, s, mask)
    G = GPRADFWI
    dc = G._forward_coefficients(cfg, e, d, t, s)
    state, profiles = G._wave_workspace(cfg)
    schedule = checkpoint_schedule(cfg; block_size=cfg.nt)
    return G._checkpoint_blocks(G._wave_step!, state, (; dc.ca, dc.cb, dc.cp), (; dc.c1, dc.c2), profiles,
                                cfg, wave, obs, schedule)
end

short, long, medium = shot(60), shot(1500), shot(200)
checkpointed_gradient(short...)          # compiles the methods of the measured runs
production_sweep(short...)
local result
rise = rise_during(() -> (global result = checkpointed_gradient(long...)))
println("rise ", rise)
println("record ", result.stats.record_bytes)
println("field per step ", nx * ny * 8 * 1500)
println("blocks ", result.schedule.nblocks)
println("production rise ", rise_during(() -> production_sweep(medium...)))
println("production field per step ", nx * ny * 8 * 200)
