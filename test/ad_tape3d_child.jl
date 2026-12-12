# Child process of test_ad_step3d.jl, started with `--threads=1,1`: the rise of the resident
# memory during one 3D gradient, sampled on a thread of its own (see ad_tape_child.jl).
using GPRADFWI, Enzyme
include(joinpath(@__DIR__, "ad_tape_child_sampler.jl"))

dims, npml = (40, 36, 32), (5, 5, 5)
grid = YeeGrid3D(dims...; spacing=0.01, npml)
model = DebyeModel3D(4.0, 0.005; strengths=1.5, relaxation_times=0.3e-9)
mask = falses(dims)
mask[18:23, 16:21, 14:19] .= true
source = YeePoint3D(12, 18, 16, :Ey)
rx = [YeePoint3D(i, 19, 16, :Ey) for i in 14:4:30]
function shot(nt)
    t = collect(0:nt-1)
    wave = 1e-6 .* exp.(-((t .- 15) ./ 5) .^ 2) .* cos.(0.4 .* (t .- 15))
    ei = fill(4.0, dims)
    ei[mask] .+= 0.4
    obs = forward3d(grid, DebyeModel3D(ei, 0.005; strengths=1.5, relaxation_times=0.3e-9), source, rx, wave)
    return wave, obs
end
(sw, so), (lw, lo), (mw, mo) = shot(20), shot(300), shot(60)
ad_gradient3d(grid, model, source, rx, sw, so; mask)
# The native step through Enzyme with every coefficient differentiated, in one block.
function native_sweep(wave, obs)
    G = GPRADFWI
    ctx = G._yee3_prepare(grid, model, nothing, Float64)
    state = G._yee3_state(ctx.backend, ctx.g, 1, Float64)
    src, points = G._r3_inputs(grid, source, rx, wave, obs)
    current = G._yee3_density(wave, prod(grid.spacing), Float64)
    amp, pol = (; ctx.dc.ca, ctx.dc.cb, ctx.dc.cp), (; ctx.dc.c1, ctx.dc.c0, ctx.dc.c2)
    bar = map(group -> map(zero, group), state)
    G._flush_subnormals() do
        Enzyme.autodiff(Enzyme.Reverse, G._ad3_block!, Enzyme.Active, Enzyme.Duplicated(state, bar),
                        Enzyme.Duplicated(amp, map(zero, amp)), Enzyme.Const(pol), Enzyme.Const(ctx.profiles),
                        Enzyme.Const(ctx.g), Enzyme.Const(src), Enzyme.Const(points), Enzyme.Const(current),
                        Enzyme.Const(Matrix(obs)), Enzyme.Const(1), Enzyme.Const(length(current)), Enzyme.Const(zeros(2)),
                        Enzyme.Const(nothing))
    end
end
native_sweep(sw, so)
local result
rise = rise_during(() -> (global result = ad_gradient3d(grid, model, source, rx, lw, lo; mask)))
println("rise ", rise)
println("record ", result.stats.record_bytes)
println("field per step ", prod(dims) * 8 * 300)
println("blocks ", result.stats.nblocks)
# A window of 18 x 18 x 18 voxels, whose record of 300 steps takes 126 MB. It is measured
# before the native sweep, whose freed tape the process could reuse.
large = falses(dims)
large[16:33, 10:27, 9:26] .= true
ad_gradient3d(grid, model, source, rx, sw, so; mask=large)
local wide
println("large rise ", rise_during(() -> (global wide = ad_gradient3d(grid, model, source, rx, lw, lo; mask=large))))
println("large record ", wide.stats.record_bytes)
println("native rise ", rise_during(() -> native_sweep(mw, mo)))
println("native field per step ", prod(dims) * 8 * 60)
