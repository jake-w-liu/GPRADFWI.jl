# Shared definitions for the manuscript experiments.
# Run every script with the package as the active project, as the launchers do:
#   julia +1.13 --project=$GPR_PACKAGE <script>.jl
using GPRADFWI, LinearAlgebra, Statistics, Random, Printf

const PKG = dirname(dirname(pathof(GPRADFWI)))
# GPR_DATA redirects the output, GPR_MAX_ITER changes the iteration cap and
# GPR_GRADIENT=adjoint replaces the reverse-mode gradient by the hand-derived
# adjoint in the scripts that read GRADIENT. The manuscript uses the defaults.
const DATA = normpath(get(ENV, "GPR_DATA", joinpath(@__DIR__, "..", "..", "data")))
# An inversion stops when the line search finds no further decrease, or at the cap.
const MAX_ITER = parse(Int, get(ENV, "GPR_MAX_ITER", "300"))
const GRADIENT = Symbol(get(ENV, "GPR_GRADIENT", "checkpointed"))
mkpath(DATA)

module Primary
include(joinpath(Main.PKG, "examples", "full_domain_problem.jl"))
end

function write_rows(path, rows; comment=nothing)
    mkpath(dirname(path))
    open(path, "w") do io
        isnothing(comment) || println(io, "# ", comment)
        println(io, join(keys(first(rows)), ','))
        foreach(r -> println(io, join(values(r), ',')), rows)
    end
    return path
end

# The commit of the package checkout, where it is a git repository, read once
# when the package is loaded, so that a commit made during a long run does not
# change the record; "-dirty" marks uncommitted changes.
const PACKAGE_COMMIT = let commit = try
        readchomp(pipeline(`git -C $PKG describe --always --dirty --abbrev=7`; stderr=devnull))
    catch
        ""
    end
    isempty(commit) ? "unknown" : commit
end
package_commit() = PACKAGE_COMMIT
# Threads in the notation of --threads: default pool, interactive pool.
provenance() = "Julia $VERSION, Enzyme $(pkgversion(GPRADFWI.Enzyme)), GPRADFWI $(pkgversion(GPRADFWI)) " *
               "($(package_commit())), $(Sys.cpu_info()[1].model), " *
               "threads=$(Threads.nthreads(:default)),$(Threads.nthreads(:interactive))"

# Permittivity recovered on the cells of one target, relative to the host.
function target_recovery(est, truth, host, target)
    change = mean(est[target] .- host[target]) / mean(truth[target] .- host[target])
    extreme = mean(truth[target] .- host[target]) > 0 ? maximum(est[target]) : minimum(est[target])
    return (; target_mean=mean(est[target]), target_extreme=extreme,
              contrast_recovery_pct=100change)
end

function recovery(est, truth, host, mask)
    target = mask .& (truth .!= host)
    return (; rmse=sqrt(mean(abs2, (est .- truth)[mask])),
              target_recovery(est, truth, host, target)...)
end

history_rows(r) = [(; iteration=k-1, total=r.loss_history[k], data=r.loss_data_history[k],
                      reg_eps=r.loss_reg_eps_history[k], reg_sigma=r.loss_reg_sigma_history[k],
                      gradient_norm=r.grad_norm_history[k]) for k in eachindex(r.loss_history)]

reduction_pct(h) = 100 * (1 - last(h) / first(h))

# Inversion window that extends well beyond the target of the primary scene
# on every side.
function large_window(ctx)
    mask = falses(size(ctx.param_mask))
    mask[55:145, (ctx.surface_j + 40):(ctx.surface_j + 115)] .= true
    all(mask[ctx.param_mask]) || error("the large window must contain the primary window")
    return mask
end

# A water-filled pipe and an air void in the layered host of the primary scene.
function two_target_scene(ctx, host)
    pipe = (name="pipe", i=70, j=ctx.surface_j + 60, r=10, values=(15.0, 10.0, 0.5e-9, 0.001))
    void = (name="void", i=130, j=ctx.surface_j + 90, r=8, values=(1.0, 0.0, 0.0, 0.0))
    inside(t, i, j) = (i - t.i)^2 + (j - t.j)^2 <= t.r^2
    truth = map(copy, host)
    for t in (pipe, void), j in 1:ctx.ny, i in 1:ctx.nx
        inside(t, i, j) || continue
        for (property, value) in zip(truth, t.values)
            property[i, j] = value
        end
    end
    mask = falses(ctx.nx, ctx.ny)
    mask[45:155, (ctx.surface_j + 35):(ctx.surface_j + 115)] .= true
    cells(t) = [inside(t, i, j) for i in 1:ctx.nx, j in 1:ctx.ny]
    return (; truth, mask, targets=(pipe, void), cells)
end

# White Gaussian noise at a prescribed ratio of trace energy to noise energy.
function noisy(clean, snr_db, rng)
    noise = randn(rng, size(clean))
    noise .*= norm(clean) / (norm(noise) * 10.0^(snr_db / 20))
    return clean .+ noise, noise
end

# Horizontal position of the centre of column i, and depth of the top edge of
# row j below the ground surface. A cell centre is half a cell deeper.
cell_x(ctx, i) = (i - 0.5) * ctx.grid_dx
cell_depth(ctx, j) = (j - ctx.surface_j) * ctx.grid_dx

# Sources, receivers, layer interface and inversion window of the primary scene.
function write_geometry(ctx)
    cfg = first(ctx.configs)
    centre(j) = cell_depth(ctx, j) + ctx.grid_dx / 2
    rows = [(; item="source", x_m=cell_x(ctx, c.source.ix), depth_m=centre(c.source.iy), x2_m=NaN, depth2_m=NaN)
            for c in ctx.configs]
    append!(rows, [(; item="receiver", x_m=cell_x(ctx, i), depth_m=centre(j), x2_m=NaN, depth2_m=NaN)
                   for (i, j) in zip(cfg.rx_ix, cfg.rx_iy)])
    push!(rows, (; item="interface", x_m=0.0, depth_m=cell_depth(ctx, ctx.layer2_top),
                   x2_m=ctx.nx * ctx.grid_dx, depth2_m=cell_depth(ctx, ctx.layer2_top)))
    push!(rows, (; item="window", x_m=(ctx.inv_x_lo - 1) * ctx.grid_dx, depth_m=cell_depth(ctx, ctx.inv_y_lo),
                   x2_m=ctx.inv_x_hi * ctx.grid_dx, depth2_m=cell_depth(ctx, ctx.inv_y_hi + 1)))
    push!(rows, (; item="absorber", x_m=cfg.cpml.npml * ctx.grid_dx, depth_m=cell_depth(ctx, cfg.cpml.npml + 1),
                   x2_m=(ctx.nx - cfg.cpml.npml) * ctx.grid_dx, depth2_m=cell_depth(ctx, ctx.ny - cfg.cpml.npml + 1)))
    write_rows(joinpath(DATA, "primary_geometry.csv"), rows;
               comment="cell size $(ctx.grid_dx) m; grid $(ctx.nx) x $(ctx.ny); $(cfg.nt) steps of $(cfg.dt) s; centre frequency $(cfg.source.fc) Hz")
end
