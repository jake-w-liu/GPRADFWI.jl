# Shared definitions for the manuscript experiments.
# Run every script with the package as the active project, as the launchers do:
#   julia +1.13.5 --project=$GPR_PACKAGE <script>.jl
using GPRADFWI, LinearAlgebra, Statistics, Random, Printf

const PKG = dirname(dirname(pathof(GPRADFWI)))
# GPR_DATA redirects the output, GPR_MAX_ITER changes the iteration cap and
# GPR_GRADIENT=adjoint replaces the reverse-mode gradient by the hand-derived
# adjoint in the scripts that read GRADIENT. The manuscript uses the defaults.
const DATA_ROOT = normpath(get(ENV, "GPR_DATA", joinpath(@__DIR__, "..", "..", "data")))
# Short runs use a separate tree even when the caller redirects the campaign.
const DATA = haskey(ENV, "GPR_SMOKE") ? joinpath(DATA_ROOT, "smoke") : DATA_ROOT
# An inversion stops when the line search finds no further decrease, or at the cap.
const CAMPAIGN_ITERATIONS = 300
const MAX_ITER = parse(Int, get(ENV, "GPR_MAX_ITER", string(CAMPAIGN_ITERATIONS)))
const GRADIENT = Symbol(get(ENV, "GPR_GRADIENT", "checkpointed"))
mkpath(DATA)

module Primary
include(joinpath(Main.PKG, "examples", "full_domain_problem.jl"))
end

function write_rows(path, rows; comment=nothing)
    header = keys(first(rows))
    dir = mkpath(dirname(abspath(path)))
    # Write beside the destination so the rename publishes a complete table
    # on the same filesystem. A failed write leaves the previous table intact.
    mktemp(dir) do temporary, io
        isnothing(comment) || println(io, "# ", comment)
        println(io, join(header, ','))
        for row in rows
            keys(row) == header || throw(ArgumentError("inconsistent columns for $path"))
            println(io, join(values(row), ','))
        end
        close(io)
        Base.Filesystem.rename(temporary, path)
    end
    return path
end

# The commit of the package checkout, where it is a git repository, read once
# when the package is loaded, so that a commit made during a long run does not
# change the record; "-dirty" marks uncommitted changes. A copy that is not a
# git repository, such as the output of `git archive`, names its commit in
# GPR_PACKAGE_COMMIT.
const PACKAGE_COMMIT = let
    git(args...) = try
        readchomp(pipeline(`git -C $PKG $args`; stderr=devnull))
    catch
        ""
    end
    # Only a checkout whose own top is the package folder names the commit: a copy inside
    # another work tree would otherwise report the commit of that repository.
    canonical(path) = (p = normpath(realpath(path)); Sys.iswindows() ? lowercase(p) : p)
    top = git("rev-parse", "--show-toplevel")
    own = !isempty(top) && ispath(top) && canonical(top) == canonical(PKG)
    commit = own ? git("describe", "--always", "--dirty", "--abbrev=7") : ""
    isempty(commit) ? get(ENV, "GPR_PACKAGE_COMMIT", "unknown") : commit
end
package_commit() = PACKAGE_COMMIT
# Threads in the notation of --threads: default pool, interactive pool.
provenance() = "Julia $VERSION, Enzyme $(pkgversion(GPRADFWI.Enzyme)), GPRADFWI $(pkgversion(GPRADFWI)) " *
               "($(package_commit())), $(Sys.cpu_info()[1].model), " *
               "threads=$(Threads.nthreads(:default)),$(Threads.nthreads(:interactive))"

# TraceFit expects time samples contiguous within each receiver, in shot order.
# Shots on the same grid share the medium coefficients and field workspace.
function packed_traces(configs, waves, maps)
    gathers = run_forward_survey(configs, waves, maps...)
    return reduce(vcat, vec.(gathers))
end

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

# Score the packed parameters of each accepted step. Preselect the window
# once, keeping the same cell order as the full-grid mask.
function window_scores(mask, truth, background, targets)
    goal, host = truth[mask], background[mask]
    regions = map(targets) do (name, cells)
        all(mask[cells]) || error("target $name extends outside the inversion window")
        name => cells[mask]
    end
    return function (params)
        scores = map(regions) do (name, cells)
            r = target_recovery(params, goal, host, cells)
            (Symbol(name, "_mean") => r.target_mean, Symbol(name, "_extreme") => r.target_extreme,
             Symbol(name, "_recovery_pct") => r.contrast_recovery_pct)
        end
        return (; rmse=sqrt(mean(abs2, params .- goal)), Iterators.flatten(scores)...)
    end
end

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

# Two-pole Debye version of the primary scene: (strength, relaxation time) of the two
# poles in each material. The second pole takes a quarter to a third of the pole strength
# of the primary scene, so the static permittivity is unchanged.
const POLES = (layer1=((3.0, 0.3e-9), (1.0, 2.0e-9)), layer2=((9.0, 1.0e-9), (3.0, 5.0e-9)),
               target=((7.0, 0.5e-9), (3.0, 2.5e-9)))
function pole_maps(ctx, with_target)
    deps, tau = zeros(ctx.nx, ctx.ny, 2), zeros(ctx.nx, ctx.ny, 2)
    for j in 1:ctx.ny, i in 1:ctx.nx
        material = with_target && ctx.eps_inf_true[i, j] == 15.0 ? POLES.target :
                   j >= ctx.layer2_top ? POLES.layer2 : j >= ctx.layer1_top ? POLES.layer1 : nothing
        isnothing(material) && continue
        for p in 1:2
            deps[i, j, p], tau[i, j, p] = material[p]
        end
    end
    return MultiPoleDebyeMedium(deps, tau)
end

# Retain the requested budget on every seed. A short run can stop at its
# limit even when other seeds in the same collection ran for 300 iterations.
function noise_result(r, ctx, host, snr, seed, scattered, noise_floor, seconds)
    return (; snr_db=snr, seed, gradient="hand_adjoint",
              scattered_snr_db=10log10(scattered / (2noise_floor)),
              iterations=r.n_iter, iteration_cap=MAX_ITER, data_initial=first(r.loss_data_history),
              data_final=last(r.loss_data_history), noise_floor,
              data_final_over_noise_floor=last(r.loss_data_history) / noise_floor,
              data_reduction_pct=reduction_pct(r.loss_data_history),
              recovery(r.eps_inf_est, ctx.eps_inf_true, host[1], ctx.param_mask)..., wall_seconds=seconds)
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

function convergence_label(scene, lambda, iterations)
    stem = lambda == 1.0 ? scene : "$(scene)_lambda$(lambda)"
    return iterations == CAMPAIGN_ITERATIONS ? stem : "$(stem)_$(iterations)"
end

# Each horizontal electric antenna samples the midpoint of its own Yee edge.
function cylinder_label(mode, lambda, iterations)
    suffix = iterations == CAMPAIGN_ITERATIONS ? "" : "_$(iterations)"
    return "inversion3d_$(mode)_lambda$(lambda)$suffix"
end

function write_cylinder_geometry(path, scene)
    hx, hy, _ = scene.grid.spacing
    function antenna(p, item)
        x_m = (p.ix - 1 + (p.component === :Ex ? 0.5 : 0.0)) * hx
        y_m = (p.iy - 1 + (p.component === :Ey ? 0.5 : 0.0)) * hy
        return (; item, component=String(p.component), x_m, y_m)
    end
    rows = [antenna(p, "source") for p in scene.sources]
    append!(rows, (antenna(p, "receiver") for p in scene.receivers))
    return write_rows(path, rows)
end
