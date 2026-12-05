# figure_generation_joint.jl — Generate figures for joint ε∞ + σ FWI results
#
# Figures:
#   1. fig_results_joint_convergence.pdf          — Convergence history
#   2. fig_results_joint_reconstruction_1d.pdf    — 1D reconstruction (eps + sigma subplots)
#   3. fig_results_joint_reconstruction_2d_eps_*.pdf  — 2D eps_inf maps
#   4. fig_results_joint_reconstruction_2d_sigma_*.pdf — 2D sigma maps
# Explicit publication outputs from interpolated save paths:
#   fig_results_joint_reconstruction_1d_eps.pdf
#   fig_results_joint_reconstruction_1d_sigma.pdf
#   fig_results_joint_reconstruction_2d_eps_true.pdf
#   fig_results_joint_reconstruction_2d_eps_initial.pdf
#   fig_results_joint_reconstruction_2d_eps_estimated.pdf
#   fig_results_joint_reconstruction_2d_sigma_true.pdf
#   fig_results_joint_reconstruction_2d_sigma_initial.pdf
#   fig_results_joint_reconstruction_2d_sigma_estimated.pdf

(VERSION.major, VERSION.minor) == (1, 12) ||
    error("revision figure generation requires Julia 1.12; found Julia $(VERSION)")

using PlotlySupply
import PlotlySupply: savefig
using DelimitedFiles
using Printf

const COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
const DASHES = ["solid", "dash", "dashdot", "dot"]
const IEEE_SINGLE_COL_W = 504
const IEEE_SINGLE_COL_H = 360
const IEEE_DOUBLE_COL_W = 1008

# NOTE ON COLORBAR TITLES: these are plain text with Plotly's <sub> markup,
# deliberately NOT MathJax. A MathJax colorbar title ignores its font size and
# will not rotate with side="right", so it renders horizontally at roughly 3 pt
# on a third-column panel. Plain text honours both the size and the rotation,
# and <sub> gives the same notation. Axis labels and legends keep MathJax --
# they honour size and orientation correctly.
# --- Shared map styling (matches figure_generation.jl convention) -------------
_map_margins(fontsize::Int) = (
    l = round(Int, 72 * (0.5 + 0.5 * fontsize / 12)),
    r = round(Int, 82 * (0.5 + 0.5 * fontsize / 12)),
    t = round(Int, 36 * (0.5 + 0.5 * fontsize / 12)),
    b = round(Int, 62 * (0.5 + 0.5 * fontsize / 12)),
)
function _style_map!(fig; fontsize::Int=12)
    m = _map_margins(fontsize)
    relayout!(fig,
        font=attr(family="Times New Roman, Times, serif", size=fontsize, color="#2F3437"),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        margin=attr(l=m.l, r=m.r, t=m.t, b=m.b))
    return fig
end
# Decade-only tick labels with power-of-ten formatting on logarithmic axes.
function _log_ticks!(fig; x::Bool=false, y::Bool=false)
    if x
        relayout!(fig, xaxis_exponentformat="power", xaxis_showexponent="all", xaxis_dtick=1)
    end
    if y
        relayout!(fig, yaxis_exponentformat="power", yaxis_showexponent="all", yaxis_dtick=1)
    end
    return fig
end

# Three-across (0.33 col) and two-across (0.48 col) panel geometry: on-page type
# size is fontsize * (target width) / (export width).
const THIRD_PANEL_W = 672
const THIRD_PANEL_FONT = 40
const HALF_PANEL_FONT = 24
# Taller canvas for half-column panels: at doubled font the scaled top/bottom
# margins would otherwise leave the plot area squat.
const HALF_PANEL_H = 460

# Half-column (0.48 col) line panels run at double font, so the default
# margins no longer clear the rotated axis title and its tick labels. Scale
# them with the font instead of letting the label clip at the canvas edge.
function _style_half_panel!(fig; fontsize::Int=HALF_PANEL_FONT)
    scale = fontsize / 12
    relayout!(fig,
        font=attr(family="Times New Roman, Times, serif", size=fontsize),
        margin=attr(l=round(Int, 72 * scale), r=round(Int, 30 * scale),
                    t=round(Int, 20 * scale), b=round(Int, 58 * scale)))
    return fig
end

function _map_height(x, y; width::Int=504, fontsize::Int=12)
    m = _map_margins(fontsize)
    plot_w = width - m.l - m.r
    aspect = (maximum(x) - minimum(x)) / (maximum(y) - minimum(y))
    return round(Int, plot_w / aspect + m.t + m.b)
end

datadir = get(ENV, "GPR_DATADIR", joinpath(@__DIR__, "..", "..", "paper", "data"))
figdir  = get(ENV, "GPR_FIGDIR", joinpath(@__DIR__, "..", "..", "paper", "figs"))
mkpath(figdir)

function read_csv(filepath)
    raw = readdlm(filepath, ','; comments=true, comment_char='#')
    if raw[1, 1] isa AbstractString
        raw = raw[2:end, :]
    end
    return raw
end

function read_2d_csv(filepath)
    raw = readdlm(filepath, ','; comments=true, comment_char='#')
    if raw[1, 1] isa AbstractString
        raw = raw[2:end, :]
    end
    x_all = Float64.(raw[:, 1])
    y_all = Float64.(raw[:, 2])
    v_all = Float64.(raw[:, 3])

    x_vec = sort(unique(x_all))
    y_vec = sort(unique(y_all))
    nx_u = length(x_vec)
    ny_u = length(y_vec)

    U = zeros(nx_u, ny_u)
    x_idx = Dict(x => i for (i, x) in enumerate(x_vec))
    y_idx = Dict(y => j for (j, y) in enumerate(y_vec))
    for k in 1:length(x_all)
        i = x_idx[x_all[k]]
        j = y_idx[y_all[k]]
        U[i, j] = v_all[k]
    end
    return x_vec, y_vec, U
end

# ══════════════════════════════════════════════════════════════════════════
# Figure 1: Convergence history (joint vs single-parameter overlay)
# ══════════════════════════════════════════════════════════════════════════
println("Generating fig_results_joint_convergence.pdf ...")
conv_joint = joinpath(datadir, "fwi_joint_convergence.csv")
conv_single = joinpath(datadir, "fwi_large_convergence.csv")

if isfile(conv_joint) && isfile(conv_single)
    raw_j = read_csv(conv_joint)
    iter_j = Float64.(raw_j[:, 1])
    loss_j = Float64.(raw_j[:, 2])

    fig_conv = plot_scatter(iter_j, loss_j;
        xlabel="Iteration", ylabel="Regularized Objective",
        mode="lines+markers", color=COLORS[2], dash=DASHES[2],
        legend=raw"Joint ($\varepsilon_\infty+\sigma$)", linewidth=2, marker_size=3,
        yscale="log")
    _log_ticks!(fig_conv; y=true)

    raw_s = read_csv(conv_single)
    iter_s = Float64.(raw_s[:, 1])
    loss_s = Float64.(raw_s[:, 2])
    plot_scatter!(fig_conv, iter_s, loss_s;
        color=COLORS[1], dash=DASHES[1], mode="lines+markers",
        legend=raw"Single ($\varepsilon_\infty$ only)", linewidth=2, marker_size=3)

    # Legend: topright is least obstructive because the convergence traces fall away from that corner.
    set_legend!(fig_conv; position=:topright)
    savefig(fig_conv, joinpath(figdir, "fig_results_joint_convergence.pdf");
            width=IEEE_SINGLE_COL_W, height=IEEE_SINGLE_COL_H)
    println("  Saved fig_results_joint_convergence.pdf")
else
    println("  SKIPPED (data not found)")
end

# ══════════════════════════════════════════════════════════════════════════
# Figure 2a: 1D reconstruction — eps_inf
# ══════════════════════════════════════════════════════════════════════════
println("Generating fig_results_joint_reconstruction_1d_eps.pdf ...")
recon1d = joinpath(datadir, "fwi_joint_reconstruction_1d.csv")

if isfile(recon1d)
    raw = read_csv(recon1d)
    depth       = Float64.(raw[:, 1])
    eps_true    = Float64.(raw[:, 2])
    eps_init    = Float64.(raw[:, 3])
    eps_est     = Float64.(raw[:, 4])
    sigma_true  = Float64.(raw[:, 5])
    sigma_init  = Float64.(raw[:, 6])
    sigma_est   = Float64.(raw[:, 7])

    # Panel (a): eps_inf — displayed as subfigure, so use larger font
    fig_eps = plot_scatter(depth, eps_true;
        xlabel="Depth [cm]", ylabel=raw"$\varepsilon_\infty\;[-]$",
        mode="lines", color=COLORS[1], dash=DASHES[1],
        legend="True", linewidth=2, fontsize=HALF_PANEL_FONT)
    plot_scatter!(fig_eps, depth, eps_init;
        mode="lines", color=COLORS[3], dash=DASHES[3],
        legend="Initial", linewidth=2)
    plot_scatter!(fig_eps, depth, eps_est;
        mode="lines+markers", color=COLORS[2], dash=DASHES[2],
        legend="Joint FWI", linewidth=2, marker_size=3)
    # Legend: bottomright is least obstructive. The anomaly plateau spans the
    # upper middle of the panel, so both top corners sit on it; the deep corner
    # holds only the flat background level, which is readable elsewhere.
    _style_half_panel!(fig_eps)
    set_legend!(fig_eps; position=:bottomright)
    savefig(fig_eps, joinpath(figdir, "fig_results_joint_reconstruction_1d_eps.pdf");
            width=IEEE_SINGLE_COL_W, height=HALF_PANEL_H)
    println("  Saved fig_results_joint_reconstruction_1d_eps.pdf")

    # Panel (b): sigma
    println("Generating fig_results_joint_reconstruction_1d_sigma.pdf ...")
    # Panel (b): sigma — displayed as subfigure, so use larger font
    fig_sig = plot_scatter(depth, sigma_true .* 1e3;
        xlabel="Depth [cm]", ylabel="Conductivity [mS/m]",
        mode="lines", color=COLORS[1], dash=DASHES[1],
        legend="True", linewidth=2, fontsize=HALF_PANEL_FONT)
    plot_scatter!(fig_sig, depth, sigma_init .* 1e3;
        mode="lines", color=COLORS[3], dash=DASHES[3],
        legend="Initial", linewidth=2)
    plot_scatter!(fig_sig, depth, sigma_est .* 1e3;
        mode="lines+markers", color=COLORS[2], dash=DASHES[2],
        legend="Joint FWI", linewidth=2, marker_size=3)
    # Legend: topright is least obstructive because conductivity variation is concentrated below the shallow interval.
    # Legend: bottomright is least obstructive. The spurious conductivity
    # excursion rises across the upper half of the panel and is the result the
    # figure exists to show, so every top position sits on its crest; the deep
    # corner costs only the flat true/initial levels.
    _style_half_panel!(fig_sig)
    set_legend!(fig_sig; position=:bottomright)
    savefig(fig_sig, joinpath(figdir, "fig_results_joint_reconstruction_1d_sigma.pdf");
            width=IEEE_SINGLE_COL_W, height=HALF_PANEL_H)
    println("  Saved fig_results_joint_reconstruction_1d_sigma.pdf")
else
    println("  SKIPPED (data not found)")
end

# ══════════════════════════════════════════════════════════════════════════
# Figure 3: 2D eps_inf maps (true / initial / estimated)
# ══════════════════════════════════════════════════════════════════════════
println("Generating fig_results_joint_reconstruction_2d_eps.pdf ...")

eps_files = [
    ("true",      joinpath(datadir, "fwi_joint_reconstruction_2d_eps_true.csv")),
    ("initial",   joinpath(datadir, "fwi_joint_reconstruction_2d_eps_initial.csv")),
    ("estimated", joinpath(datadir, "fwi_joint_reconstruction_2d_eps_estimated.csv")),
]

if all(isfile(f) for (_, f) in eps_files)
    # Read all to find shared color range
    all_data = []
    for (tag, fpath) in eps_files
        x, y, U = read_2d_csv(fpath)
        push!(all_data, (tag, x, y, U))
    end
    zmin_e = minimum(minimum(d[4]) for d in all_data) - 0.5
    zmax_e = maximum(maximum(d[4]) for d in all_data) + 0.5

    for (tag, x, y, U) in all_data
        fname = "fig_results_joint_reconstruction_2d_eps_$(tag).pdf"
        fig = plot_heatmap(x, y, U;
            xlabel="x [cm]", ylabel="Depth [cm]",
            colorscale="Viridis", zrange=[zmin_e, zmax_e],
            equalar=true,
            yrange=[maximum(y), minimum(y)])
        fig.data[1].colorbar = attr(title=attr(text="ε<sub>∞</sub> [-]", side="right", font=attr(size=THIRD_PANEL_FONT)))
        _style_map!(fig; fontsize=THIRD_PANEL_FONT)
        savefig(fig, joinpath(figdir, fname); width=THIRD_PANEL_W,
                height=_map_height(x, y; width=THIRD_PANEL_W, fontsize=THIRD_PANEL_FONT))
        println("  Saved $fname")
    end
else
    println("  SKIPPED (data not found)")
end

# ══════════════════════════════════════════════════════════════════════════
# Figure 4: 2D sigma maps (true / initial / estimated)
# ══════════════════════════════════════════════════════════════════════════
println("Generating fig_results_joint_reconstruction_2d_sigma.pdf ...")

sigma_files = [
    ("true",      joinpath(datadir, "fwi_joint_reconstruction_2d_sigma_true.csv")),
    ("initial",   joinpath(datadir, "fwi_joint_reconstruction_2d_sigma_initial.csv")),
    ("estimated", joinpath(datadir, "fwi_joint_reconstruction_2d_sigma_estimated.csv")),
]

if all(isfile(f) for (_, f) in sigma_files)
    all_data_s = []
    for (tag, fpath) in sigma_files
        x, y, U = read_2d_csv(fpath)
        # Convert to mS/m for display
        push!(all_data_s, (tag, x, y, U .* 1e3))
    end
    zmin_s = max(0.0, minimum(minimum(d[4]) for d in all_data_s) - 1.0)
    zmax_s = maximum(maximum(d[4]) for d in all_data_s) + 1.0

    for (tag, x, y, U) in all_data_s
        fname = "fig_results_joint_reconstruction_2d_sigma_$(tag).pdf"
        fig = plot_heatmap(x, y, U;
            xlabel="x [cm]", ylabel="Depth [cm]",
            colorscale="Viridis", zrange=[zmin_s, zmax_s],
            equalar=true,
            yrange=[maximum(y), minimum(y)])
        fig.data[1].colorbar = attr(title=attr(text="σ [mS/m]", side="right", font=attr(size=THIRD_PANEL_FONT)))
        _style_map!(fig; fontsize=THIRD_PANEL_FONT)
        savefig(fig, joinpath(figdir, fname); width=THIRD_PANEL_W,
                height=_map_height(x, y; width=THIRD_PANEL_W, fontsize=THIRD_PANEL_FONT))
        println("  Saved $fname")
    end
else
    println("  SKIPPED (data not found)")
end

println("\n=== Joint inversion figures generated ===")
