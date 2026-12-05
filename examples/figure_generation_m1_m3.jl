# figure_generation_m1_m3.jl — Generate figures for M1 and M3 revision experiments
#
# M1 figures (three-way dispersive comparison):
#   1. fig_results_dispersive_comparison_convergence.pdf — Updated with ε_s curve
#
# M3 figures (two-anomaly model):
#   2. fig_results_two_anomaly_convergence.pdf
#   3. fig_results_two_anomaly_reconstruction_2d.pdf (true, initial, estimated)
#   4. fig_results_two_anomaly_reconstruction_1d.pdf (pipe + void slices)
# Explicit publication outputs from interpolated save paths:
#   fig_results_two_anomaly_2d_true.pdf
#   fig_results_two_anomaly_2d_initial.pdf
#   fig_results_two_anomaly_2d_estimated.pdf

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

# --- Shared map styling (matches figure_generation.jl convention) -------------
# NOTE ON COLORBAR TITLES: these are plain text with Plotly's <sub> markup,
# deliberately NOT MathJax. A MathJax colorbar title ignores its font size and
# will not rotate with side="right", so it renders horizontally at roughly 3 pt
# on a third-column panel. Plain text honours both the size and the rotation,
# and <sub> gives the same notation. Axis labels and legends keep MathJax --
# they honour size and orientation correctly.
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
# Plotly's default SI-prefix labels ("10k", "1M") are not journal notation.
function _log_ticks!(fig; x::Bool=false, y::Bool=false)
    if x
        relayout!(fig, xaxis_exponentformat="power", xaxis_showexponent="all", xaxis_dtick=1)
    end
    if y
        relayout!(fig, yaxis_exponentformat="power", yaxis_showexponent="all", yaxis_dtick=1)
    end
    return fig
end

# Panels placed three-across at 0.33\columnwidth; on-page type size is
# fontsize * (target width) / (export width), so this pair lands near 9 pt.
const THIRD_PANEL_W = 672
const THIRD_PANEL_FONT = 40
# Panels placed two-across at 0.48\columnwidth land near 11 pt at fontsize 24.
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
    plot_h = plot_w / aspect
    return round(Int, plot_h + m.t + m.b)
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
# M1: Updated three-way convergence comparison
# ══════════════════════════════════════════════════════════════════════════
println("=== M1: Three-way dispersive comparison ===")

conv_disp = joinpath(datadir, "fwi_large_convergence.csv")
conv_nondisp = joinpath(datadir, "fwi_nondispersive_convergence.csv")
conv_eps_s = joinpath(datadir, "fwi_nondispersive_eps_s_convergence.csv")

if isfile(conv_disp) && isfile(conv_nondisp) && isfile(conv_eps_s)
    raw_d = read_csv(conv_disp)
    raw_n = read_csv(conv_nondisp)
    raw_s = read_csv(conv_eps_s)

    iter_d = Float64.(raw_d[:, 1])
    loss_d = Float64.(raw_d[:, 2])
    iter_n = Float64.(raw_n[:, 1])
    loss_n = Float64.(raw_n[:, 2])
    iter_s = Float64.(raw_s[:, 1])
    loss_s = Float64.(raw_s[:, 2])

    fig_cc = plot_scatter(iter_d, loss_d;
        xlabel="Iteration", ylabel="Regularized Objective",
        mode="lines+markers", color=COLORS[1], dash=DASHES[1],
        legend="Dispersive FWI", linewidth=2, marker_size=4,
        yscale="log")
    _log_ticks!(fig_cc; y=true)

    plot_scatter!(fig_cc, iter_s, loss_s;
        color=COLORS[3], dash=DASHES[3], mode="lines+markers",
        legend=raw"Non-dispersive ($\varepsilon_s$)", linewidth=2, marker_size=4)

    plot_scatter!(fig_cc, iter_n, loss_n;
        color=COLORS[2], dash=DASHES[2], mode="lines+markers",
        legend=raw"Non-dispersive ($\varepsilon_\infty$)", linewidth=2, marker_size=4)

    # Legend: :right is least obstructive. Both non-dispersive traces stall as
    # flat lines across the top of the panel, so topright would sit on them,
    # while the dispersive trace drops to the bottom decade -- leaving the
    # mid-height right-hand band empty.
    set_legend!(fig_cc; position=:right)
    savefig(fig_cc, joinpath(figdir, "fig_results_dispersive_comparison_convergence.pdf");
            width=IEEE_SINGLE_COL_W, height=IEEE_SINGLE_COL_H)
    println("  Saved fig_results_dispersive_comparison_convergence.pdf")

    # Print summary stats for text
    @printf("  Dispersive: J0=%.3e → J_final=%.3e (%.2f%% reduction)\n",
            loss_d[1], loss_d[end], 100.0*(1-loss_d[end]/loss_d[1]))
    @printf("  Non-disp (ε_s): J0=%.3e → J_final=%.3e (%.2f%% reduction)\n",
            loss_s[1], loss_s[end], 100.0*(1-loss_s[end]/loss_s[1]))
    @printf("  Non-disp (ε∞): J0=%.3e → J_final=%.3e (%.2f%% reduction)\n",
            loss_n[1], loss_n[end], 100.0*(1-loss_n[end]/loss_n[1]))
    @printf("  ε_s/dispersive initial ratio: %.1f×\n", loss_s[1]/loss_d[1])
    @printf("  ε∞/dispersive initial ratio: %.1f×\n", loss_n[1]/loss_d[1])
else
    println("  SKIPPED: missing data files")
    isfile(conv_disp) || println("    Missing: $conv_disp")
    isfile(conv_nondisp) || println("    Missing: $conv_nondisp")
    isfile(conv_eps_s) || println("    Missing: $conv_eps_s")
end

# ══════════════════════════════════════════════════════════════════════════
# M3: Two-anomaly model figures
# ══════════════════════════════════════════════════════════════════════════
println("\n=== M3: Two-anomaly model ===")

# Figure M3a: Convergence
conv_two = joinpath(datadir, "fwi_two_anomaly_convergence.csv")
if isfile(conv_two)
    raw_t = read_csv(conv_two)
    iter_t = Float64.(raw_t[:, 1])
    loss_t = Float64.(raw_t[:, 2])

    fig_tc = plot_scatter(iter_t, loss_t;
        xlabel="Iteration", ylabel="Regularized Objective",
        mode="lines+markers", color=COLORS[1], dash=DASHES[1],
        legend="Two-anomaly FWI", linewidth=2, marker_size=4,
        yscale="log")
    _log_ticks!(fig_tc; y=true)
    # Legend: topright is least obstructive because the single convergence trace leaves that corner sparse.
    set_legend!(fig_tc; position=:topright)
    savefig(fig_tc, joinpath(figdir, "fig_results_two_anomaly_convergence.pdf");
            width=IEEE_SINGLE_COL_W, height=IEEE_SINGLE_COL_H)
    println("  Saved fig_results_two_anomaly_convergence.pdf")
    @printf("  J0=%.3e → J_final=%.3e (%.2f%% reduction)\n",
            loss_t[1], loss_t[end], 100.0*(1-loss_t[end]/loss_t[1]))
else
    println("  SKIPPED: $conv_two not found")
end

# Figure M3b: 2D reconstruction (true, initial, estimated)
files_2d = [
    ("true", joinpath(datadir, "fwi_two_anomaly_reconstruction_2d_true.csv")),
    ("initial", joinpath(datadir, "fwi_two_anomaly_reconstruction_2d_initial.csv")),
    ("estimated", joinpath(datadir, "fwi_two_anomaly_reconstruction_2d_estimated.csv")),
]

if all(isfile(f[2]) for f in files_2d)
    for (tag, fpath) in files_2d
        x, y, U = read_2d_csv(fpath)
        fig_2d = plot_heatmap(x, y, U;
            xlabel="x [cm]", ylabel="Depth [cm]",
            colorscale="Viridis", zrange=[1.0, 16.0],
            equalar=true,
            yrange=[maximum(y), minimum(y)])
        fig_2d.data[1].colorbar = attr(title=attr(text="ε<sub>∞</sub> [-]", side="right", font=attr(size=THIRD_PANEL_FONT)))
        _style_map!(fig_2d; fontsize=THIRD_PANEL_FONT)
        savefig(fig_2d, joinpath(figdir, "fig_results_two_anomaly_2d_$(tag).pdf");
                width=THIRD_PANEL_W,
                height=_map_height(x, y; width=THIRD_PANEL_W, fontsize=THIRD_PANEL_FONT))
        println("  Saved fig_results_two_anomaly_2d_$(tag).pdf")
    end
else
    println("  SKIPPED: 2D data not found")
end

# Figure M3c: 1D reconstruction slices (pipe and void)
recon_pipe = joinpath(datadir, "fwi_two_anomaly_reconstruction_1d_pipe.csv")
recon_void = joinpath(datadir, "fwi_two_anomaly_reconstruction_1d_void.csv")

if isfile(recon_pipe) && isfile(recon_void)
    raw_p = read_csv(recon_pipe)
    raw_v = read_csv(recon_void)

    depth_p = Float64.(raw_p[:, 1])
    eps_true_p = Float64.(raw_p[:, 2])
    eps_init_p = Float64.(raw_p[:, 3])
    eps_est_p  = Float64.(raw_p[:, 4])

    depth_v = Float64.(raw_v[:, 1])
    eps_true_v = Float64.(raw_v[:, 2])
    eps_init_v = Float64.(raw_v[:, 3])
    eps_est_v  = Float64.(raw_v[:, 4])

    # Pipe slice
    fig_p = plot_scatter(depth_p, eps_true_p;
        xlabel="Depth [cm]", ylabel=raw"$\varepsilon_\infty\;[-]$",
        mode="lines", color=COLORS[1], dash=DASHES[1],
        legend="True", linewidth=2, fontsize=HALF_PANEL_FONT)
    plot_scatter!(fig_p, depth_p, eps_init_p;
        color=COLORS[3], dash=DASHES[3], mode="lines",
        legend="Initial", linewidth=2)
    plot_scatter!(fig_p, depth_p, eps_est_p;
        color=COLORS[2], dash=DASHES[2], mode="lines+markers",
        legend="Estimated", linewidth=2, marker_size=4)
    # Legend: topright is least obstructive because pipe-slice differences are strongest below the shallow interval.
    _style_half_panel!(fig_p)
    set_legend!(fig_p; position=:topright)
    savefig(fig_p, joinpath(figdir, "fig_results_two_anomaly_1d_pipe.pdf");
            width=IEEE_SINGLE_COL_W, height=HALF_PANEL_H)
    println("  Saved fig_results_two_anomaly_1d_pipe.pdf")

    # Void slice
    fig_v = plot_scatter(depth_v, eps_true_v;
        xlabel="Depth [cm]", ylabel=raw"$\varepsilon_\infty\;[-]$",
        mode="lines", color=COLORS[1], dash=DASHES[1],
        legend="True", linewidth=2, fontsize=HALF_PANEL_FONT)
    plot_scatter!(fig_v, depth_v, eps_init_v;
        color=COLORS[3], dash=DASHES[3], mode="lines",
        legend="Initial", linewidth=2)
    plot_scatter!(fig_v, depth_v, eps_est_v;
        color=COLORS[2], dash=DASHES[2], mode="lines+markers",
        legend="Estimated", linewidth=2, marker_size=4)
    # Legend: topleft is least obstructive. The recovered profile overshoots at
    # both clay steps on the right of the panel, so topright sits on the feature
    # under discussion; the shallow interval holds only the flat background.
    _style_half_panel!(fig_v)
    set_legend!(fig_v; position=:topleft)
    savefig(fig_v, joinpath(figdir, "fig_results_two_anomaly_1d_void.pdf");
            width=IEEE_SINGLE_COL_W, height=HALF_PANEL_H)
    println("  Saved fig_results_two_anomaly_1d_void.pdf")
else
    println("  SKIPPED: 1D data not found")
end

println("\n=== M1/M3 figure generation complete ===")
