# evidence_min_rows: 14
# evidence_density_justification: 14 pole mismatches per band resolve the linear growth and the sign change of the fitted conductivity contrast, and 301 iterates per cell-by-cell inversion resolve its drift.
# Conductivity contrast of the target when its Debye pole is misassigned:
# fitted on the true support, and in the cell-by-cell inversions.
using PlotlySupply
# Figures go to the manuscript, or to the folder figs next to the scripts; GPR_FIGS names another folder.
const FIGS = normpath(get(ENV, "GPR_FIGS", let base = joinpath(@__DIR__, "..", "..")
    isdir(joinpath(base, "paper_revise2")) ? joinpath(base, "paper_revise2", "figs") : joinpath(base, "figs")
end))
mkpath(FIGS)
include("style.jl")
const MS = 1e3   # S/m to mS/m

sweeps = [("One band", "crosstalk_single_band.csv", BLUE, "solid", "circle"),
          ("Two bands", "crosstalk_dual_band.csv", VERMILION, "dash", "square")]
traces = [("Host pole assumed", "joint_scaled_lambda0_trace.csv", BLUE, "solid"),
          ("True pole assumed", "joint_true_poles_lambda0_trace.csv", GREEN, "dashdot")]
truth = MS * first(table(joinpath(DATA, "crosstalk_single_band.csv")).true_sigma_contrast)
ylabel = label("Conductivity contrast"; unit="mS/m")

figure = styled() do
    sf = subplots(1, 2; sync=false, width=FULL, height=0.4FULL, horizontal_spacing=0.11)
    for (name, file, color, dash, marker_symbol) in sweeps
        t = table(joinpath(DATA, file))
        plot_scatter!(sf, 100 .* t.fraction, MS .* t.fit_sigma_contrast; row=1, col=1, mode="lines+markers",
            marker_symbol, marker_size=MARKER, color, dash, legend=math(words(name)),
            xlabel=label("Pole mismatch"; unit=raw"\%"), ylabel)
    end
    plot_scatter!(sf, [0, 100], [truth, truth]; row=1, col=1, color=BLACK, dash="dot", legend=math(words("True contrast")))
    # In the upper left corner, above the rising curves (about 13 to 15 mS/m at half the mismatch).
    boxed_legend!(sf; row=1, col=1, position=:topleft)
    for (name, file, color, dash) in traces
        t = table(joinpath(DATA, "joint_runs", file))
        plot_scatter!(sf, t.iteration, MS .* t.sigma_contrast; row=1, col=2, color, dash, legend=math(words(name)),
            xlabel=label("Iteration"), ylabel)
    end
    plot_scatter!(sf, [0, 300], [truth, truth]; row=1, col=2, color=BLACK, dash="dot", legend=math(words("True contrast")))
    # Between the two estimates near zero and the true contrast, where no curve runs.
    # Between the curves near zero and the true contrast at -4 mS/m: centred at a third of the
    # height, the box clears the run with the true pole, which rises to +0.5 mS/m.
    boxed_legend!(sf; row=1, col=2, position=(0.97, 0.33))
    set_legend!(sf; row=1, col=2, xanchor="right", yanchor="middle")
    tags!(sf, 'a':'b')
    sf
end
math_ticks!(figure)
PlotlySupply.relayout!(figure; margin_b=44)
savefig(figure, joinpath(FIGS, "fig_crosstalk.pdf"))
