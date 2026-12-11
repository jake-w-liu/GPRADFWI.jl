# evidence_min_rows: 2091
# evidence_density_justification: each map shows every cell of its inversion window.
# figure_evidence_begin
# figure_outputs: fig_examples_two_targets.pdf
# evidence_min_rows: 8991
# evidence_density_justification: the two maps show every cell of the 111 x 81 window of the two-target scene.
# evidence_sources: two_targets_convergence_maps.csv
# figure_evidence_end
# figure_evidence_begin
# figure_outputs: fig_examples_windows.pdf
# evidence_min_rows: 2091
# evidence_density_justification: the three maps show every cell of the 51 x 41 window of the primary scene.
# evidence_sources: twopole_two_pole_maps.csv, background_wrong_host_maps.csv, background_estimated_host_maps.csv
# figure_evidence_end
# Further 2D inversions: a scene with two targets, a medium with two Debye
# poles, and a host model that is wrong or estimated from the data.
using PlotlySupply
# Figures go to the manuscript, or to the folder figs next to the scripts; GPR_FIGS names another folder.
const FIGS = normpath(get(ENV, "GPR_FIGS", let base = joinpath(@__DIR__, "..", "..")
    isdir(joinpath(base, "paper_revise2")) ? joinpath(base, "paper_revise2", "figs") : joinpath(base, "figs")
end))
mkpath(FIGS)
include("style.jl")
const DX = 0.005

rows(t, keep) = map(v -> v[keep], t)
# One table column as a map over its cells, with cell-centre coordinates.
cells(t, values) = (x=sort(unique(t.x_m)), depth=sort(unique(t.depth_m)) .+ DX / 2, U=field(t.i, t.j, values))
# The horizontal and vertical diameters pass through the outermost selected cell centres.
function outline!(sf, t, isin; row, col)
    k = findall(isin)
    left, right = extrema(t.x_m[k])
    top, bottom = extrema(t.depth_m[k])
    circle!(sf, (left + right) / 2, (top + bottom + DX) / 2, (right - left) / 2;
            row, col, edgecolor="#FFFFFF", dash="dash", linewidth=1)
end
function show_map!(sf, m; col, ylabel=true)
    plot_heatmap!(sf, m.x, m.depth, m.U; row=1, col, colorscale="viridis", crange=(1, 15), coloraxis=:shared,
        origin=:upper, equalar=true, grid=false, xlabel=label("Position"; unit="m"),
        ylabel=ylabel ? label("Depth"; unit="m") : "")
end
colorbar!(sf) = vertical_colorbar!(sf; cells=:all, title=math(raw"\varepsilon_\infty"), ticks=[1, 5, 10, 15])

# The maps of the convergence run cover exactly the rectangular window.
two = table(joinpath(DATA, "two_targets_convergence_maps.csv"))
two_targets = styled() do
    sf = subplots(1, 2; sync=false, width=FULL, height=0.42FULL, horizontal_spacing=0.03, shared_yaxes=true)
    show_map!(sf, cells(two, two.eps_true); col=1)
    show_map!(sf, cells(two, two.eps_est); col=2, ylabel=false)
    for value in (15, 1)
        outline!(sf, two, two.eps_true .== value; row=1, col=2)
    end
    colorbar!(sf)
    tags!(sf, 'a':'b')
    sf
end
math_ticks!(two_targets)
PlotlySupply.relayout!(two_targets; margin_b=44)
savefig(two_targets, joinpath(FIGS, "fig_examples_two_targets.pdf"))

cases = [table(joinpath(DATA, name)) for name in
         ("twopole_two_pole_maps.csv", "background_wrong_host_maps.csv", "background_estimated_host_maps.csv")]
windows = styled() do
    sf = subplots(1, 3; sync=false, width=FULL, height=0.31FULL, horizontal_spacing=0.03, shared_yaxes=true)
    for (col, t) in enumerate(cases)
        show_map!(sf, cells(t, t.eps_est); col, ylabel=col == 1)
        outline!(sf, t, t.eps_true .== 15; row=1, col)
    end
    colorbar!(sf)
    tags!(sf, 'c':'e')
    sf
end
math_ticks!(windows)
PlotlySupply.relayout!(windows; margin_b=44)
savefig(windows, joinpath(FIGS, "fig_examples_windows.pdf"))
