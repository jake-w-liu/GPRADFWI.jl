# evidence_min_rows: 2091
# evidence_density_justification: the scene map shows every cell of the 200 x 170 grid, the two zooms every cell of the 51 x 41 window and the profiles one point per window cell.
# figure_evidence_begin
# figure_outputs: fig_primary_maps.pdf
# evidence_min_rows: 34000
# evidence_density_justification: the scene map shows every cell of the 200 x 170 grid and the two zooms every cell of the 51 x 41 window; the antenna positions are drawn from the acquisition geometry.
# evidence_sources: primary_maps.csv
# evidence_aux_sources: primary_geometry.csv
# figure_evidence_end
# figure_evidence_begin
# figure_outputs: fig_primary_profiles.pdf
# evidence_min_rows: 2091
# evidence_density_justification: the profiles take one point per cell of the 51 x 41 window along the row and the column through the target centre, for the true, host and two inverted models.
# evidence_sources: primary_maps.csv, primary_lambda0.1_convergence_maps.csv
# figure_evidence_end
# The primary inversion: scene and acquisition, target and recovered image in
# the inversion window, and profiles through the target centre.
using PlotlySupply
# Figures go to the manuscript, or to the folder figs next to the scripts; GPR_FIGS names another folder.
const FIGS = normpath(get(ENV, "GPR_FIGS", let base = joinpath(@__DIR__, "..", "..")
    isdir(joinpath(base, "paper_revise2")) ? joinpath(base, "paper_revise2", "figs") : joinpath(base, "figs")
end))
mkpath(FIGS)
include("style.jl")
const DX = 0.005

maps = table(joinpath(DATA, "primary_maps.csv"))
# The same inversion with a ten times smaller penalty weight (scripts/exp_convergence.jl).
weak = table(joinpath(DATA, "primary_lambda0.1_convergence_maps.csv"))
weak_at(i, j) = weak.eps_est[only(findall(k -> weak.i[k] == i && weak.j[k] == j, eachindex(weak.i)))]
geometry = table(joinpath(DATA, "primary_geometry.csv"))
centres(v) = sort(unique(v))
inside = findall(==(1), maps.in_window)
pick(item) = findall(==(item), geometry.item)
window = only(pick("window"))
# Column and row of cells through the centre of the target.
column = [k for k in inside if maps.i[k] == 100]
row = [k for k in inside if maps.j[k] == 105]

absorber = only(pick("absorber"))

maps_figure = styled() do
    sf = subplots(1, 3; sync=false, width=FULL, height=0.33FULL, horizontal_spacing=0.03)
    scene = (x=centres(maps.x_m), depth=centres(maps.depth_m) .+ DX / 2, U=field(maps.i, maps.j, maps.eps_true))
    zoom(values) = (x=centres(maps.x_m[inside]), depth=centres(maps.depth_m[inside]) .+ DX / 2,
                    U=field(maps.i[inside], maps.j[inside], values[inside]))
    for (col, m) in enumerate((scene, zoom(maps.eps_true), zoom(maps.eps_ad)))
        plot_heatmap!(sf, m.x, m.depth, m.U; row=1, col, colorscale="viridis", crange=(1, 15),
            coloraxis=:shared, origin=:upper, equalar=true, grid=false,
            xlabel=label("Position"; unit="m"), ylabel=col == 3 ? "" : label("Depth"; unit="m"))
    end
    outline(k; dash) = rectangle!(sf, geometry.x_m[k], geometry.depth_m[k], geometry.x2_m[k], geometry.depth2_m[k];
                                  row=1, col=1, edgecolor="#FFFFFF", dash, linewidth=1)
    outline(window; dash="dash")
    outline(absorber; dash="dot")
    # The caption names the antenna symbols: a legend box would cover a third of this small map.
    plot_scatter!(sf, geometry.x_m[pick("receiver")], geometry.depth_m[pick("receiver")]; row=1, col=1,
        mode="markers", marker_symbol="circle", marker_size=2.5, color="#FFFFFF", showlegend=false)
    plot_scatter!(sf, geometry.x_m[pick("source")], geometry.depth_m[pick("source")]; row=1, col=1,
        mode="markers", marker_symbol="triangle-down", marker_size=6, color=VERMILION, showlegend=false)
    vertical_colorbar!(sf; cells=:all, title=math(raw"\varepsilon_\infty"), ticks=[1, 5, 10, 15])
    tags!(sf, 'a':'c')
    sf
end
math_ticks!(maps_figure)
savefig(maps_figure, joinpath(FIGS, "fig_primary_maps.pdf"))

profiles_figure = styled() do
    sf = subplots(1, 2; sync=false, width=FULL, height=0.43FULL, horizontal_spacing=0.04, shared_yaxes=true)
    names = [math(words("True")), math(words("Host")), math(raw"\lambda=1"), math(raw"\lambda=0.1")]
    curves(k) = [maps.eps_true[k], maps.eps_host[k], maps.eps_ad[k], weak_at.(maps.i[k], maps.j[k])]
    style = (; color=[BLACK, GREY, BLUE, VERMILION], dash=["solid", "dot", "dash", "dashdot"],
             ylabel=label("Permittivity"; symbol=raw"\varepsilon_\infty"))
    plot_scatter!(sf, maps.x_m[row], curves(row); row=1, col=1, showlegend=false,
        xlabel=label("Position"; unit="m"), style...)
    plot_scatter!(sf, maps.depth_m[column] .+ DX / 2, curves(column); row=1, col=2, legend=names,
        xlabel=label("Depth"; unit="m"), style...)
    # The four curves cross every free corner of both panels, so the legend takes one row above them.
    set_legend!(sf; position=:outside_top, ncols=4, frame=false)
    tags!(sf, 'd':'e')
    sf
end
math_ticks!(profiles_figure)
# Reserve the typeset legend's height and room for the rightmost tick label in (e).
PlotlySupply.relayout!(profiles_figure; margin_t=66, margin_b=44, margin_r=12)
savefig(profiles_figure, joinpath(FIGS, "fig_primary_profiles.pdf"))
