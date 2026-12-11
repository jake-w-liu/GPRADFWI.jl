# evidence_min_rows: 35972
# evidence_density_justification: the sections show every voxel of the 46 x 34 x 23 inversion window on three planes through the target, so the extent and the amplitude of the recovered cylinder can be read against its true outline.
# figure_evidence_begin
# figure_outputs: fig_inversion3d_horizontal.pdf, fig_inversion3d_vertical.pdf
# evidence_min_rows: 35972
# evidence_density_justification: the sections show every voxel of the 46 x 34 x 23 inversion window of the GPU run with lambda = 0.001 (the default of GPR_INVERSION3D).
# evidence_sources: inversion3d_cuda_lambda0.001_model.csv
# figure_evidence_end
# 3D inversion of an oblique cylinder: true and inverted permittivity on three sections.
using PlotlySupply
# Figures go to the manuscript, or to the folder figs next to the scripts; GPR_FIGS names another folder.
const FIGS = normpath(get(ENV, "GPR_FIGS", let base = joinpath(@__DIR__, "..", "..")
    isdir(joinpath(base, "paper_revise2")) ? joinpath(base, "paper_revise2", "figs") : joinpath(base, "figs")
end))
mkpath(FIGS)
include("style.jl")
const LABEL = get(ENV, "GPR_INVERSION3D", "cuda_lambda0.001")

m = table(joinpath(DATA, "inversion3d_$(LABEL)_model.csv"))
inside = m.target .== 1
# Voxel planes next to the centre of the target, which lies between two planes on every axis.
plane(index) = ceil(Int, sum(index[inside]) / count(inside))
const I0, J0, K0 = plane(m.i), plane(m.j), plane(m.k)

"A section: the voxels with `fixed == at`, as maps over the coordinates `a` (horizontal) and `b` (vertical)."
function section(fixed, at, ia, ib, a, b)
    keep = findall(==(at), fixed)
    return (; a=sort(unique(a[keep])), b=sort(unique(b[keep])), truth=field(ia[keep], ib[keep], m.eps_true[keep]),
              image=field(ia[keep], ib[keep], m.eps_est[keep]), target=field(ia[keep], ib[keep], m.target[keep]))
end
"Edges between voxels inside and outside the target, as one broken line."
function outline(s)
    xs, ys = Float64[], Float64[]
    da, db = s.a[2] - s.a[1], s.b[2] - s.b[1]
    inside(i, j) = checkbounds(Bool, s.target, i, j) && s.target[i, j] == 1
    edge!(x1, y1, x2, y2) = (append!(xs, (x1, x2, NaN)); append!(ys, (y1, y2, NaN)))
    for i in eachindex(s.a), j in eachindex(s.b)
        inside(i, j) || continue
        left, right, low, high = s.a[i] - da / 2, s.a[i] + da / 2, s.b[j] - db / 2, s.b[j] + db / 2
        inside(i + 1, j) || edge!(right, low, right, high)
        inside(i - 1, j) || edge!(left, low, left, high)
        inside(i, j + 1) || edge!(left, high, right, high)
        inside(i, j - 1) || edge!(left, low, right, low)
    end
    return xs, ys
end
function show_map!(sf, s, values; col, xlabel, ylabel, depth)
    plot_heatmap!(sf, s.a, s.b, values; row=1, col, colorscale="viridis", crange=(1, 15), coloraxis=:shared,
        origin=depth ? :upper : :lower, equalar=true, grid=false, xlabel, ylabel)
    xs, ys = outline(s)
    plot_scatter!(sf, xs, ys; row=1, col, color="#FFFFFF", dash="dash", linewidth=1, showlegend=false)
end
colorbar!(sf) = vertical_colorbar!(sf; cells=:all, title=math(raw"\varepsilon_\infty"), ticks=[1, 5, 10, 15])
x_label, y_label, depth_label = math(raw"x\ [\mathrm{m}]"), math(raw"y\ [\mathrm{m}]"), label("Depth"; unit="m")

level = section(m.k, K0, m.i, m.j, m.x_m, m.y_m)
horizontal = styled() do
    sf = subplots(1, 2; sync=false, width=FULL, height=0.385FULL, horizontal_spacing=0.03, shared_yaxes=true)
    show_map!(sf, level, level.truth; col=1, xlabel=x_label, ylabel=y_label, depth=false)
    show_map!(sf, level, level.image; col=2, xlabel=x_label, ylabel="", depth=false)
    colorbar!(sf)
    tags!(sf, 'a':'b')
    sf
end
math_ticks!(horizontal)
tight_maps!(horizontal)
PlotlySupply.relayout!(horizontal; margin_b=30)
savefig(horizontal, joinpath(FIGS, "fig_inversion3d_horizontal.pdf"))

along_x = section(m.j, J0, m.i, m.k, m.x_m, m.depth_m)
along_y = section(m.i, I0, m.j, m.k, m.y_m, m.depth_m)
vertical = styled() do
    widths = [length(along_x.a), length(along_x.a), length(along_y.a), length(along_y.a)]
    # Every map keeps its own axes, so that each frame closes on its data; the depth axis is labelled once.
    sf = subplots(1, 4; sync=false, width=FULL, height=0.232FULL, horizontal_spacing=0.03, width_ratios=widths)
    show_map!(sf, along_x, along_x.truth; col=1, xlabel=x_label, ylabel=depth_label, depth=true)
    show_map!(sf, along_x, along_x.image; col=2, xlabel=x_label, ylabel="", depth=true)
    show_map!(sf, along_y, along_y.truth; col=3, xlabel=y_label, ylabel="", depth=true)
    show_map!(sf, along_y, along_y.image; col=4, xlabel=y_label, ylabel="", depth=true)
    for col in 1:4
        ticks = col <= 2 ? [0.3, 0.5, 0.7] : [0.3, 0.5]
        xticks!(sf, ticks, [math(string(t)) for t in ticks]; row=1, col)
        yticks!(sf, [0.1, 0.2], col == 1 ? [math("0.1"), math("0.2")] : ["", ""]; row=1, col)
    end
    colorbar!(sf)
    tags!(sf, 'c':'f')
    sf
end
math_ticks!(vertical)
tight_maps!(vertical)
PlotlySupply.relayout!(vertical; margin_b=30)
savefig(vertical, joinpath(FIGS, "fig_inversion3d_vertical.pdf"))
println("sections at i=$(I0), j=$(J0), k=$(K0); depth of the horizontal section ", first(m.depth_m[m.k .== K0]), " m")
