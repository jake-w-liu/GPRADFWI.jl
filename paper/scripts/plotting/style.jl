# Style shared by the manuscript figures. Run a figure script with
#   julia --project=. fig_<name>.jl
# from this directory. PlotlySupply 2 typesets math through MathJax, which
# needs network access at export.
using PlotlySupply
# Text inside a math label (the hyphen of a compound word, the word spaces) is set by
# MathJax as well, so that every label is in Latin Modern; under a journal preset it would
# follow the serif font of the figure. Colorbar tick labels stay plain text in that font:
# plotly.js 2.35 cannot typeset them, and PlotlySupply draws them as text on purpose.
set_default_mathtext!(true; inherit_text_font=false)

# GPR_DATA redirects the input, as it redirects the output of the experiment scripts.
const DATA = normpath(get(ENV, "GPR_DATA", joinpath(@__DIR__, "..", "..", "data")))
const PX_PER_MM = 96 / 25.4
# Widths in CSS pixels: the journal's single column, its 1.5-column size and
# the text width of the manuscript class, so every figure is placed unscaled.
const SINGLE, WIDE, FULL = 90 * PX_PER_MM, 140 * PX_PER_MM, 165 * PX_PER_MM
const BLUE, VERMILION, GREEN, PURPLE = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
const BLACK, ORANGE, GREY = "#000000", "#E69F00", "#888888"
# Marker sizes of every line figure: filled markers on a line, and open markers without one.
const MARKER, OPEN_MARKER = 5, 6

# The journal preset fixes sizes and line weights. Each label, legend entry,
# annotation and tick label is one math string, so MathJax sets all text in
# Latin Modern; the serif family is only the fallback for untypeset text.
styled(build) = with_style(build, :elsevier; font_family="Times New Roman, Times, serif")

"Words set upright inside a math label."
# A hyphen typed in math mode would be set as a minus sign, and a comma would
# add a space of its own before the word space.
words(text) = raw"\mathit{" * replace(text, " " => raw"\ ", "-" => raw"\text{-}", "," => "{,}") * "}"
"A label made of words, an optional symbol and an optional unit."
function label(text; symbol="", unit="")
    body = words(text)
    isempty(symbol) || (body *= raw"\ " * symbol)
    isempty(unit) || (body *= raw"\ [\mathrm{" * unit * "}]")
    return raw"$" * body * raw"$"
end
math(body) = raw"$" * body * raw"$"

"Typeset the tick labels of every axis and colorbar with MathJax."
function math_ticks!(fig)
    plot = fig isa SubplotFigure ? fig.fig : fig
    updates = Dict{Symbol,Any}()
    for key in keys(plot.layout.fields)
        name = String(key)
        prefix = occursin(r"^[xy]axis\d*$", name) ? name :
                 occursin(r"^coloraxis\d*$", name) ? name * "_colorbar" : continue
        updates[Symbol(prefix, "_tickprefix")] = raw"$"
        updates[Symbol(prefix, "_ticksuffix")] = raw"$"
        # Plotly sets typeset labels of a horizontal axis lower than plain ones; this restores the usual gap.
        startswith(name, "xaxis") && (updates[Symbol(prefix, "_ticklabelstandoff")] = -7)
    end
    PlotlySupply.relayout!(fig; updates...)
    for (k, trace) in enumerate(plot.data)
        haskey(trace.fields, :colorbar) && !haskey(trace.fields, :coloraxis) || continue
        PlotlySupply.restyle!(fig, k; colorbar_tickprefix=raw"$", colorbar_ticksuffix=raw"$")
    end
    return fig
end

"One vertical colorbar for the given cells, with its title along the bar."
vertical_colorbar!(sf; cells, title, ticks=nothing) = shared_colorbar!(sf; cells, title, ticks, title_side=:right)

"A field U[ix, iy] from columns of cell indices and values."
function field(i, j, values)
    io, jo = Int(minimum(i)), Int(minimum(j))
    U = fill(NaN, Int(maximum(i)) - io + 1, Int(maximum(j)) - jo + 1)
    for k in eachindex(values)
        U[Int(i[k]) - io + 1, Int(j[k]) - jo + 1] = values[k]
    end
    return U
end

"Columns of a CSV file with `#` comment lines, as a NamedTuple of vectors."
function table(path)
    lines = filter(l -> !startswith(l, '#') && !isempty(strip(l)), readlines(path))
    names = Symbol.(split(first(lines), ','))
    cells = [split(l, ','; keepempty=true) for l in lines[2:end]]
    for (k, row) in enumerate(cells)
        length(row) == length(names) ||
            error("wrong column count in data row $k of $path: expected $(length(names)), got $(length(row))")
    end
    # A column is numeric when its filled cells are numbers; an empty cell is then NaN.
    function column(k)
        v = [c[k] for c in cells]
        filled = filter(!isempty, v)
        numeric = !isempty(filled) && all(x -> tryparse(Float64, x) !== nothing, filled)
        return numeric ? [isempty(x) ? NaN : parse(Float64, x) for x in v] : String.(v)
    end
    return NamedTuple{Tuple(names)}(Tuple(column(k) for k in eachindex(names)))
end

"Decade ticks written as powers of ten on a logarithmic axis."
decades(lo, hi) = (10.0 .^ (lo:hi), [math("10^{$k}") for k in lo:hi])

"Legend inside one cell on a light box, so entries stay readable over a map."
boxed_legend!(sf; row, col, position) = set_legend!(sf; row, col, position,
    bgcolor="rgba(255,255,255,0.82)", bordercolor="rgba(0,0,0,0.25)", borderwidth=0.5)

"Bold panel tags such as (a), (b) above the top-left corner of each cell."
tags!(sf, letters) = panel_labels!(sf; labels=[math(raw"\mathbf{(" * c * ")}") for c in letters], format="{}")

"Close the frame of every map on its data: where a cell is not of the shape of its map the frame shrinks, and the axes end a hair inside the outer cells, so that no gap is left between the image and the frame."
function tight_maps!(fig; background="#3F4889")
    plot = fig isa SubplotFigure ? fig.fig : fig
    updates = Dict{Symbol,Any}()
    for key in keys(plot.layout.fields)
        occursin(r"^[xy]axis\d*$", String(key)) || continue
        updates[Symbol(key, "_constrain")] = "domain"
        axis = plot.layout.fields[key]
        haskey(axis, :range) || continue
        lo, hi = axis[:range]
        updates[Symbol(key, "_range")] = [lo + 0.002 * (hi - lo), hi - 0.002 * (hi - lo)]
    end
    # The exported image of a map can end a fraction of a pixel inside its frame; with
    # the colour of the host medium behind it, that gap does not show as a white line.
    PlotlySupply.relayout!(fig; plot_bgcolor=background, updates...)
    return fig
end
