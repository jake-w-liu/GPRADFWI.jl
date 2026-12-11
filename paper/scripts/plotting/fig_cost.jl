# evidence_min_rows: 16
# evidence_density_justification: fourteen block lengths in 2D and seven one-level and three two-level schedules in 3D, spaced by factors of about two, place the block length of least memory to within one sample and show how the run time depends on the block length.
# Time and memory of the AD gradient against the block length of the reverse sweep.
using PlotlySupply
# Figures go to the manuscript, or to the folder figs next to the scripts; GPR_FIGS names another folder.
const FIGS = normpath(get(ENV, "GPR_FIGS", let base = joinpath(@__DIR__, "..", "..")
    isdir(joinpath(base, "paper_revise2")) ? joinpath(base, "paper_revise2", "figs") : joinpath(base, "figs")
end))
mkpath(FIGS)
include("style.jl")
const BENCH = joinpath(DATA, "bench")
median(v) = (s = sort(v); n = length(s); isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2)
# A time is the median over the repetitions of a row of its ratio to the forward solve timed in
# the same repetition (as in scripts/numbers.jl), whose two calls share the load of the moment.

# One shot of the primary problem in 2D: the AD gradient for every block length. Each row
# times the forward solve and the hand adjoint in its own process.
two = table(joinpath(BENCH, "blocks_primary.csv"))
ad2 = findall(==("ad"), two.mode)
ad2 = ad2[sortperm(two.block_size[ad2])]
flat = (; blocks=two.block_size[ad2], time=two.paired_over_forward[ad2],
          memory=two.peak_memory_rise_bytes[ad2] ./ two.state_bytes[ad2], steps=first(two.nt),
          hand=only(two.paired_over_forward[two.mode .== "hand"]),
          # The record of one step in states, written by the benchmark.
          record=first(two.record_bytes[ad2] ./ two.block_size[ad2]) / first(two.state_bytes[ad2]))

# One shot on the grid of the 3D inversion: one level of blocks (including the default schedule of
# the package, `two_level`, which is one level on this grid), and two levels. The row `checkpointed`
# repeats the block length 24 of `block_24` in another process and is left out.
three = table(joinpath(BENCH, "ad3d.csv"))
grid3 = (three.scale .== "cylinder") .| (three.scale .== "cylinder_blocks")
one_level = findall(grid3 .& (startswith.(three.method, "block_") .| (three.method .== "two_level")) .& (three.segment_size .== 0))
one_level = one_level[sortperm(three.block_size[one_level])]
allunique(three.block_size[one_level]) || error("two one-level 3D rows share a block length")
two_level = findall(grid3 .& startswith.(three.method, "two_level_") .& (three.segment_size .> 0) .&
                    .!endswith.(three.method, "_poles") .& .!endswith.(three.method, "_x5"))
two_level = two_level[sortperm(three.block_size[two_level])]
state = three.state_bytes[first(one_level)]
solid = (; blocks=three.block_size[one_level], time=three.paired_over_forward[one_level],
           memory=three.peak_memory_rise_bytes[one_level] ./ state, steps=first(three.nt[one_level]),
           hand=only(three.paired_over_forward[(three.scale .== "cylinder") .& (three.method .== "hand_adjoint")]),
           record=first(three.record_bytes[one_level] ./ three.block_size[one_level]) / state)
levels = (; blocks=three.block_size[two_level], time=three.paired_over_forward[two_level],
            memory=three.peak_memory_rise_bytes[two_level] ./ state)
# The record per step is the same in every row of a grid.
all(three.record_bytes[one_level] ./ three.block_size[one_level] .≈ solid.record * state) &&
    all(two.record_bytes[ad2] ./ two.block_size[ad2] .≈ flat.record * first(two.state_bytes[ad2])) ||
    error("the record per step differs between the rows of one grid")
println("largest load of the rest of the machine during the plotted rows: ",
        maximum(vcat(two.other_load_processors[ad2], three.other_load_processors[vcat(one_level, two_level)])), " processors")

# Memory in states of N_t/B stored states and the record of one block of B steps.
count_of(steps, record, blocks) = steps ./ blocks .+ record .* blocks
span(v) = 10 .^ range(log10(minimum(v)), log10(maximum(v)); length=80)

cost = styled() do
    sf = subplots(1, 2; sync=false, width=FULL, height=0.46FULL, horizontal_spacing=0.11)
    xlabel = label("Block length"; symbol="B")
    top = 1.12 * maximum(vcat(flat.time, solid.time, levels.time))
    # Whole decades around every measured memory.
    memories = vcat(flat.memory, solid.memory, levels.memory)
    low, high = 10.0^floor(log10(minimum(memories))), 10.0^ceil(log10(maximum(memories)))
    extent = [minimum(flat.blocks), maximum(flat.blocks)]
    for (col, key) in ((1, :time), (2, :memory))
        axis = col == 1 ? (; ylabel=label("Time in forward solves"), yrange=(0, top)) :
                          (; ylabel=label("Memory in states"), yscale="log", yrange=(low, high))
        plot_scatter!(sf, flat.blocks, getproperty(flat, key); row=1, col, mode="lines+markers", marker_symbol="circle",
            marker_size=MARKER, color=BLUE, dash="solid", legend=math(words("2D, AD")), showlegend=col == 1, xscale="log",
            xlabel, axis...)
        plot_scatter!(sf, solid.blocks, getproperty(solid, key); row=1, col, mode="lines+markers", marker_symbol="square",
            marker_size=MARKER, color=VERMILION, dash="solid", legend=math(words("3D, AD, one level")), showlegend=col == 1)
    end
    # The hand adjoints, as dashed lines in the colors of their AD curves.
    plot_scatter!(sf, extent, [flat.hand, flat.hand]; row=1, col=1, color=BLUE, dash="dash",
        legend=math(words("2D, hand adjoint")))
    plot_scatter!(sf, extent, [solid.hand, solid.hand]; row=1, col=1, color=VERMILION, dash="dash",
        legend=math(words("3D, hand adjoint")))
    for (name, d, color) in (("2D,", flat, BLUE), ("3D,", solid, VERMILION))
        blocks = span(d.blocks)
        plot_scatter!(sf, blocks, count_of(d.steps, d.record, blocks); row=1, col=2, color, dash="dot",
            legend=math(words(name) * raw"\ N_t/B+BR/S"))
    end
    # The two-level points last: the legend fills column by column, so each column pairs
    # one kind of curve in 2D and 3D, and the two-level points take the last column.
    for (col, key) in ((1, :time), (2, :memory))
        plot_scatter!(sf, levels.blocks, getproperty(levels, key); row=1, col, mode="markers",
            marker_symbol="diamond-open", marker_size=OPEN_MARKER, color=VERMILION, legend=math(words("3D, AD, two levels")),
            showlegend=col == 1)
    end
    ticks = [2, 8, 32, 128, 512]
    for col in 1:2
        xticks!(sf, ticks, [math(string(t)) for t in ticks]; row=1, col)
    end
    yticks!(sf, decades(round(Int, log10(low)), round(Int, log10(high)))...; row=1, col=2)
    # The curves cross every free corner of both panels; place the legend above them.
    set_legend!(sf; position=:outside_top, ncols=4, frame=false)
    tags!(sf, 'a':'b')
    sf
end
math_ticks!(cost)
# Reserve the three rows of typeset legend entries before the renderer locates the axes.
PlotlySupply.relayout!(cost; margin_t=112, margin_b=44)
savefig(cost, joinpath(FIGS, "fig_cost.pdf"))
println("record per step: 2D ", round(flat.record; sigdigits=3), " states, 3D ", round(solid.record; sigdigits=3), " states")
