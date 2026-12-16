# evidence_min_rows: 14
# evidence_density_justification: fourteen block lengths in 2D and seven one-level and three two-level schedules in 3D, spaced by factors of about two, place the block length of least memory to within one sample and show how the cost depends on the block length.
# Cost and memory of the AD gradient against the block length of the reverse sweep.
using PlotlySupply
# Figures go to the folder figs next to scripts/; GPR_FIGS names another folder.
const FIGS = normpath(get(ENV, "GPR_FIGS", joinpath(@__DIR__, "..", "..", "figs")))
mkpath(FIGS)
include("style.jl")
const BENCH = joinpath(DATA, "bench")
# A cost is a count of executed instructions divided by that of the forward solve of the same problem,
# and a memory the bytes that the gradient holds (as in scripts/numbers.jl).

# One shot of the primary problem in 2D: the AD gradient for every block length.
two = table(joinpath(BENCH, "blocks_primary.csv"))
ad2 = findall(==("ad"), two.mode)
ad2 = ad2[sortperm(two.block_size[ad2])]
flat = (; blocks=two.block_size[ad2], cost=two.instructions_over_forward[ad2],
          memory=two.held_bytes[ad2] ./ two.state_bytes[ad2], steps=first(two.nt),
          hand=only(two.instructions_over_forward[two.mode .== "hand"]),
          # The record of one step in states, written by the benchmark.
          record=first(two.record_bytes[ad2] ./ two.block_size[ad2]) / first(two.state_bytes[ad2]))

# One shot on the grid of the 3D inversion: one level of blocks (including the default schedule of
# the package, `two_level`, which is one level on this grid), and two levels. The row `checkpointed`
# repeats the block length 24 of `block_24` in another process and is left out. A 3D cost divides by
# the forward solve of the grid of the 3D inversion.
three = table(joinpath(BENCH, "ad3d.csv"))
forward3 = only(three.instructions[(three.scale .== "cylinder") .& (three.method .== "forward")])
grid3 = (three.scale .== "cylinder") .| (three.scale .== "cylinder_blocks")
one_level = findall(grid3 .& (startswith.(three.method, "block_") .| (three.method .== "two_level")) .& (three.segment_size .== 0))
one_level = one_level[sortperm(three.block_size[one_level])]
allunique(three.block_size[one_level]) || error("two one-level 3D rows share a block length")
two_level = findall(grid3 .& startswith.(three.method, "two_level_") .& (three.segment_size .> 0) .&
                    .!endswith.(three.method, "_poles"))
two_level = two_level[sortperm(three.block_size[two_level])]
state = three.state_bytes[first(one_level)]
solid = (; blocks=three.block_size[one_level], cost=three.instructions[one_level] ./ forward3,
           memory=three.held_bytes[one_level] ./ state, steps=first(three.nt[one_level]),
           hand=only(three.instructions[(three.scale .== "cylinder") .& (three.method .== "hand_adjoint")]) / forward3,
           record=first(three.record_bytes[one_level] ./ three.block_size[one_level]) / state)
levels = (; blocks=three.block_size[two_level], cost=three.instructions[two_level] ./ forward3,
            memory=three.held_bytes[two_level] ./ state)
# The record per step is the same in every row of a grid.
all(three.record_bytes[one_level] ./ three.block_size[one_level] .≈ solid.record * state) &&
    all(two.record_bytes[ad2] ./ two.block_size[ad2] .≈ flat.record * first(two.state_bytes[ad2])) ||
    error("the record per step differs between the rows of one grid")

# Memory in states of N_t/B stored states and the record of one block of B steps.
count_of(steps, record, blocks) = steps ./ blocks .+ record .* blocks
span(v) = 10 .^ range(log10(minimum(v)), log10(maximum(v)); length=80)

cost = styled() do
    sf = subplots(1, 2; sync=false, width=FULL, height=0.46FULL, horizontal_spacing=0.11)
    xlabel = label("Block length"; symbol="B")
    top = 1.12 * maximum(vcat(flat.cost, solid.cost, levels.cost))
    # Whole decades around every measured memory.
    memories = vcat(flat.memory, solid.memory, levels.memory)
    low, high = 10.0^floor(log10(minimum(memories))), 10.0^ceil(log10(maximum(memories)))
    extent = [minimum(flat.blocks), maximum(flat.blocks)]
    for (col, key) in ((1, :cost), (2, :memory))
        axis = col == 1 ? (; ylabel=label("Cost in forward solves"), yrange=(0, top)) :
                          (; ylabel=label("Memory in states"), yscale="log", yrange=(low, high))
        plot_scatter!(sf, flat.blocks, getproperty(flat, key); row=1, col, mode="lines+markers", marker_symbol="circle",
            marker_size=MARKER, color=BLUE, dash="solid", legend=math(words("2D, AD")), showlegend=col == 1, xscale="log",
            xlabel, axis...)
        plot_scatter!(sf, solid.blocks, getproperty(solid, key); row=1, col, mode="lines+markers", marker_symbol="square",
            marker_size=MARKER, color=VERMILION, dash="solid", legend=math(words("3D, AD")), showlegend=col == 1)
    end
    # The hand costs can nearly coincide. Keep the 2D reference visible in the gaps of the 3D line.
    plot_scatter!(sf, extent, [flat.hand, flat.hand]; row=1, col=1, color=BLUE, dash="solid",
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
    for (col, key) in ((1, :cost), (2, :memory))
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
# Reserve the two rows of typeset legend entries before the renderer locates the axes. A legend
# that needs more room pushes the axes after plotly.js 2.35 has placed the curves, which then sit
# off their axes by the push; the two rows fit from 90 px, and 100 px leaves room to spare.
PlotlySupply.relayout!(cost; margin_t=100, margin_b=44)
savefig(cost, joinpath(FIGS, "fig_cost.pdf"))
println("record per step: 2D ", round(flat.record; sigdigits=3), " states, 3D ", round(solid.record; sigdigits=3), " states")
