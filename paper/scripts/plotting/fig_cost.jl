# evidence_min_rows: 20
# evidence_density_justification: fourteen block lengths in 2D and seven one-level and four two-level schedules in 3D, spaced by factors of about two, place the block length of least memory to within one sample and show how the run time depends on the block length.
# Time and peak memory of the AD gradient against the block length of the reverse sweep.
using PlotlySupply
# Figures go to the manuscript; GPR_FIGS names another folder.
const FIGS = normpath(get(ENV, "GPR_FIGS", joinpath(@__DIR__, "..", "..", "paper_revise2", "figs")))
include("style.jl")
const BENCH = joinpath(DATA, "bench")
median(v) = (s = sort(v); n = length(s); isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2)

# One shot of the primary problem in 2D: the AD gradient for every block length. Each row
# times the forward solve and the hand adjoint in its own process.
two = table(joinpath(BENCH, "blocks_primary.csv"))
ad2 = findall(==("ad"), two.mode)
ad2 = ad2[sortperm(two.block_size[ad2])]
flat = (; blocks=two.block_size[ad2], time=two.time_over_own_forward[ad2],
          memory=two.peak_memory_rise_bytes[ad2] ./ two.state_bytes[ad2], steps=first(two.nt),
          hand=median(two.hand_adjoint_seconds[ad2] ./ two.own_forward_seconds[ad2]))
# The record of one step in states, from the single sweep (the last row).
flat_record = last(flat.memory) / flat.steps

# One shot on the grid of the 3D inversion: one level of blocks, and two levels.
three = table(joinpath(BENCH, "ad3d.csv"))
grid3 = (three.scale .== "cylinder") .| (three.scale .== "cylinder_blocks")
one_level = findall(grid3 .& (startswith.(three.method, "block_") .| (three.method .== "checkpointed")))
one_level = one_level[sortperm(three.block_size[one_level])]
two_level = findall(grid3 .& startswith.(three.method, "two_level") .& .!endswith.(three.method, "_poles") .&
                    .!endswith.(three.method, "_x5"))
two_level = two_level[sortperm(three.block_size[two_level])]
state = three.state_bytes[first(one_level)]
per_forward(k) = three.median_seconds[k] ./ three.own_forward_seconds[k]
solid = (; blocks=three.block_size[one_level], time=per_forward(one_level),
           memory=three.peak_memory_rise_bytes[one_level] ./ state, steps=first(three.nt[one_level]),
           hand=median(three.hand_adjoint_seconds[one_level] ./ three.own_forward_seconds[one_level]))
levels = (; blocks=three.block_size[two_level], time=per_forward(two_level),
            memory=three.peak_memory_rise_bytes[two_level] ./ state)
# The record of one step in states: slope of the memory beyond the stored states against the block length.
beyond = (three.peak_memory_rise_bytes[one_level] .- three.restart_bytes[one_level]) ./ state
centred = solid.blocks .- sum(solid.blocks) / length(solid.blocks)
solid_record = sum(centred .* beyond) / sum(abs2, centred)

count_of(steps, record, blocks) = steps ./ blocks .+ record .* blocks
span(v) = 10 .^ range(log10(minimum(v)), log10(maximum(v)); length=80)

cost = styled() do
    sf = subplots(1, 2; sync=false, width=FULL, height=0.46FULL, horizontal_spacing=0.12)
    xlabel = label("Block length"; symbol="B")
    top = 1.12 * maximum(vcat(flat.time, solid.time, levels.time))
    extent = [minimum(flat.blocks), maximum(flat.blocks)]
    for (col, key) in ((1, :time), (2, :memory))
        axis = col == 1 ? (; ylabel=label("Time in forward solves"), yrange=(0, top)) :
                          # The axis reaches 2e4 states so that the legend lies above the curves.
                          (; ylabel=label("Peak memory in states"), yscale="log", yrange=(20, 2e4))
        plot_scatter!(sf, flat.blocks, getproperty(flat, key); row=1, col, mode="lines+markers", marker_symbol="circle",
            marker_size=5, color=BLUE, dash="solid", legend=math(words("2D, AD")), xscale="log", xlabel, axis...)
        plot_scatter!(sf, solid.blocks, getproperty(solid, key); row=1, col, mode="lines+markers", marker_symbol="square",
            marker_size=5, color=VERMILION, dash="solid", legend=math(words("3D, AD, one level")))
        plot_scatter!(sf, levels.blocks, getproperty(levels, key); row=1, col, mode="markers",
            marker_symbol="diamond-open", marker_size=7, color=VERMILION, legend=math(words("3D, AD, two levels")))
    end
    # The hand adjoints are labelled at the left end of their lines, where the panel is
    # empty, which leaves the bottom right to the legend of the AD curves.
    plot_scatter!(sf, extent, [flat.hand, flat.hand]; row=1, col=1, color=BLUE, dash="dash",
        legend=math(words("2D, hand adjoint")), showlegend=false)
    plot_scatter!(sf, extent, [solid.hand, solid.hand]; row=1, col=1, color=VERMILION, dash="dash",
        legend=math(words("3D, hand adjoint")), showlegend=false)
    annotate!(sf, first(extent), max(flat.hand, solid.hand), math(words("Hand adjoints")); row=1, col=1,
        showarrow=false, anchor=:bottomleft, offset=(0, 2), units=:pt)
    for (name, d, record, color) in (("2D,", flat, flat_record, BLUE), ("3D,", solid, solid_record, VERMILION))
        blocks = span(d.blocks)
        plot_scatter!(sf, blocks, count_of(d.steps, record, blocks); row=1, col=2, color, dash="dot",
            legend=math(words(name) * raw"\ N_t/B+rB"))
    end
    ticks = [2, 8, 32, 128, 512]
    for col in 1:2
        xticks!(sf, ticks, [math(string(t)) for t in ticks]; row=1, col)
    end
    yticks!(sf, decades(1, 4)...; row=1, col=2)
    # One legend in each panel, where its curves leave room: in (a) at the bottom
    # right, above the hand adjoints; in (b) at the top left.
    subplot_legends!(sf; frame=false)
    set_legend!(sf; row=1, col=1, position=:bottomright, inset=(0.02, 0.09))
    set_legend!(sf; row=1, col=2, position=:topleft)
    tags!(sf, 'a':'b')
    sf
end
math_ticks!(cost)
PlotlySupply.relayout!(cost; margin_b=44)
savefig(cost, joinpath(FIGS, "fig_cost.pdf"))
println("2D record r = ", round(flat_record; sigdigits=3), " states; 3D record r = ", round(solid_record; sigdigits=3), " states")
