# Use the actual figure objects. PDF export does not affect a shape's coordinates.
using Test, PlotlySupply
mktempdir() do dir
    withenv("GPR_FIGS" => dir) do
        skip_export(e) = e isa Expr && e.head === :call && first(e.args) === :savefig ? nothing : e
        Base.include(skip_export, Main, joinpath(@__DIR__, "..", "plotting", "fig_examples.jl"))
    end
end
@testset "Dashed circles follow the circular target specified on the grid" begin
    # Pipe radius = 10 cells and void radius = 8, at 5 mm per cell.
    for (figure, radii) in ((two_targets, [0.05, 0.04]), (windows, fill(0.05, 3)))
        shapes = figure.fig.layout.fields[:shapes]
        @test length(shapes) == length(radii)
        for (circle, r) in zip(shapes, radii)
            @test (circle[:x1] - circle[:x0]) / 2 ≈ r
            @test (circle[:y1] - circle[:y0]) / 2 ≈ r
        end
    end
end
