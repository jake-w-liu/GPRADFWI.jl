using Test, PlotlySupply

# Interleave the two halves of the profile differently from the usual grid traversal.
input = get(ENV, "GPR_DATA", joinpath(@__DIR__, "..", "..", "data"))
mktempdir() do dir
    for file in ("primary_geometry.csv", "primary_lambda0.1_convergence_maps.csv")
        cp(joinpath(input, file), joinpath(dir, file))
    end
    lines = readlines(joinpath(input, "primary_maps.csv"))
    header = findfirst(line -> !startswith(line, "#") && !isempty(strip(line)), lines)
    perm = vcat(1:header, header+1:2:length(lines), header+2:2:length(lines))
    write(joinpath(dir, "primary_maps.csv"), join(lines[perm], "\n") * "\n")
    withenv("GPR_DATA"=>dir, "GPR_FIGS"=>dir) do
        skip_export(e) = e isa Expr && e.head === :call && first(e.args) === :savefig ? nothing : e
        Base.include(skip_export, Main, joinpath(@__DIR__, "..", "plotting", "fig_primary.jl"))
    end
end

@testset "Primary profiles follow grid order" begin
    traces = profiles_figure.fig.data
    @test [length(t.fields[:x]) for t in traces] == [51,51,51,51,41,41,41,41]
    @test all(t -> all(dx -> isapprox(dx, 0.005; rtol=0, atol=2eps(1.0)), diff(t.fields[:x])), traces)
    @test traces[1].fields[:y][26] == traces[5].fields[:y][21] == 15
end
