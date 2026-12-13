module TestBenchmarkSplit

using Test
include(joinpath(@__DIR__, "..", "examples", "benchmark_split.jl"))

# Local to this module. Subtracting the worker's share (at most one processor)
# leaves the first two samples over the limit and the third within it.
const events = Symbol[]
const busy = [4.0, 4.0, 2.0]
wait_for_quiet(::Float64; kwargs...) = push!(events, :wait)
busy_processors(::NamedTuple, ::NamedTuple) = popfirst!(busy)

@testset "Split AD reverse retries" begin
    function prepare()
        push!(events, :forward)
    end
    function consume()
        push!(events, :reverse)
        return count(==(:forward), events)
    end
    parts = (; ad_forward=prepare, ad_reverse=consume)
    prepare()  # The accepted forward of this repetition.
    run, load = withenv("GPR_BENCH_MAX_OTHER_LOAD" => "2") do
        timed_split_part(parts, :ad_reverse)
    end
    @test events == repeat([:forward, :wait, :reverse], 3)
    @test run.value == 3
    @test 1 <= load <= 2
    @test isempty(busy)
end

end
