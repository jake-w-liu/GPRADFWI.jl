module TestBenchmarkGradients

using Test
include(joinpath(@__DIR__, "..", "examples", "benchmark_gradients.jl"))

# Exercise the worker on its small survey without requiring a sampler thread.
benchmark_context(::Val{:tiny}) = compilation_context()
sample_memory(f::Function) = (f(), 0, 0)
const waits = Int[]
const busy = [4.0, 2.0, 1.0]
wait_for_quiet(::Float64; window=5.0, windows=3) = push!(waits, windows)
busy_processors(::NamedTuple, ::NamedTuple) = popfirst!(busy)

function worker_rows(limit)
    withenv("GPR_BENCH_MAX_OTHER_LOAD" => limit, "GPR_BENCH_CPU" => nothing) do
        mktempdir() do dir
            path = joinpath(dir, "survey")
            benchmark_worker(:forward, Val(:tiny), 2, 6, path)
            deserialize(path).rows
        end
    end
end

@testset "Optional load limit for survey timings" begin
    for limit in (nothing, "")
        rows = worker_rows(limit)
        @test getproperty.(rows, :replicate) == [1, 2]
        @test keys(first(rows)) == (:replicate, :warm_seconds, :gc_seconds, :compilation_seconds, :allocated_bytes)
        @test isempty(waits) && length(busy) == 3
    end
    # Even after subtracting one worker, only the first attempt exceeds two.
    rows = worker_rows("2")
    @test waits == [3, 3, 1]
    @test isempty(busy)
    @test getproperty.(rows, :replicate) == [1, 2]
    @test 1 <= rows[1].other_load_processors <= 2
    @test 0 <= rows[2].other_load_processors <= 1
    @test_throws ArgumentError worker_rows("NaN")
end

end
