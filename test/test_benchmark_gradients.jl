module TestBenchmarkGradients

using Test
include(joinpath(@__DIR__, "..", "examples", "benchmark_gradients.jl"))

@testset "Survey memory records use one baseline" begin
    if Threads.nthreads(:interactive) > 0 && Threads.nthreads(:default) > 0
        for (pages, expected) in (((120, 125, 175), 175), ((120, 110, 105), 120))
            reads = Threads.Atomic{Int}(0)
            rss() = 4096 * pages[min(3, 1 + Threads.atomic_add!(reads, 1))]
            @test sample_memory(() -> 42; read_rss=rss) == (42, 120*4096, expected*4096)
        end
    end
end

# Also run this file with --project pointing at the previous checkout.
@testset "Matched forward under the active checkout" begin
    ctx = compilation_context()
    init = copy(ctx.e)
    init[ctx.mask] .= ctx.x .+ 0.125
    traces = run_forward!(only(ctx.configs), init, ctx.d, ctx.t, ctx.s, only(ctx.waves))
    expected = sum(abs2, traces - only(ctx.obs)) / 2
    @test expected > 0
    @test survey_evaluation(:forward, ctx, init[ctx.mask], 6).value ≈ expected
end

# Exercise the worker on its small survey without requiring a sampler thread.
benchmark_context(::Val{:tiny}) = compilation_context()
sample_memory(f::Function) = (f(), 0, 0)
const waits = Int[]
const busy = [4.0, 2.0, 1.0]
wait_for_quiet(::Float64; window=5.0, windows=3) = push!(waits, windows)
busy_processors(::NamedTuple, ::NamedTuple) = popfirst!(busy)

function worker_rows(limit, block_size=6)
    withenv("GPR_BENCH_MAX_OTHER_LOAD" => limit, "GPR_BENCH_CPU" => nothing) do
        mktempdir() do dir
            path = joinpath(dir, "survey")
            benchmark_worker(:forward, Val(:tiny), 2, block_size, path)
            deserialize(path).rows
        end
    end
end

@testset "Optional load limit for survey timings" begin
    @test length(worker_rows(nothing, nothing)) == 2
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
