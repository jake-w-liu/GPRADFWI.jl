module TestBenchmarkCheckpointBlocks

using Test
include(joinpath(@__DIR__, "..", "examples", "benchmark_checkpoint_blocks.jl"))

arguments(args, loops=nothing) = withenv("GPR_BLOCK_LOOPS" => loops) do
    checkpoint_block_arguments(args)
end

@testset "Sampler warms on the small grid before the first full solve" begin
    sizes = Int[]
    callbacks = DataType[]
    work(n) = (push!(sizes, n); n^2)
    function sample(f)
        push!(callbacks, typeof(f))
        return f(), length(callbacks)
    end
    @test first_loop_sample(work, 12, 1028, sample) == (1028^2, 2)
    @test sizes == [12, 1028]
    @test allequal(callbacks)
end

@testset "Checkpoint loop selection" begin
    args = ["medium", "blocks.csv", "1", "16"]
    @test last(arguments(args)) == [("window", "ad", "16")]
    for loops in ("window", "regions", "cell_tests")
        @test last(arguments(args, " \t$loops ")) == [(loops, "ad", "16")]
    end
    for invalid in ("", "  ", "windwo", "regions,window")
        @test_throws ArgumentError arguments(args, invalid)
    end
end

@testset "One full sweep per default checkpoint series" begin
    scale, path, reps, cases = arguments(String[])
    @test (scale, path, reps) == ("medium", "checkpoint_blocks_medium.csv", 3)
    nt = loop_problem(scale).cfg.nt
    effective = [b == "nt" ? nt : min(parse(Int, b), nt) for (_, _, b) in cases]
    @test effective == [4, 8, 16, 24, 33, 48, 64, 96, 128, 192, 257, nt]
    @test allunique(effective)
    @test last(cases) == ("window", "ad", "nt")
    primary = last(arguments(["primary"]))
    @test last.(primary) == split("4 8 16 24 33 48 64 96 128 192 257 514 nt")
    # Explicit requests may intentionally repeat a sweep in another process.
    requested = ["514", "nt", "16", "auto", "16"]
    @test last.(last(arguments(["medium", "out.csv", "5", requested...]))) == requested
end

@testset "Bad checkpoint arguments fail before dispatch" begin
    for n in ("0", "-1")
        @test_throws ArgumentError arguments(["primary", "out.csv", n])
    end
    for block in ("0", "-4", "bad", "")
        @test_throws ArgumentError arguments(["medium", "out.csv", "1", "16", block])
    end
end

end
