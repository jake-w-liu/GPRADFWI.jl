module TestBenchmarkCheckpointBlocks

using Test
include(joinpath(@__DIR__, "..", "examples", "benchmark_checkpoint_blocks.jl"))

arguments(args, loops=nothing) = withenv("GPR_BLOCK_LOOPS" => loops) do
    checkpoint_block_arguments(args)
end

@testset "Checkpoint loop selection" begin
    args = ["medium", "blocks.csv", "16"]
    @test last(arguments(args)) == [("window", "ad", "16")]
    for loops in ("window", "regions", "cell_tests")
        @test last(arguments(args, " \t$loops ")) == [(loops, "ad", "16")]
    end
    for invalid in ("", "  ", "windwo", "regions,window")
        @test_throws ArgumentError arguments(args, invalid)
    end
end

@testset "One full sweep per default checkpoint series" begin
    scale, path, cases = arguments(String[])
    @test (scale, path) == ("medium", "checkpoint_blocks_medium.csv")
    nt = loop_problem(scale).cfg.nt
    effective = [b == "nt" ? nt : min(parse(Int, b), nt) for (_, _, b) in cases]
    @test effective == [4, 8, 16, 24, 33, 48, 64, 96, 128, 192, 257, nt]
    @test allunique(effective)
    @test last(cases) == ("window", "ad", "nt")
    primary = last(arguments(["primary"]))
    @test last.(primary) == split("4 8 16 24 33 48 64 96 128 192 257 514 nt")
    # Explicit requests may intentionally repeat a sweep in another process.
    requested = ["514", "nt", "16", "auto", "16"]
    @test last.(last(arguments(["medium", "out.csv", requested...]))) == requested
end

@testset "Bad checkpoint arguments fail before dispatch" begin
    for block in ("0", "-4", "bad", "", "1.5")
        @test_throws ArgumentError arguments(["medium", "out.csv", "16", block])
    end
end

end
