module TestPeakMemory

using Test
include(joinpath(@__DIR__, "..", "examples", "peak_memory.jl"))

@testset "Benchmark load limits" begin
    key = "GPR_BENCH_MAX_OTHER_LOAD"
    for (setting, expected) in ((nothing, nothing), ("", nothing), ("0", 0.0), ("0.5", 0.5))
        @test withenv(other_load_limit, key => setting) === expected
    end
    for setting in ("-1", "NaN", "Inf", "bad")
        @test_throws ArgumentError withenv(other_load_limit, key => setting)
    end
    @test withenv(key => nothing) do
        measure_quietly(() -> 42, _ -> error("no limit")) == 42
    end
end

end
