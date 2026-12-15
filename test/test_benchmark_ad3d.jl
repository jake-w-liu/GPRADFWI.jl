module TestBenchmarkAD3D

using Test
include(joinpath(@__DIR__, "..", "examples", "benchmark_ad3d.jl"))

@testset "The 3D benchmark needs a positive number of repetitions" begin
    for invalid in ("0", "-1", "bad")
        @test_throws ArgumentError ad3d_repetitions(invalid)
    end
    @test ad3d_repetitions("1") == 1
    @test ad3d_repetitions("5") == 5
end

@testset "The 3D trial records the block length actually used" begin
    nt = AD3D_SCALES.small[2]
    @test ad3d_lengths(nt, 128, nothing) == (nt, nothing)
    @test ad3d_lengths(nt, 128, 256) == (nt, nothing)
    @test_throws ArgumentError ad3d_lengths(nt, 128, 224)
    @test ad3d_lengths(560, 13, 91) == (13, 91)
    @test ad3d_lengths(560, 103, nothing) == (103, nothing)
end

@testset "3D scale names cannot overwrite a file" begin
    @test ad3d_arguments(String[]) == (nothing, keys(AD3D_METHODS))
    @test ad3d_arguments(["cylinder"]) == (nothing, (:cylinder,))
    @test ad3d_arguments(["small", "extruded"]) == (nothing, (:small, :extruded))
    @test ad3d_arguments(["out.csv", "cylinder"]) == ("out.csv", (:cylinder,))
    @test ad3d_arguments(["out.csv"]) == ("out.csv", keys(AD3D_METHODS))
    @test_throws ArgumentError ad3d_arguments(["out.csv", "unknown"])
    @test_throws ArgumentError ad3d_arguments(["cylinder", "unknown"])
end

end
