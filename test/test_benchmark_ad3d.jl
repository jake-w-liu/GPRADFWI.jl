module TestBenchmarkAD3D

using Test
include(joinpath(@__DIR__, "..", "examples", "benchmark_ad3d.jl"))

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
