using Test

withenv("GPR_DATA"=>mktempdir(), "GPR_MAX_ITER"=>"50") do
    include(joinpath(@__DIR__, "..", "data_generation", "common.jl"))
end

@testset "The convergence campaign keeps its filenames under a shorter default" begin
    @test convergence_label("window", 1.0, MAX_ITER) == "window_50"
    @test convergence_label("window", 1.0, 300) == "window"
    @test convergence_label("window", 1.0, 1500) == "window_1500"
    @test convergence_label("primary", 0.1, MAX_ITER) == "primary_lambda0.1_50"
    @test convergence_label("primary", 0.1, 300) == "primary_lambda0.1"
end
