using Test

withenv("GPR_DATA" => mktempdir()) do
    include(joinpath(@__DIR__, "..", "data_generation", "common.jl"))
end

@testset "Positive and negative target recovery in a packed window" begin
    host = fill(4.0, 2, 3)
    truth = [8.0 4 1; 4 8 4]
    mask = Bool[1 0 1; 1 1 0]
    targets = ["pipe" => (truth .== 8), "void" => (truth .== 1)]
    score = window_scores(mask, truth, host, targets)
    @test score(truth[mask]).rmse == 0.0
    r = score([6.0, 4, 8, 2.5])
    @test r.rmse == 1.25
    @test (r.pipe_mean, r.pipe_extreme, r.pipe_recovery_pct) == (7.0, 8.0, 75.0)
    @test (r.void_mean, r.void_extreme, r.void_recovery_pct) == (2.5, 2.5, 50.0)
    mask[1, 3] = false
    @test_throws "outside" window_scores(mask, truth, host, targets)
end
