using Test

withenv("GPR_DATA"=>mktempdir(), "GPR_MAX_ITER"=>"50") do
    include(joinpath(@__DIR__, "..", "data_generation", "common.jl"))
end

@testset "The seed file records the cap separately from accepted updates" begin
    ctx = (; eps_inf_true=[15.0, 4.0], param_mask=trues(2))
    host = ([4.0, 4.0],)
    r = (; n_iter=20, loss_data_history=[50.0, 30.0], eps_inf_est=[9.5, 4.0])
    row = noise_result(r, ctx, host, 30, 7, 5.0, 2.5)
    @test (row.iterations, row.iteration_cap) == (20, 50)
    # The seed file records no time.
    @test !any(name -> occursin("seconds", String(name)), keys(row))
    @test row.scattered_snr_db == 0.0
    @test row.contrast_recovery_pct == 50.0
    path = write_rows(joinpath(DATA, "seed.csv"), [row])
    header, data = split.(readlines(path), ',')
    @test Dict(zip(header, data))["iteration_cap"] == "50"
end
