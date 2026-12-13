using Test

@testset "Collect only the requested noise campaign" begin
    script = joinpath(@__DIR__, "..", "data_generation", "collect_noise_runs.jl")
    mktempdir() do root
        smoke = joinpath(root, "smoke")
        for (dir, seed) in ((root, 1), (smoke, 2))
            runs = mkpath(joinpath(dir, "noise_runs"))
            write(joinpath(runs, "noise_10dB_seed_$seed.csv"), "snr_db,seed\n10,$seed\n")
        end
        summary = joinpath(root, "noise_summary.csv")
        write(summary, "previous\n")
        withenv("GPR_DATA"=>root, "GPR_SMOKE"=>"1") do
            Base.include(Module(), script)
        end
        @test read(summary, String) == "previous\n"
        @test last(readlines(joinpath(smoke, "noise_summary.csv"))) == "10,2"
        staged = mkpath(joinpath(root, ".gpr-A1b2C3", "smoke"))
        cp(joinpath(smoke, "noise_runs"), joinpath(staged, "noise_runs"))
        withenv("GPR_DATA"=>dirname(staged), "GPR_SMOKE"=>"1") do
            Base.include(Module(), script)
        end
        @test last(readlines(joinpath(staged, "noise_summary.csv"))) == "10,2"
        @test !ispath(joinpath(staged, "smoke"))
        # A direct run with an ordinary parent named smoke still appends smoke.
        nested = mkpath(joinpath(smoke, "smoke"))
        cp(joinpath(root, "noise_runs"), joinpath(nested, "noise_runs"))
        withenv("GPR_DATA"=>smoke, "GPR_SMOKE"=>"") do
            Base.include(Module(), script)
        end
        @test last(readlines(joinpath(nested, "noise_summary.csv"))) == "10,1"
        @test last(readlines(joinpath(smoke, "noise_summary.csv"))) == "10,2"
        withenv("GPR_DATA"=>root, "GPR_SMOKE"=>nothing) do
            Base.include(Module(), script)
        end
        @test last(readlines(summary)) == "10,1"
    end
end
