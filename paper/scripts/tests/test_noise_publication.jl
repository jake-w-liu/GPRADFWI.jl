using Test

@testset "A collector owns only its temporary file" begin
    script = joinpath(@__DIR__, "..", "data_generation", "collect_noise_runs.jl")
    mktempdir() do root
        runs = mkdir(joinpath(root, "noise_runs"))
        write(joinpath(runs, "noise_20dB_seed_1.csv"), "snr_db,seed\n20,1\n")
        dst = joinpath(root, "noise_summary.csv")
        other = dst * ".part"
        write(other, "other worker")
        withenv("GPR_DATA"=>root, "GPR_SMOKE"=>nothing) do
            write(dst, "old")
            Base.include(Module(), script)
            @test last(readlines(dst)) == "20,1"
            @test isfile(other) && read(other, String) == "other worker"
            rm(dst)
            marker = joinpath(mkdir(dst), "keep")
            write(marker, "intact")
            @test_throws LoadError Base.include(Module(), script)
            @test isfile(marker) && read(marker, String) == "intact"
            @test sort(readdir(root)) == ["noise_runs", "noise_summary.csv", "noise_summary.csv.part"]
        end
    end
end
