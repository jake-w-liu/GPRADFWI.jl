using Test

@testset "An incomplete seed cannot replace a valid summary" begin
    script = joinpath(@__DIR__, "..", "data_generation", "collect_noise_runs.jl")
    mktempdir() do root
        runs = mkdir(joinpath(root, "noise_runs"))
        write(joinpath(runs, "noise_20dB_seed_1.csv"), "snr_db,seed\n20,1\n")
        dst = joinpath(root, "noise_summary.csv")
        withenv("GPR_DATA"=>root, "GPR_SMOKE"=>nothing) do
            Base.include(Module(), script)
            previous = read(dst)
            for row in ("20", "20,2,3", "20,")
                write(joinpath(runs, "noise_20dB_seed_2.csv"), "snr_db,seed\n$row\n")
                @test_throws LoadError Base.include(Module(), script)
                @test read(dst) == previous
            end
        end
    end
end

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
