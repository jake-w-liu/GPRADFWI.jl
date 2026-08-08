include(joinpath(@__DIR__, "..", "examples", "run_fwi_noisy_multiseed.jl"))

@testset verbose = true "Noisy multi-seed resume helpers" begin
    @test fixed_length_loss_history([4.0, 2.0], 5) == [4.0, 2.0, 2.0, 2.0, 2.0]
    @test_throws ArgumentError fixed_length_loss_history(Float64[], 5)
    @test_throws DimensionMismatch fixed_length_loss_history([3.0, 2.0], 1)
    @test_throws ArgumentError fixed_length_loss_history([3.0, NaN], 3)

    mktempdir() do directory
        clean_path = joinpath(directory, "clean.csv")
        profile = [4.0, 5.0, 6.0]
        save_clean_cache(clean_path, 1.0, 15.0, 14.0, 93.0, 80.0, profile)
        clean = load_clean_cache(clean_path, length(profile))
        @test clean !== nothing
        @test clean.profile == profile
        @test clean.peak_true == 15.0
        @test isnothing(load_clean_cache(clean_path, length(profile) + 1))

        seed_path = joinpath(directory, "seed.csv")
        losses = [10.0, 8.0, 8.0]
        save_seed_cache(seed_path, 40, 14001, 40.1, 12.0, 2.5,
                        15.0, 15.5, 103.0, 20.0, losses, profile)
        seed = load_seed_cache(seed_path, length(losses), length(profile), 40, 14001)
        @test seed !== nothing
        @test seed.loss == losses
        @test seed.profile == profile
        @test isnothing(load_seed_cache(seed_path, length(losses),
                                        length(profile), 30, 13001))

        malformed_path = joinpath(directory, "malformed.csv")
        open(malformed_path, "w") do io
            write(io, "# Per-seed cache (resume aid), SNR=40dB, seed=14001\n")
            write(io, "key,index,value\nloss,1,NaN\n")
        end
        @test isnothing(load_seed_cache(malformed_path, 1, 1, 40, 14001))
    end
end
