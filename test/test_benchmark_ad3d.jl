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

@testset "The 3D CSV defines the simultaneous-worker statistics" begin
    # An empty set of scales emits just the comments and column names.
    io = IOBuffer()
    compare_ad3d(io, ())
    lines = split(chomp(String(take!(io))), '\n')
    @test length(lines) == 5
    @test lines[5] == AD3D_HEADER
    @test occursin(r"one shot per worker"i, lines[1])
    @test occursin(r"_xK.*references.*ratios.*NaN", lines[2])
    @test occursin(r"_xK.*median.*worker maxima.*minus \(K - 1\)", lines[3])
    @test occursin(r"_xK.*medians.*first worker", lines[4])
end

@testset "The 3D benchmark checks processor assignments before opening the CSV" begin
    withenv("GPR_BENCH_CPU" => nothing, "GPR_BENCH_CPUS" => nothing) do
        args = ["out.csv", "cylinder_together"]
        expected = ("out.csv", (:cylinder_together,))
        @test ad3d_arguments(args) == expected
        @test !haskey(processor_environment(5; together=true), "GPR_BENCH_CPU")
        withenv("GPR_BENCH_CPUS" => "19,18,9,8,7", "GPR_BENCH_MAX_OTHER_LOAD" => "0.5") do
            @test ad3d_arguments(args) == expected
            workers = [processor_environment(i; together=true) for i in 1:5]
            @test [w["GPR_BENCH_CPU"] for w in workers] == ["19","18","9","8","7"]
            @test all(w -> !haskey(w, "GPR_BENCH_MAX_OTHER_LOAD"), workers)
        end
        withenv("GPR_BENCH_CPUS" => "19") do
            @test ad3d_arguments(["cylinder"]) == (nothing, (:cylinder,))
            @test_throws ArgumentError ad3d_arguments(args)
            @test_throws ArgumentError ad3d_arguments(["out.csv"])
        end
        withenv("GPR_BENCH_CPU" => "19") do
            @test_throws ArgumentError ad3d_arguments(args)
        end
        for ids in ("19,18,9,8,19","19,18,9,8,019",",,,,","1,,2,3,4,5","1,2,3,4,-1","1,2,3,4,X")
            withenv("GPR_BENCH_CPUS" => ids) do
                @test_throws ArgumentError ad3d_arguments(args)
                @test_throws ArgumentError processor_environment(5; together=true)
            end
        end
    end
end

@testset "3D scale names cannot overwrite a file" begin
    withenv("GPR_BENCH_CPU" => nothing, "GPR_BENCH_CPUS" => nothing) do
        @test ad3d_arguments(String[]) == (nothing, keys(AD3D_METHODS))
        @test ad3d_arguments(["cylinder"]) == (nothing, (:cylinder,))
        @test ad3d_arguments(["small", "extruded"]) == (nothing, (:small, :extruded))
        @test ad3d_arguments(["out.csv", "cylinder"]) == ("out.csv", (:cylinder,))
        @test ad3d_arguments(["out.csv"]) == ("out.csv", keys(AD3D_METHODS))
        @test_throws ArgumentError ad3d_arguments(["out.csv", "unknown"])
        @test_throws ArgumentError ad3d_arguments(["cylinder", "unknown"])
    end
end


@testset "The native step: schedules, and gradients equal to the hand adjoint" begin
    # The two levels that make the states held and the record of one block fewest.
    for nt in (1, 6, 90, 112, 560, 6750)
        b, s = native_schedule(nt)
        @test b >= 1 && s >= b && s % b == 0
    end
    @test native_schedule(560) == (5, 55)
    p = ad3d_problem(:small)
    nt = length(p.w)
    @test ad3d_schedule(p, "native_two_level") == (native=true, poles=false, block=3, segment=18)
    @test ad3d_schedule(p, "native_block_13") == (native=true, poles=false, block=13, segment=nothing)
    @test ad3d_schedule(p, "native_two_level_8_64") == (native=true, poles=false, block=8, segment=64)
    @test ad3d_schedule(p, "native_one_block_poles") == (native=true, poles=true, block=nt, segment=nothing)
    @test !ad3d_schedule(p, "two_level").native && !ad3d_schedule(p, "block_13_poles").native
    @test_throws ArgumentError native_ad_gradient3d(p.g, p.m, p.src, p.rx, p.w, p.data;
                                                    p.mask, block_size=4, segment_size=6)
    rel(a, b) = norm(a - b) / norm(b)
    for poles in (false, true)
        hand = gradient3d(p.g, p.m, p.src, p.rx, p.w, p.data; p.mask, pole_gradients=poles)
        # One sweep, one level with a short last block, and two levels.
        for (block, segment) in ((nt, nothing), (13, nothing), (3, 18))
            r = native_ad_gradient3d(p.g, p.m, p.src, p.rx, p.w, p.data; p.mask,
                                     block_size=block, segment_size=segment, pole_gradients=poles)
            @test r.misfit ≈ hand.misfit rtol=1e-12
            @test rel(r.gradient.eps_inf, hand.gradient.eps_inf) < 5e-11
            @test rel(r.gradient.sigma, hand.gradient.sigma) < 5e-11
            if poles
                @test rel(reduce(vcat, r.gradient.strengths), reduce(vcat, hand.gradient.strengths)) < 5e-11
                @test rel(reduce(vcat, r.gradient.relaxation_times), reduce(vcat, hand.gradient.relaxation_times)) < 5e-11
            end
            nblocks = cld(nt, block)
            @test r.stats.nblocks == nblocks
            @test r.stats.checkpoints == (isnothing(segment) ? nblocks - 1 : cld(nblocks, segment ÷ block) - 1 + segment ÷ block - 1)
        end
    end
end
end
