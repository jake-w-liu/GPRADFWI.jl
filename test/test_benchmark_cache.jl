module TestBenchmarkCache

using Test
include(joinpath(@__DIR__, "..", "examples", "benchmark_cache.jl"))

# Keep the collection before each timing, with fixed readings and no waiting.
const readings = [(0.3, 0.5), (0.1, 1.75), (0.2, 0.25)]
function timed_quietly(call::Function)
    seconds, load = popfirst!(readings)
    GC.gc()
    return (; time=seconds, value=call()), load
end

@testset "Cache repetitions release the warm-up and earlier states" begin
    cfg = create_config(nx=14, ny=12, dx=0.01, fc=650e6, npml=2, nt=8,
                        src_ix=6, src_iy=5, rx_ix_list=[6], rx_iy=5)
    fields = WeakRef[]
    live = Int[]
    samples = cache_samples(3) do
        push!(live, count(r -> !isnothing(r.value), fields))
        state, _ = GPRADFWI._wave_workspace(cfg)
        push!(fields, WeakRef(state.Ez))
        return state
    end
    @test length(fields) == 4  # One warm-up, then three accepted samples.
    @test live == [0, 0, 0, 0]
    @test samples == [(0.3, 0.5), (0.1, 1.75), (0.2, 0.25)]
    @test isbitstype(eltype(samples))
end

@testset "Invalid cache settings preserve existing output" begin
    mktempdir() do dir
        path = joinpath(dir, "cache.csv")
        for (reps, limit) in ((0, nothing), (-1, nothing), (1, "NaN"))
            write(path, "previous run")
            withenv("GPR_BENCH_CPU" => nothing, "GPR_BENCH_MAX_OTHER_LOAD" => limit) do
                @test_throws ArgumentError cache_series(path, reps, 0)
                @test read(path, String) == "previous run"
            end
        end
    end
end

end
