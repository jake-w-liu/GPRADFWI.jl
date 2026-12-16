module TestBenchmarkGradients

using Test
include(joinpath(@__DIR__, "..", "examples", "benchmark_gradients.jl"))

@testset "Matched forward misfit" begin
    ctx = compilation_context()
    init = copy(ctx.e)
    init[ctx.mask] .= ctx.x .+ 0.125
    traces = run_forward!(only(ctx.configs), init, ctx.d, ctx.t, ctx.s, only(ctx.waves))
    expected = sum(abs2, traces - only(ctx.obs)) / 2
    @test expected > 0
    @test survey_evaluation(:forward, ctx, init[ctx.mask], 6).value ≈ expected
end

# The worker on the small survey of the compilation context.
benchmark_context(::Val{:tiny}) = compilation_context()

@testset "The survey worker repeats each gradient bit for bit" begin
    ctx = compilation_context()
    out = mktempdir() do dir
        map((:hand, :checkpoint)) do method
            path = joinpath(dir, String(method))
            benchmark_worker(method, Val(:tiny), 6, path)
            deserialize(path)
        end
    end
    hand, ad = out
    @test hand.metadata.parameters == ad.metadata.parameters == length(ctx.x)
    @test hand.metadata.shots == length(ctx.configs)
    @test hand.observations_sha256 == ad.observations_sha256 == observation_hash(ctx.obs)
    @test norm(ad.result.gradient - hand.result.gradient) <= 1e-10 * norm(hand.result.gradient)
    @test ad.result.value ≈ hand.result.value rtol=1e-12
    @test isnothing(hand.fd) && isnothing(ad.fd)
    @test_throws ArgumentError survey_evaluation(:unknown, ctx, ctx.x, 6)
end

end
