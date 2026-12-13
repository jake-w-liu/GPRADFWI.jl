using Test
include(joinpath(@__DIR__, "..", "data_generation", "band_energy.jl"))

@testset "Pooled DFT energy with a common cutoff" begin
    for n in (15, 16)
        # A constant, one in-band sinusoid, and a weak out-of-band sinusoid.
        # The echo has 3/4 of its energy in the first shot, all within the band.
        tone(k) = [cospi(2k*i/n) for i in 0:n-1, _ in 1:2]
        clean = [tone(0), tone(2) .+ 0.1 .* tone(4)]
        echo = [sqrt(1.5) .* tone(1), sqrt(0.5) .* tone(4)]
        k, d, s, ratio = band_statistics(clean, echo)
        @test k == 2
        # Direct DFT roundoff for these short trigonometric series.
        @test isapprox(d, 1.5 / 1.505; rtol=1e-13)
        @test isapprox(s, 0.75; rtol=1e-13)
        @test isapprox(ratio, 1 / 1.505; rtol=1e-13)
    end
    nyquist = reshape(repeat([1.0,-1.0], 4), :, 1)
    k, d, s, _ = band_statistics([nyquist], [nyquist])
    @test k == 4 && d ≈ 1 && s ≈ 1
    @test_throws "positive energy" band_statistics([nyquist], [zero(nyquist)])
end
