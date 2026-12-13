using Test, Statistics

# Run the production generator in a fresh output folder. The regular data tree
# can be incomplete during regeneration; its unavailable results remain visible.
root = normpath(joinpath(@__DIR__, "..", ".."))
mktempdir() do out
    withenv("GPR_PAPER" => out) do
        include(isempty(ARGS) ? joinpath(root, "scripts", "numbers.jl") : abspath(only(ARGS)))
    end
end

@testset "Manuscript numbers" begin
    @testset "The geometric annulus includes both boundary circles" begin
        # The primary target has radius 10 cells. Its outline and the offsets
        # by three cells define the inclusive integer squared-distance interval.
        m = table(joinpath(DATA, "primary_maps.csv"))
        window = findall(==(1), m.in_window)
        annulus = filter(k -> 7^2 <= (m.i[k] - 100)^2 + (m.j[k] - 105)^2 <= 13^2, window)
        errors = abs2.(m.eps_ad .- m.eps_true)
        macros = Dict(MACROS)
        @test parse(Int, macros["numEdgeCellShare"]) == round(Int, 100 * length(annulus) / length(window))
        @test parse(Int, macros["numEdgeShare"]) == round(Int, 100 * sum(errors[annulus]) / sum(errors[window]))
    end

    @testset "Printed upper bounds include values just above a decimal boundary" begin
        @test pct_up(2 + 1e-10) == "3"
        @test sig_up(0.60000000001) == "0.7"
        @test power(2.0000000001e-10) == raw"$3\times10^{-10}$"
        @test pct_up(2.0) == "2"
        @test sig_up(0.6) == "0.6"
        @test power(1e-10) == raw"$10^{-10}$"
    end

    @testset "A scientific guard fails separately from unavailable data" begin
        @test_throws ErrorException from(() -> error("guard violated"), "numExample")
        @test_throws DomainError from(() -> throw(DomainError(-1)), "numExample")
        from(() -> table(joinpath(tempdir(), "unavailable_numbers_fixture.csv")), "numUnavailable")
        @test last(MACROS) == ("numUnavailable" => placeholder("numUnavailable"))
    end

    @testset "Window path difference covers every shared iteration" begin
        short = convergence("window").t
        long = convergence("window_1500").t
        longer = Dict(zip(long.iteration, long.rmse))
        discrepancy = maximum(abs(r - longer[k]) for (k, r) in zip(short.iteration, short.rmse))
        @test Dict(MACROS)["numWindowPathDifference"] == power(discrepancy)
    end

    @testset "Published intervals enclose the reported runs" begin
        m = Dict(MACROS)
        function encloses(stem, values)
            parse(Float64, m["num" * stem * "Low"]) <= minimum(values) &&
                maximum(values) <= parse(Float64, m["num" * stem * "High"])
        end
        others = [first(inversion3d("cuda_lambda" * weight)) for weight in ("0.0", "0.0002", "0.003")]
        @test encloses("ThreeDOtherRecovery", [r.contrast_recovery_pct for r in others])
        @test encloses("ThreeDOtherRmse", [r.rmse for r in others])
        @test encloses("NoiseQuietRmse", [r.rmse for r in noise_levels() if r.db >= 30])
    end
end
