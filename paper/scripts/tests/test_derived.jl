using Test

# A copy of the generator can be checked against the same input tables.
generator = isempty(ARGS) ? joinpath(@__DIR__, "..", "numbers.jl") : abspath(only(ARGS))
mktempdir() do out
    withenv("GPR_PAPER" => out) do
        include(generator)
    end
end

@testset "Ratios from printed quantities" begin
    @test derived(1200, 300) == "4.0"
    @test derived(-1200, 300) == "-4.0"
    @test derived(300, -1200) == "-0.25"
    @test derived(-1.2e6, -1000) == "1{,}200"
    @test derived(0, 3000) == "0"
    @test derived(1.2e-7, 3.0e-8) == "4.0"
    @test derived(2.8, 1.6) == "1.8"
    for sign in (-1, 1)
        @test derived(sign*2.81, 1.6) == (sign < 0 ? "-1.8" : "1.8")
        @test_throws "quoted values" derived(sign*2.79, 1.6)
        @test derived(sign*nextfloat(1.75), 1.; quoted=3) == (sign < 0 ? "-1.8" : "1.8")
        @test_throws "quoted values" derived(sign*prevfloat(1.75), 1.; quoted=3)
    end
    @test derived(1.65, 1.; quoted=3) == "1.6"
    @test_throws DomainError derived(1., 0.)
    @test_throws DomainError derived(Inf, 2.)
    @test_throws "quoted values" derived(594.90802, 154.518639; quoted=3)
    @test derived(594.90802, 154.518639; quoted=4) == "3.9"
    rows = split(Dict(MACROS)["numCostRowsExtruded"], '\n')
    @test length(rows) == 3
    fields = [split(strip(line), " & ") for line in rows]
    for k in 2:3
        # This uses the printed seconds independently of the generator's guard.
        @test fields[k][4] == sig(parse(Float64, fields[k][3]) / parse(Float64, fields[1][3]), 2)
    end
end
