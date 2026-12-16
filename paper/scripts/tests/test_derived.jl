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
    # Rounding the denominator to 2.0 would put 4.9/2.0 at a decimal tie of 2.45.
    @test ratio_display(4.9,1.98) == (a="4.90", b="1.98", ratio="2.5")
    @test ratio_display(4.5,2.0) == (a="4.5", b="2.0", ratio="2.2")
    @test_throws DomainError ratio_display(1,0)
    @test_throws DomainError ratio_display(Inf,2)
    @test_throws "quoted values" ratio_display(prevfloat(2.8),1.6)
    macros = Dict(MACROS)
    primary = split(macros["numCostRowsTwoD"], '\n')
    @test split(primary[2], " & ")[3] == macros["numHandOverForward"]
    @test split(primary[3], " & ")[3] == macros["numAdOverForward"]
    rows = split(Dict(MACROS)["numCostRowsExtruded"], '\n')
    @test length(rows) == 3
    fields = [split(strip(line), " & ") for line in rows]
    @test fields[1][4] == "1"
    # The ratio quoted in the text follows from the forward solves printed in the hand and AD rows.
    @test ratio_digits(fields[3][4], fields[2][4], 2) == macros["numRefAdOverHand"]
    # Instructions are printed to three figures and forward solves to their last printed digit, so each
    # stands for an interval. This uses the printed values independently of the generator's guards: the
    # forward solves of a row must be possible for the instructions printed beside them.
    value(text) = parse(Float64, replace(text, "{,}" => ""))
    @test value("1{,}263") == 1263
    third(x) = 0.5 * 10.0^(floor(Int, log10(x)) - 2)
    last_digit(text) = (m = match(r"\.(\d+)$", text); 0.5 * 10.0^(-(isnothing(m) ? 0 : length(m[1]))))
    forward = value(fields[1][3])
    for k in 2:3
        instructions, solves = value(fields[k][3]), fields[k][4]
        low = max((instructions - third(instructions)) / (forward + third(forward)), value(solves) - last_digit(solves))
        high = min((instructions + third(instructions)) / (forward - third(forward)), value(solves) + last_digit(solves))
        @test low <= high
    end
end
