using Test

const inputs = joinpath(@__DIR__, "..", "data_generation")
const sandbox = mktempdir()
withenv("GPR_DATA"=>sandbox, "GPR_SMOKE"=>nothing) do
    include(joinpath(inputs, "common.jl"))
end

@testset "Interrupted writes preserve campaign tables" begin
    path = joinpath(DATA, "observations.csv")
    write_rows(path, [(;i=1, field=2.0)])
    original = read(path)
    @test_throws ArgumentError write_rows(path, [(;i=1, field=1.0), (;i=2, other=3.0)])
    @test read(path) == original
    @test readdir(DATA) == [basename(path)]
    write_rows(path, [(;i=1, field=3.0), (;i=2, field=4.0)])
    @test readlines(path) == ["i,field", "1,3.0", "2,4.0"]
    @test readdir(DATA) == [basename(path)]
end
