using Test

const inputs = joinpath(@__DIR__, "..", "data_generation")
const sandbox = mktempdir()
withenv("GPR_DATA"=>sandbox, "GPR_SMOKE"=>"1", "GPR_MAX_ITER"=>"50") do
    include(joinpath(inputs, "common.jl"))
end

@testset "Reduced runs have distinct output paths" begin
    @test DATA == joinpath(sandbox, "smoke")
    @test cylinder_label("cuda", 0.001, MAX_ITER) == "inversion3d_cuda_lambda0.001_50"
    @test cylinder_label("cuda", 0.001, 300) == "inversion3d_cuda_lambda0.001"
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

@testset "A noise level alone does not start an empty campaign" begin
    cmd = `$(Base.julia_cmd()) --startup-file=no --threads=1,1 --project=$PKG $(joinpath(inputs,"exp_noise.jl")) 10`
    output = IOBuffer()
    failed = run(pipeline(ignorestatus(addenv(cmd,"GPR_DATA"=>sandbox)),stdout=devnull,stderr=output))
    @test !success(failed)
    @test occursin("at least one seed", String(take!(output)))
end
