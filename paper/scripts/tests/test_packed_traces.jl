using Test

withenv("GPR_DATA" => mktempdir()) do
    include(joinpath(@__DIR__, "..", "data_generation", "common.jl"))
end

@testset "Packed predictions preserve shot, channel and sample order" begin
    configs = [create_config(nx=32, ny=32, dx=0.005, fc=f, npml=5, src_ix=i, src_iy=10,
                             rx_iy=10, rx_ix_list=[16, 13, 16], nt=36)
               for f in (500e6, 900e6) for i in (13, 16, 20)]
    waves = [create_source(c) for c in configs]
    model = map(x -> fill(x, 32, 32), (4.0, 4.0, 0.3e-9, 0.005))
    model[1][15:17, 12:14] .= 15.0
    for ids in (1:1, 1:3, 1:6, [1, 3, 4, 6])
        expected = Float64[]
        for k in ids
            append!(expected, vec(run_forward!(configs[k], model..., waves[k])))
        end
        actual = packed_traces(configs[ids], waves[ids], model)
        @test actual == expected
        actual ./= sqrt(length(ids))
        @test actual == expected ./ sqrt(length(ids))
    end
end
