using Test

# Load only the map function. Fitting the four training shots is unnecessary.
ctx = (; nx=3, ny=12, surface_j=3)
function maps_only(e)
    if e isa Expr && e.head === :function && e.args[1] isa Expr && first(e.args[1].args) === :host_maps
        return e
    end
    return nothing
end
Base.include(maps_only, Main, joinpath(@__DIR__, "..", "data_generation", "exp_background.jl"))

@testset "Layer interpolation and air cells" begin
    x = [4.0, 6.0, 7.0, 1.5, 1.0, 0.8]
    maps = host_maps(x)
    @test maps == host_maps(x, ctx)
    @test all(m -> size(m) == (3, 12), maps)
    for (j, expected) in ((2, (1.0, 0.0, 0.0, 0.0)), (3, (4.0, 6.0, 0.3e-9, 0.004)),
                          (7, (5.0, 12.0, 0.65e-9, 0.010)), (11, (6.0, 18.0, 1.0e-9, 0.016)))
        for (m, value) in zip(maps, expected)
            @test all(v -> isapprox(v, value; rtol=4eps(Float64)), m[:, j])
        end
    end
end
