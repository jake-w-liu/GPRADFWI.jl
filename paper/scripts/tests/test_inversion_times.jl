# Run the 3D producer on one small CPU shot with a clock that ticks once per callback.
using Test, GPRADFWI

const tick = Ref(0.0)
time() = (tick[] += 10.0)
function cylinder3d_scene()
    grid = YeeGrid3D(9, 9, 9; spacing=0.01, npml=1)
    eps_host = fill(4.0, size(grid))
    target = falses(size(grid))
    target[5, 5, 5] = true
    eps_true = copy(eps_host)
    eps_true[target] .= 6.0
    sigma = zeros(size(grid))
    point = YeePoint3D(5, 5, 5, :Ez)
    return (; grid, host=DebyeModel3D(eps_host, sigma), truth=DebyeModel3D(eps_true, sigma),
            window=target, target, spacing=0.01, surface=2, interface=7, antenna=5,
            centre_frequency=400e6, sources=[point], receivers=[point],
            wave=vcat(1e-5, zeros(7)))
end

mktempdir() do dir
    withenv("GPR_DATA" => dir) do
        empty!(ARGS)
        append!(ARGS, ["adjoint", "2", "0.0"])
        # Substitute only the scene. The solver, callbacks and CSV writer run normally.
        scene_include = :(include(joinpath(PKG, "examples", "scenes3d.jl")))
        Base.include(e -> e == scene_include ? nothing : e, Main,
                     joinpath(@__DIR__, "..", "data_generation", "exp_3d.jl"))
        file = only(filter(endswith("_history.csv"), readdir(dir; join=true)))
        rows = [split(line, ',') for line in readlines(file)[2:end]]
        @test parse.(Int, first.(rows)) == [0, 1, 2]
        @test parse.(Float64, last.(rows)) == [0.0, 20.0, 30.0]
    end
end
