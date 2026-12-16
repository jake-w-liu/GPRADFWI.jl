# Run the 3D producer on one small CPU shot and check the tables that it writes: the provenance line,
# every iteration up to the cap, and no time, which the tables no longer record.
using Test, GPRADFWI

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
        # Substitute only the scene. The solver and the CSV writer run normally.
        scene_include = :(include(joinpath(PKG, "examples", "scenes3d.jl")))
        Base.include(e -> e == scene_include ? nothing : e, Main,
                     joinpath(@__DIR__, "..", "data_generation", "exp_3d.jl"))
        function rows(suffix)
            lines = readlines(only(filter(endswith(suffix), readdir(dir; join=true))))
            @test startswith(first(lines), "# Julia ") && occursin("(fast-math off)", first(lines))
            body = filter(!startswith('#'), lines)
            header = split(first(body), ',')
            return header, [Dict(zip(header, split(line, ','))) for line in body[2:end]]
        end
        @testset "The 3D tables record every iteration and no time" begin
            columns, history = rows("_history.csv")
            fields, summary = rows("_summary.csv")
            @test columns == ["iteration", "total", "data", "reg_eps", "reg_sigma", "gradient_norm"]
            @test [parse(Int, r["iteration"]) for r in history] == [0, 1, 2]
            s = only(summary)
            @test (s["iterations"], s["iteration_cap"]) == ("2", "2")
            @test !any(f -> occursin("seconds", f), fields)
            @test (s["data_initial"], s["data_final"]) == (first(history)["data"], last(history)["data"])
        end
    end
end
