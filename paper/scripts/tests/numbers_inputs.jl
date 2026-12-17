using Test

# Run each small input fixture through the real generator, including its handling
# of any tables outside the fixture that are still absent.
source = normpath(get(ENV, "GPR_DATA", joinpath(@__DIR__, "..", "..", "data")))
generator = isempty(ARGS) ? joinpath(@__DIR__, "..", "numbers.jl") : abspath(only(ARGS))
# Written fixtures carry the provenance line of the published tables, which the generator requires.
NOTE = first(filter(startswith('#'), readlines(joinpath(source, "primary_summary.csv")))) * "\n"
function generate(data)
    mktempdir() do out
        withenv("GPR_DATA" => data, "GPR_PAPER" => out) do
            m = Module(gensym(:Numbers))
            Base.include(m, generator)
            return Base.invokelatest(() -> Dict(m.MACROS))
        end
    end
end

@testset "External-table integrity" begin
    @testset "The first host cell below the target counts in the profile minimum" begin
        mktempdir() do data
            for name in ("primary_history.csv", "physics_eps_inf.csv", "physics_eps_static.csv", "physics_effective.csv")
                cp(joinpath(source, name), joinpath(data, name))
            end
            # Depth is the top edge of a cell. The last target cell ends at 0.455 m, so the cell at
            # 0.455 m is the first below the target, and the target cell at 0.450 m does not count.
            profile(below) = write(joinpath(data, "physics_effective_profile.csv"),
                                   NOTE * "depth_m,eps_start,eps_est,eps_goal\n" *
                                   "0.450,6,1.0,18\n0.455,6,$below,6\n0.460,6,1.9,6\n")
            profile(1.0)
            @test haskey(generate(data), "numNoPoleEffectiveRecovery")
            profile(1.2)
            @test_throws "does not reach the lower bound" generate(data)
        end
    end

    @testset "The convergence history contains every declared iteration" begin
        mktempdir() do data
            name = "window_convergence.csv"
            lines = readlines(joinpath(source, name))
            path = joinpath(data, name)
            write(path, join(lines[1:end-1], '\n') * "\n")
            @test_throws "iteration sequence" generate(data)
            # Keep both endpoints and the number of rows, but repeat one iterate.
            lines[4] = lines[3]
            write(path, join(lines, '\n') * "\n")
            @test_throws "iteration sequence" generate(data)
        end
    end

    @testset "The reported window is a complete 91 by 76 rectangle" begin
        mktempdir() do data
            for name in ("primary_summary.csv", "primary_history.csv", "primary_maps.csv",
                         "window_convergence.csv", "window_1500_convergence.csv")
                cp(joinpath(source, name), joinpath(data, name))
            end
            path = joinpath(data, "window_convergence_maps.csv")
            function window(nx, ny; duplicate=false)
                open(path, "w") do io
                    print(io, NOTE)
                    println(io, "i,j")
                    for j in 1:ny, i in 1:nx
                        x = duplicate && i == 2 && j == 1 ? 1 : i
                        println(io, x, ",", j)
                    end
                end
            end
            window(91, 76)
            @test generate(data)["numWindowIterations"] == "300"
            window(76, 91)
            @test_throws "91 x 76" generate(data)
            window(91, 76; duplicate=true)
            @test_throws "91 x 76" generate(data)
        end
    end

    @testset "3D model comparisons use corresponding voxels" begin
        mktempdir() do data
            ad = joinpath(data, "inversion3d_ad_lambda0.001_50")
            gpu = joinpath(data, "inversion3d_cuda_lambda0.001_50")
            # Use one complete cylinder twice so the expected difference is exactly zero.
            for suffix in ("_summary.csv", "_model.csv", "_history.csv")
                cp(joinpath(source, basename(gpu) * suffix), gpu * suffix)
                cp(gpu * suffix, ad * suffix)
            end
            summary = ad * "_summary.csv"
            write(summary, replace(read(summary, String), r"^cuda,"m => "ad,"))
            model = gpu * "_model.csv"
            lines = readlines(model)
            k = findfirst(startswith("i,j,k,"), lines) + 1
            lines[k], lines[k+1] = lines[k+1], lines[k]
            write(model, join(lines, '\n') * "\n")
            @test generate(data)["numThreeDModelDifference"] == raw"$10^{-16}$"
            lines[k] = lines[k+1]
            write(model, join(lines, '\n') * "\n")
            @test_throws "duplicate or different voxel coordinates" generate(data)
            lines[k] = replace(lines[k], r"^\d+," => "0,")
            write(model, join(lines, '\n') * "\n")
            @test_throws "duplicate or different voxel coordinates" generate(data)
        end
    end

    @testset "Repeated seeds cannot count as distinct noise realizations" begin
        mktempdir() do data
            runs = joinpath(data, "noise_runs")
            mkdir(runs)
            header = "snr_db,seed,gradient,iterations,data_final_over_noise_floor,contrast_recovery_pct,rmse,data_reduction_pct,scattered_snr_db,iteration_cap\n"
            # One contrast recovery down to 30 dB; the RMSE rises at 20 dB and again at 10 dB, where the
            # recovery falls, as the noise study of the text requires.
            recovery(db) = db == 10 ? 70 : 75
            rmse(db) = db == 10 ? 2.9 : db == 20 ? 2.6 : 2.5
            open(joinpath(data, "noise_summary.csv"), "w") do summary
                print(summary, NOTE * header)
                for db in 10:10:60, seed in 1:10
                    line = "$db,$seed,hand_adjoint,2,1,$(recovery(db)),$(rmse(db)),99,0,300\n"
                    print(summary, line)
                    write(joinpath(runs, "noise_$(db)_$(seed).csv"), NOTE * header * line)
                end
            end
            @test generate(data)["numNoiseSeeds"] == "10"
            cp(joinpath(runs, "noise_30_1.csv"), joinpath(runs, "noise_30_2.csv"); force=true)
            @test_throws "repeated noise seed" generate(data)
        end
    end

    @testset "Isolated interior costs are independent of the full reverse-pass ratio" begin
        mktempdir() do data
            bench = joinpath(data, "bench")
            mkdir(bench)
            # Instruction counts of one call. A cost in forward solves divides a count by that of the
            # forward row of its table: the AD reverse pass costs three forward solves, the other passes one.
            forward = 1_000_000_000
            parts = (forward=forward, ad_step=1_100_000_000, ad_forward=forward, ad_reverse=3forward,
                     hand_forward=forward, hand_reverse=forward)
            write(joinpath(bench, "split_primary.csv"),
                  NOTE * "scale,part,nx,ny,nt,parameters,instructions,instructions_over_forward\n" *
                  join("primary,$k,200,170,1028,2091,$v,$(v / forward)\n" for (k, v) in pairs(parts)))
            # The forward step and the two reverse forms, with the store counts of benchmark_scatter.jl.
            path = joinpath(bench, "scatter_primary.csv")
            function forms(scatter)
                counts = (forward=(3, 250_000_000), scatter=(11, scatter), gather=(5, 300_000_000))
                write(path, NOTE * "form,nx,ny,nt,stores_per_cell,instructions,instructions_over_forward\n" *
                      join("$k,200,170,1028,$s,$v,$(v / 250_000_000)\n" for (k, (s, v)) in pairs(counts)))
            end
            forms(600_000_000)
            @test generate(data)["numScatterOverGather"] == "2.0"
            # The kernel excludes CPML and polarization. Its ratio can exceed
            # that of the entire reverse pass, which is 3 in this fixture.
            forms(930_000_000)
            @test generate(data)["numScatterOverGather"] == "3.1"
            forms(300_000_000)
            @test_throws "isolated scatter" generate(data)
            # Each cost in forward solves must follow from the counts of its table.
            forms(600_000_000)
            write(path, replace(read(path, String), ",2.4\n" => ",2.5\n"))
            @test_throws "scatter table disagrees with its counts" generate(data)
        end
    end
end
