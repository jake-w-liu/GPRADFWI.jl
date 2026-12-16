using Test

# Exercise the production generator with single-column changes to real rows.
# Set GPR_DATA to the unzipped article tables when testing the package copy.
source = normpath(get(ENV, "GPR_DATA", joinpath(@__DIR__, "..", "..", "data")))
generator = isempty(ARGS) ? joinpath(@__DIR__, "..", "numbers.jl") : abspath(only(ARGS))
function generate_controls(data)
    mktempdir() do out
        withenv("GPR_DATA"=>data, "GPR_PAPER"=>out) do
            m = Module(gensym(:Controls))
            Base.include(m, generator)
            return Base.invokelatest(() -> Dict(m.MACROS))
        end
    end
end

function change_column(path, prefix, name, value)
    lines = readlines(path)
    header = first(filter(line -> !startswith(line, '#'), lines))
    column = only(findall(==(name), split(header, ',')))
    i = only(findall(startswith(prefix), lines))
    fields = String.(split(lines[i], ','))
    fields[column] = string(value)
    lines[i] = join(fields, ',')
    write(path, join(lines, '\n') * "\n")
end

@testset "Conductivity and window controls" begin
    mktempdir() do data
        for dir in ("bench", "joint_runs", "previous")
            cp(joinpath(source,dir), joinpath(data,dir))
        end
        for file in ("primary_summary.csv", "primary_history.csv", "primary_maps.csv")
            cp(joinpath(source, file), joinpath(data, file))
        end
        window = joinpath(data,"bench","window_cost_primary.csv")
        joint = joinpath(data,"joint_runs","joint_true_model_sigma.csv")
        archive = joinpath(data,"bench","archive","loops_primary_enzyme0.13.129.csv")
        for (file, prefix, column, value, reason) in (
                (archive,"primary,cell_tests,ad,200,170,1028,2091,5,1028,",
                 "time_over_own_forward",11,"historical cost"),
                (joint,"true_model_sigma,","eps_rmse",1,"true permittivity"),
                (joint,"true_model_sigma,","assumed_poles","host","true permittivity"),
                (joint,"true_model_sigma,","lambda_sigma",1,"true permittivity"),
                (window,"whole_subsurface,","cells",2091,"window geometry"),
                (window,"whole_subsurface,","grid_share",0.1,"window geometry"),
                (window,"whole_subsurface,","block_size",17,"window geometry"),
                (window,"whole_subsurface,","gradient_relative_difference",-1,"two gradients"),
                (window,"whole_subsurface,","paired_hand_over_forward",0.5,"cost more"),
                (window,"whole_subsurface,","hand_over_forward_high",0.01,"outside the measured range"),
                (window,"whole_subsurface,","processor",-1,"processor of its bound thread"))
            original = read(file)
            change_column(file,prefix,column,value)
            @test_throws reason generate_controls(data)
            write(file,original)
        end
        for file in (window,joint)
            original = read(file,String)
            write(file,replace(original, r"Julia [\d.]+"=>"Julia 1.0.0"))
            @test_throws "different toolchains" generate_controls(data)
            write(file,original)
        end
        baseline = generate_controls(data)
        change_column(window,"whole_subsurface,","other_load_processors",19.99)
        # A wider window can change the upper ratio without changing the range for the inversion windows.
        change_column(window,"whole_subsurface,","paired_ad_over_forward",8.0)
        change_column(window,"whole_subsurface,","paired_hand_over_forward",3.2)
        macros = generate_controls(data)
        @test macros["numLoadHigh"] == "20"
        @test parse(Float64, macros["numRatioHigh"]) == max(2.5, parse(Float64, baseline["numRatioHigh"]))
        @test macros["numAdForwardHigh"] == baseline["numAdForwardHigh"]
        ad3d = joinpath(data,"bench","ad3d.csv")
        extruded = joinpath(data, "bench", "ad3d_extruded.csv")
        original, part = read(ad3d), read(extruded)
        # Independently count double-precision fields, compact CPML and stored steps.
        state = 8 * (9 * 200 * 170^2 + 80 * (170^2 + 2 * 200 * 170))
        record = 8 * 9 * 51 * 41^2
        @test parse(Float64,macros["numFullStateTB"]) == round(5 * 1313 * state / 1e12; digits=2)
        @test parse(Float64,macros["numAllGB"]) == round(5 * (state + 1312 * record) / 1e9; digits=1)
        @test parse(Float64,macros["numBlockedGB"]) == round(5 * (5 * state + 319 * record) / 1e9; digits=1)
        @test parse(Float64,macros["numCheckpointIO"]) == round(2 * 5 * 4 * state / 1e9; digits=1)
        @test macros["numReplayCount"] == "1{,}276"
        change_column(ad3d,"extruded,two_level,","replayed_steps",1275)
        @test_throws "joined 3D benchmark" generate_controls(data)
        change_column(extruded,"extruded,two_level,","replayed_steps",1275)
        @test_throws "replay_steps_per_survey" generate_controls(data)
        write(ad3d,original)
        write(extruded,part)
        # Include the grid reference so the 3D comparison cannot skip a missing input.
        for suffix in ("summary", "history", "model")
            name = "inversion3d_cuda_lambda0.001_$(suffix).csv"
            cp(joinpath(source,name),joinpath(data,name))
        end
        @test parse(Float64, generate_controls(data)["numThreeDPreviousForwardSeconds"]) > 0
        earlier = joinpath(data,"previous","bench","ad3d_cylinder.csv")
        original_earlier = read(earlier)
        for (column, value, reason) in (("own_forward_minimum_seconds", Inf, "3D forward reference"),
                                        ("paired_over_forward", 1.0, "paired cost"))
            change_column(earlier,"cylinder,two_level,",column,value)
            @test_throws reason generate_controls(data)
            write(earlier, original_earlier)
        end
        blocks = joinpath(data,"bench","blocks_primary.csv")
        block_rows = filter(line -> !startswith(line, '#'), readlines(blocks))
        ad_row = split(first(filter(line -> occursin(",ad,", line), block_rows)), ',')
        selector = join(ad_row[1:9], ',') * ","
        raw_blocks = read(blocks)
        for (column, value, reason) in (("replayed_steps", -1, "2D replay count"),
                                        ("restart_states", -1, "2D replay count"),
                                        ("peak_memory_rise_bytes", 0, "2D memory rise"),
                                        ("paired_over_forward", NaN, "2D paired time"))
            change_column(blocks,selector,column,value)
            @test_throws reason generate_controls(data)
            write(blocks, raw_blocks)
        end
        # Make 192 the measured minimum. The last block has 68 steps.
        prefix = join(ad_row[1:8], ',') * ","
        rss = only(findall(==("peak_memory_rise_bytes"), split(first(block_rows), ',')))
        low = minimum(parse(Int, split(line, ',')[rss]) for line in block_rows if occursin(",ad,", line)) ÷ 2
        change_column(blocks, prefix * "192,", "peak_memory_rise_bytes", low)
        measured = generate_controls(data)
        @test measured["numBlockBest"] == "192"
        @test measured["numBlockReplay"] == "960"
        write(blocks, raw_blocks)
        change_column(blocks, prefix * "1028,", "peak_memory_rise_bytes", low)
        @test_throws "blocked 2D replay" generate_controls(data)
        write(blocks, raw_blocks)
        loops = joinpath(data,"bench","loops_primary.csv")
        original = read(loops)
        change_column(loops,"primary,regions,ad,200,170,1028,2091,7,1028,","repetitions",3)
        @test_throws "inconsistent repetition count" generate_controls(data)
        write(loops, original)
        for (column, value) in (("paired_over_forward", 8.9), ("paired_over_hand", 100.0))
            change_column(loops,"primary,regions,ad,200,170,1028,2091,7,1028,",column,value)
            @test_throws "speed-up does not follow" generate_controls(data)
            write(loops, original)
        end
    end
end

"Set `column` of the one row of a CSV table whose columns equal `selector` to `value` or apply a function to its numeric value."
function change_row(path, selector, column, value)
    lines = readlines(path)
    h = findfirst(l -> !startswith(l, '#') && !isempty(strip(l)), lines)
    header = split(lines[h], ',')
    at(name) = only(findall(==(name), header))
    hits = [k for k in h+1:length(lines) if !isempty(strip(lines[k])) &&
            all(p -> split(lines[k], ',')[at(first(p))] == last(p), selector)]
    length(hits) == 1 || error("the selector matches $(length(hits)) rows of $path")
    fields = String.(split(lines[only(hits)], ','))
    i = at(column)
    fields[i] = string(value isa Function ? value(parse(Float64, fields[i])) : value)
    lines[only(hits)] = join(fields, ',')
    write(path, join(lines, '\n') * "\n")
end

# Each mutation makes one sentence of the manuscript false; its guard must stop the build.
@testset "Sentence guards" begin
    mktempdir() do data
        for entry in readdir(source)
            entry == "logs" || cp(joinpath(source, entry), joinpath(data, entry))
        end
        # Swap two host-cell estimates so the map still matches its own
        # summary while the paired comparison must detect the discrepancy.
        ad_file = "inversion3d_ad_lambda0.001_50_model.csv"
        rows = readlines(joinpath(data, ad_file))
        estimate(i) = split(only(filter(startswith("$i,24,22,"), rows)), ',')[9]
        swap = [(ad_file, ["i" => "$i", "j" => "24", "k" => "22"], "eps_est", estimate(j))
                for (i,j) in ((28,29), (29,28))]
        loops = readlines(joinpath(data, "bench", "loops_primary.csv"))
        header = split(first(filter(l -> !startswith(l, '#'), loops)), ',')
        fields = split(only(filter(startswith("primary,cell_tests,ad,200,170,1028,2091,7,24,"), loops)), ',')
        cell = NamedTuple{Tuple(Symbol.(header))}(Tuple(something(tryparse(Float64, s), s) for s in fields))
        cases = (
            ("write more values per cell", [("bench/scatter_primary.csv", ["form" => "scatter"], "stores_per_cell", 2)]),
            ("four unused transmitter positions", [("dispersive_joint/primary_four_material_metrics.csv",
                ["case" => "four_material"], "heldout_sources", 2)]),
            ("over 99% of the data energy", [("noise_band.csv", ["snr_db" => "30"], "data_share_in_band", 0.99)]),
            ("window repetition count", [("bench/window_cost_primary.csv", ["window" => w], "repetitions", 0)
                for w in ("inversion_window", "whole_subsurface")]),
            ("window repetition count", [("bench/window_cost_primary.csv", ["window" => "whole_subsurface"], "repetitions", 17)]),
            ("earlier 3D forward solve is not slower", [("previous/bench/ad3d_cylinder.csv",
                ["scale" => "cylinder", "method" => "two_level"], "own_forward_minimum_seconds", 3.5)]),
            ("cheapest AD gradient", [("bench/loops_primary.csv",
                ["loops" => "cell_tests", "mode" => "ad", "block_size" => "24"], string(k), getproperty(cell, k)/8)
                for k in (:median_seconds, :minimum_seconds, :time_over_own_forward,
                          :time_over_hand_adjoint, :paired_over_forward, :paired_over_hand)]),
            ("the scaling changes the sign", [("joint_runs/joint_unscaled.csv", ["case" => "unscaled"], "est_sigma_contrast", -0.04)]),
            ("differ visibly", [("primary_summary.csv", ["gradient" => "hand_adjoint"], "max_abs_difference_from_ad", 0.5)]),
            ("at 10 dB the RMSE", [(f, ["snr_db" => "10", "seed" => "$s"], "rmse", 3.0)
                for s in 1:10 for f in ("noise_runs/noise_10dB_seed_$(s).csv", "noise_summary.csv")]),
            ("wrong sign of contrast", [("physics_eps_inf.csv", ["model" => "eps_inf"], "contrast_recovery_pct", 27.0)]),
            ("freeing the pole", [("dispersive_joint/primary_common_support_fixed_poles_metrics.csv", ["case" => "common_support_fixed_poles"], "est_sigma_contrast_Spm", -0.006)]),
            ("not too shallow", [("background_summary.csv", ["case" => "estimated_host"], "interface_depth_m", 0.62)]),
            ("reproduces the GPU run", swap),
            ("failed line search", [("primary_summary.csv", ["gradient" => "checkpointed_ad"], "iterations", 300)]),
            ("weaker and deeper", [("twopole_one_pole_maps.csv", ["i" => "100", "j" => "86"], "eps_est", 99.0)]),
            ("does not recover the conductivity", [("dispersive_joint/primary_four_material_metrics.csv", ["case" => "four_material"], "est_sigma_contrast_Spm", 0.002)]),
            ("not below the true centre", [("background_wrong_host_maps.csv", ["i" => "100", "j" => "86"], "eps_est", 99.0)]),
            ("onset of the reflection", [("interface_arrival.csv", ["offset_m" => "0.0"], "peak_time_ns", 11.0)]),
            ("onset of the reflection", [("interface_arrival.csv", ["offset_m" => "0.0"], "energy_in_record_V2s_per_m2", 1.0)]),
            ("drift as in the joint run", [("joint_runs/joint_image_eps_sigma.csv", ["case" => "image_eps_sigma"], "est_sigma_contrast", -0.003)]),
            ("not near the true value", [("joint_runs/joint_true_model_sigma.csv", ["case" => "true_model_sigma"], "est_sigma_contrast", -0.001)]),
            ("revise the text on threads", [("bench/threads_primary.csv", ["default_threads" => "2", "repetition" => "$k"], "ad_over_forward", 4.0) for k in 1:3]),
            ("atomic additions with one default thread", [("bench/threads_primary.csv", ["default_threads" => "1", "repetition" => "1"], "atomic_fadd_instructions", 5)]),
            ("not stored once per cell and step", [("bench/enzyme_record.csv", ["variant" => "index"], "values_per_coefficient_cell_step", 0.01)]),
            ("immutable coefficient is stored", [("bench/enzyme_record.csv", ["variant" => "tuple"], "values_per_coefficient_cell_step", 1.0)]),
            ("about eight values", [("bench/enzyme_record.csv", ["variant" => "active"], "values_per_cell_step", 4.0)]),
            ("disagrees with the cost table", [("bench/enzyme_record.csv", ["variant" => "active"], "values_per_cell_step", 8.6)]),
            ("each coefficient once", [("bench/enzyme_record.csv", ["variant" => "const"], "values_per_cell_step", 3.0)]))
        for (reason, edits) in cases
            saved = Dict(f => read(joinpath(data, f)) for (f, _, _, _) in edits)
            for (f, selector, column, value) in edits
                change_row(joinpath(data, f), selector, column, value)
            end
            @test_throws reason generate_controls(data)
            for (f, bytes) in saved
                write(joinpath(data, f), bytes)
            end
        end
        # The four-property run also contributes to the quoted bound on the first two.
        parts = [joinpath(data, "bench", f) for f in ("ad3d.csv", "ad3d_cylinder.csv")]
        originals = read.(parts)
        for f in parts
            change_row(f, ["scale" => "cylinder", "method" => "two_level_poles"],
                       "sigma_gradient_relative_l2", 1e-10)
        end
        @test generate_controls(data)["numThreeDAgreement"] == raw"$10^{-10}$"
        for (f, original) in zip(parts, originals)
            write(f, original)
        end
        # The same rounded factor must describe both the cheaper schedule
        # in the Results and the block schedule in the Conclusions.
        primary = joinpath(data, "bench", "loops_primary.csv")
        saved = read(primary)
        sweep = ["loops" => "regions", "mode" => "ad", "block_size" => "1028"]
        for column in ("median_seconds", "minimum_seconds", "time_over_own_forward",
                       "time_over_hand_adjoint", "paired_over_forward", "paired_over_hand")
            change_row(primary, sweep, column, x -> 0.4x)
        end
        @test_throws "block schedule gives a different speed-up" generate_controls(data)
        write(primary, saved)
        # The four-property cylinder gradient uses the same inversion window.
        pole_run = ["scale" => "cylinder", "method" => "two_level_poles"]
        for f in parts, column in ("median_seconds", "minimum_seconds", "paired_over_forward", "paired_over_hand")
            change_row(f, pole_run, column, x -> 0.9x)
        end
        @test generate_controls(data)["numAdForwardLow"] == "3.6"
        for (f, original) in zip(parts, originals)
            write(f, original)
        end
        # With every table restored, the generator builds again.
        history = filter(l -> !startswith(l, '#'), readlines(joinpath(data, "primary_history.csv")))
        @test generate_controls(data)["numPrimaryIterations"] == first(split(last(history), ','))
    end
end
