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

"The lines of a CSV table, the column index of a name, and the rows whose columns equal `selector`."
function selected_rows(path, selector)
    lines = readlines(path)
    h = findfirst(l -> !startswith(l, '#') && !isempty(strip(l)), lines)
    header = split(lines[h], ',')
    at(name) = only(findall(==(name), header))
    hits = [k for k in h+1:length(lines) if !isempty(strip(lines[k])) &&
            all(p -> split(lines[k], ',')[at(first(p))] == last(p), selector)]
    return lines, at, hits
end

"The value of `column` in the one row whose columns equal `selector`, or in the `which`-th such row."
function table_value(path, selector, column; which=nothing)
    lines, at, hits = selected_rows(path, selector)
    return parse(Float64, split(lines[isnothing(which) ? only(hits) : hits[which]], ',')[at(column)])
end

"Set `column` of the one row of a CSV table whose columns equal `selector` (or of the `which`-th such row) to `value` or apply a function to its numeric value."
function change_row(path, selector, column, value; which=nothing)
    lines, at, hits = selected_rows(path, selector)
    isnothing(which) && length(hits) != 1 && error("the selector matches $(length(hits)) rows of $path")
    k = isnothing(which) ? only(hits) : hits[which]
    fields = String.(split(lines[k], ','))
    i = at(column)
    fields[i] = string(value isa Function ? value(parse(Float64, fields[i])) : value)
    lines[k] = join(fields, ',')
    write(path, join(lines, '\n') * "\n")
end

"""
The changes that scale the instruction count of a row of a 2D cost table by `factor`, with the two ratios
that follow from it: the forward count of the row (its count over its ratio) and the count of the hand
adjoint of the table stay as they are, so that the checks of the counts of the row still pass.
"""
function scaled_count(path, selector, factor; which=nothing)
    old = table_value(path, selector, "instructions"; which)
    forward = round(old / table_value(path, selector, "instructions_over_forward"; which))
    hand = table_value(path, ["loops" => "regions", "mode" => "hand"], "instructions")
    count = round(Int, factor * old)
    changes = [("instructions", count), ("instructions_over_forward", count / forward), ("instructions_over_hand", count / hand)]
    # The fitted blocks are part of the total. Scale their contribution too.
    if table_value(path, selector, "predicted_blocks"; which) > 0
        slope = table_value(path, selector, "block_slope"; which)
        push!(changes, ("block_slope", round(Int, factor * slope)))
    end
    return changes
end
function scale_count(path, selector, factor; which=nothing)
    for (column, value) in scaled_count(path, selector, factor; which)
        change_row(path, selector, column, value; which)
    end
end

@testset "Conductivity and window controls" begin
    mktempdir() do data
        for dir in ("bench", "joint_runs", "validation")
            cp(joinpath(source,dir), joinpath(data,dir))
        end
        for file in ("primary_summary.csv", "primary_history.csv", "primary_maps.csv")
            cp(joinpath(source, file), joinpath(data, file))
        end
        window = joinpath(data,"bench","window_cost_primary.csv")
        joint = joinpath(data,"joint_runs","joint_true_model_sigma.csv")
        for (file, prefix, column, value, reason) in (
                (joint,"true_model_sigma,","eps_rmse",1,"true permittivity"),
                (joint,"true_model_sigma,","assumed_poles","host","true permittivity"),
                (joint,"true_model_sigma,","lambda_sigma",1,"true permittivity"),
                (window,"whole_subsurface,","cells",2091,"window geometry"),
                (window,"whole_subsurface,","grid_share",0.1,"window geometry"),
                (window,"whole_subsurface,","block_size",17,"window geometry"),
                (window,"whole_subsurface,","gradient_relative_difference",-1,"two gradients"),
                # A cost that no longer follows from the counts of its row, and a count that is no whole number.
                (window,"whole_subsurface,","hand_over_forward",0.5,"inconsistent counts"),
                (window,"whole_subsurface,","ad_instructions",1.5,"inconsistent counts"))
            original = read(file)
            change_column(file,prefix,column,value)
            @test_throws reason generate_controls(data)
            write(file,original)
        end
        # Over the whole subsurface the hand adjoint, with its cost following from its count, costs less
        # than in the inversion window.
        whole = ["window" => "whole_subsurface"]
        forward_count = table_value(window, whole, "forward_instructions")
        original_window = read(window)
        change_row(window, whole, "hand_instructions", round(Int, forward_count / 2))
        change_row(window, whole, "hand_over_forward", round(Int, forward_count / 2) / forward_count)
        @test_throws "cost more" generate_controls(data)
        write(window, original_window)
        for file in (window,joint)
            original = read(file,String)
            write(file,replace(original, r"Julia [\d.]+"=>"Julia 1.0.0"))
            @test_throws "different toolchains" generate_controls(data)
            write(file,original)
        end
        baseline = generate_controls(data)
        # A wider window can change the upper ratio without changing the range for the inversion windows.
        # Over the whole subsurface the AD gradient then costs 36 forward solves and the hand adjoint four,
        # a ratio of nine, above that of every other grid.
        for (gradient, solves) in (("ad", 36), ("hand", 4))
            count = solves * round(Int, forward_count)
            change_row(window, whole, "$(gradient)_instructions", count)
            change_row(window, whole, "$(gradient)_over_forward", count / forward_count)
        end
        macros = generate_controls(data)
        @test macros["numRatioHigh"] == "9.0"
        @test macros["numAdForwardHigh"] == baseline["numAdForwardHigh"]
        write(window, original_window)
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
        @test parse(Float64, generate_controls(data)["numThreeDNativeOverForward"]) > 0
        # The forward step as it stands must cost more forward solves than the AD step. The row changes in
        # the part and in the joined table, so that the comparison, not the join, rejects it; its count stays
        # a positive whole number, so that the checks of the row itself pass.
        cylinder = joinpath(data,"bench","ad3d_cylinder.csv")
        originals = (read(cylinder), read(ad3d))
        cheaper = floor(Int, 0.9 * table_value(cylinder, ["scale" => "cylinder", "method" => "two_level"], "instructions"))
        for file in (cylinder, ad3d)
            native = ["scale" => "cylinder", "method" => "native_two_level"]
            change_row(file, native, "instructions", cheaper)
            change_row(file, native, "block_slope", cheaper ÷ (2 * 560))
        end
        @test_throws "no longer lowers the cost of the forward step" generate_controls(data)
        write(cylinder, originals[1]); write(ad3d, originals[2])
        blocks = joinpath(data,"bench","blocks_primary.csv")
        raw_blocks = read(blocks)
        shortest = ["mode" => "ad", "block_size" => "2"]
        for (column, value, reason) in (("replayed_steps", -1, "2D replay count"),
                                        ("restart_states", -1, "2D replay count"),
                                        ("held_bytes", 0, "invalid count or memory"),
                                        ("instructions_over_forward", NaN, "disagree with the counts of its table"))
            change_row(blocks, shortest, column, value)
            @test_throws reason generate_controls(data)
            write(blocks, raw_blocks)
        end
        # Make 192 the measured minimum. The last block has 68 steps.
        block_rows = filter(line -> !startswith(line, '#'), readlines(blocks))
        held = only(findall(==("held_bytes"), split(first(block_rows), ',')))
        low = minimum(parse(Int, split(line, ',')[held]) for line in block_rows if occursin(",ad,", line)) - 1
        change_row(blocks, ["mode" => "ad", "block_size" => "192"], "held_bytes", low)
        measured = generate_controls(data)
        @test measured["numBlockBest"] == "192"
        @test measured["numBlockReplay"] == "960"
        write(blocks, raw_blocks)
        # A single sweep as the minimum lies far from the block length of least memory of the model.
        # Lift the blocked rows above the sweep without shrinking its explicit record.
        full = table_value(blocks, ["mode" => "ad", "block_size" => "1028"], "held_bytes")
        for which in 1:count(occursin(",ad,", line) for line in block_rows)
            selector = ["mode" => "ad"]
            table_value(blocks, selector, "block_size"; which) == 1028 && continue
            for name in ("held_bytes", "allocated_bytes")
                change_row(blocks, selector, name, x -> x + full; which)
            end
        end
        @test_throws "lies far from the model" generate_controls(data)
        write(blocks, raw_blocks)
        loops = joinpath(data,"bench","loops_primary.csv")
        original = read(loops)
        # Two processes count the same window gradient; counts 1% apart cannot both stand for it.
        scale_count(loops, ["loops" => "window", "mode" => "ad"], 1.01; which=2)
        @test_throws "two counts of the same gradient differ" generate_controls(data)
        write(loops, original)
        # Scaling every ratio in one group leaves implied denominators mutually
        # consistent, but makes even the forward row disagree with its raw count.
        for k in 1:3
            change_row(loops, ["loops" => "cell_tests"], "instructions_over_forward", x -> 2x; which=k)
        end
        @test_throws "disagree with the counts of its table" generate_controls(data)
        write(loops, original)
        for k in 1:2
            change_row(loops, ["loops" => "window"], "predicted_blocks", k - 1; which=k)
            @test_throws "one predicted and one directly counted sweep" generate_controls(data)
            write(loops, original)
        end
        # A cost that no longer follows from the counts of its row.
        sweep = ["loops" => "regions", "mode" => "ad", "block_size" => "1028"]
        for (column, value) in (("instructions_over_forward", 8.9), ("instructions_over_hand", 100.0))
            change_row(loops, sweep, column, value)
            @test_throws "disagree with the counts of its table" generate_controls(data)
            write(loops, original)
        end
    end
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
        loops = joinpath(data, "bench", "loops_primary.csv")
        # The loop structures have different forward costs. Give cell tests 90%
        # of the window gradient's raw count and recompute both ratios.
        cell = ["loops" => "cell_tests", "mode" => "ad", "block_size" => "24"]
        step_cost = table_value(loops, ["loops" => "window", "mode" => "ad"], "instructions"; which=1)
        cheap_cells = [("bench/loops_primary.csv", cell, column, value) for (column, value) in
                       scaled_count(loops, cell, 0.9 * step_cost / table_value(loops, cell, "instructions"))]
        # The process with two default threads with the counts of the process with one.
        threads = joinpath(data, "bench", "threads_primary.csv")
        one_thread, two_threads = (["default_threads" => "$n", "interactive_threads" => "0"] for n in 1:2)
        same_work = [("bench/threads_primary.csv", two_threads, column,
                      column == "ad_over_forward" ? table_value(threads, one_thread, column) :
                                                    round(Int, table_value(threads, one_thread, column)))
                     for column in ("ad_instructions", "forward_instructions", "ad_over_forward")]
        # A record of the step as it stands of about eight values per cell and step that is not the one of
        # the single sweep of Table 3.
        sweep_record = table_value(loops, ["loops" => "regions", "mode" => "ad", "block_size" => "1028"], "held_bytes") /
                       (8 * 1028 * 200 * 170)
        cases = (
            ("write more values per cell", [("bench/scatter_primary.csv", ["form" => "scatter"], "stores_per_cell", 2)]),
            ("four unused transmitter positions", [("dispersive_joint/primary_four_material_metrics.csv",
                ["case" => "four_material"], "heldout_sources", 2)]),
            ("held-out band errors", [("dispersive_joint/primary_four_material_metrics.csv",
                ["case" => "four_material"], "heldout_high_relative", x -> 2x)]),
            ("metrics and model", [("dispersive_joint/primary_four_material_noise_metrics.csv",
                ["case" => "four_material_noise"], "est_sigma_contrast_Spm", x -> 2x)]),
            ("metrics and model", [("dispersive_joint/primary_common_support_fixed_poles_metrics.csv",
                ["case" => "common_support_fixed_poles"], "est_sigma_contrast_Spm", x -> 2x)]),
            ("over 99% of the data energy", [("noise_band.csv", ["snr_db" => "30"], "data_share_in_band", 0.99)]),
            ("inconsistent counts in the window table", [("bench/window_cost_primary.csv", ["window" => "inversion_window"],
                "forward_instructions", 0)]),
            ("cheapest AD gradient", cheap_cells),
            ("cavity errors do not fall at second order", [("validation/physics3d_cavity.csv",
                ["material" => "one_pole", "refinement" => "2"], "phase_rel_error", x -> 2x)]),
            ("incomplete double-precision gprMax comparison", [("validation/gprmax3d_agreement.csv",
                ["case" => "ohmic_pec", "solver" => "GPRADFWI", "backend" => "cuda", "precision_bits" => "64"],
                "resolved_channels", 0)]),
            ("incorrect predicted block count", [("bench/blocks_primary.csv", ["block_size" => "2"], "predicted_blocks", 513)]),
            ("unmatched damping control", [("joint_runs/joint_scaled_damp1e4.csv", ["case" => "scaled_damp1e4"], "lambda_sigma", 1)]),
            ("damping trace disagrees", [("joint_runs/joint_scaled_damp1e4.csv", ["case" => "scaled_damp1e4"], "iterations", 1)]),
            ("damping trace disagrees", [("joint_runs/joint_scaled_damp1e6_trace.csv", ["iteration" => "1"], "iteration", 0)]),
            ("damping trace disagrees", [("joint_runs/joint_scaled_damp1e6.csv", ["case" => "scaled_damp1e6"], "data_reduction_pct", 50)]),
            ("damping penalty or contrast", [("joint_runs/joint_scaled_damp1e6.csv", ["case" => "scaled_damp1e6"], "final_sigma_penalty", 0)]),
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
            ("do not add work to the AD gradient", same_work),
            ("atomic additions with one default thread", [("bench/threads_primary.csv", one_thread, "atomic_fadd_instructions", 5)]),
            ("the thread table's ratios disagree with its counts", [("bench/threads_primary.csv", two_threads, "forward_instructions", x -> 2x)]),
            ("not stored once per cell and step", [("bench/enzyme_record.csv", ["variant" => "index"], "values_per_coefficient_cell_step", 0.01)]),
            ("immutable coefficient is stored", [("bench/enzyme_record.csv", ["variant" => "tuple"], "values_per_coefficient_cell_step", 1.0)]),
            ("about eight values", [("bench/enzyme_record.csv", ["variant" => "active"], "values_per_cell_step", 4.0)]),
            ("disagrees with the cost table", [("bench/enzyme_record.csv", ["variant" => "active"], "values_per_cell_step",
                sweep_record < 8 ? 8.9 : 7.1)]),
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
                       "sigma_gradient_relative_l2", 1e-11)
        end
        @test generate_controls(data)["numThreeDAgreement"] == raw"$10^{-11}$"
        for f in parts
            change_row(f, ["scale" => "cylinder", "method" => "two_level_poles"],
                       "sigma_gradient_relative_l2", 5e-11)
        end
        @test_throws "invalid 3D gradient error" generate_controls(data)
        for (f, original) in zip(parts, originals)
            write(f, original)
        end
        # Make the sweep 1.2 times the window cost. Its ratio must change without
        # affecting the distinct cost ratio for the blocked schedule.
        primary = joinpath(data, "bench", "loops_primary.csv")
        saved = read(primary)
        cost(selector; which=nothing) = table_value(primary, selector, "instructions_over_forward"; which)
        ad_cost = cost(["loops" => "window", "mode" => "ad"]; which=1)
        sweep = ["loops" => "regions", "mode" => "ad", "block_size" => "1028"]
        baseline = generate_controls(data)
        scale_count(primary, sweep, 1.2 * ad_cost / cost(sweep))
        changed = generate_controls(data)
        @test changed["numStepRatio"] == "1.2"
        @test changed["numBlockRatio"] == baseline["numBlockRatio"]
        scale_count(primary, sweep, 0.8 * ad_cost / cost(sweep))
        @test_throws "does not cost less than the forward step" generate_controls(data)
        write(primary, saved)
        # The four-property cylinder gradient uses the same inversion window, so that its cost enters the
        # range of the Discussion. Its count moves to 0.9 and to 1.1 times that of the two-property gradient,
        # within the bound that the text gives on their difference. Rounding is monotone: the range of the
        # changed costs is the range of the rounded costs.
        pole_run = ["scale" => "cylinder", "method" => "two_level_poles"]
        base = generate_controls(data)
        instructions(method) = table_value(parts[2], ["scale" => "cylinder", "method" => method], "instructions")
        for (factor, name, bound) in ((0.9, "numAdForwardLow", min), (1.1, "numAdForwardHigh", max))
            poles = round(Int, factor * instructions("two_level"))
            for f in parts
                speed = poles / table_value(f, pole_run, "instructions")
                change_row(f, pole_run, "instructions", poles)
                change_row(f, pole_run, "block_slope", x -> round(Int, speed * x))
            end
            @test parse(Float64, generate_controls(data)[name]) ==
                  bound(parse(Float64, base[name]), round(poles / instructions("forward"); sigdigits=2))
            for (f, original) in zip(parts, originals)
                write(f, original)
            end
        end
        # With every table restored, the generator builds again.
        history = filter(l -> !startswith(l, '#'), readlines(joinpath(data, "primary_history.csv")))
        @test generate_controls(data)["numPrimaryIterations"] == first(split(last(history), ','))
    end
end
