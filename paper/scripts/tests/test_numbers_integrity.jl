using Test

# Load the production checks once. Use the complete published tables as inputs
# and keep every modified fixture in memory or in a fresh temporary directory.
generator = isempty(ARGS) ? joinpath(@__DIR__, "..", "numbers.jl") : abspath(only(ARGS))
mktempdir() do out
    withenv("GPR_PAPER" => out) do
        include(generator)
    end
end

subset(t, rows) = map(column -> column[rows], t)
without_stop(r) = (; (k => v for (k, v) in pairs(r) if k ∉ (:iteration_cap, :stop_reason))...)

@testset "Complete experiment inputs" begin
    @test isempty(MISSING)

    @testset "Only lossless cavities may omit a decay error" begin
        t = table(joinpath(VALIDATION, "physics3d_cavity.csv"))
        phase, decay = cavity_errors(t)
        @test 0 < phase <= 0.0009
        @test 0 < decay <= 0.0007
        fast = only(findall((t.material .== "fast_pole") .& (t.refinement .== 4)))
        @test_throws ErrorException cavity_errors(subset(t, setdiff(eachindex(t.material), fast:fast)))
        for v in (NaN, Inf, 0., t.decay_rel_error[fast] / 2)
            damaged = copy(t.decay_rel_error)
            damaged[fast] = v
            @test_throws ErrorException cavity_errors((;t..., decay_rel_error=damaged))
        end
        # A different measured rate invalidates even a plausible quoted error.
        changed = copy(t.decay_per_s)
        changed[fast] *= 1.01
        @test_throws ErrorException cavity_errors((;t..., decay_per_s=changed))
    end

    @testset "A revision identifier is never a floating-point number" begin
        mktempdir() do dir
            csv = joinpath(dir, "gradients.csv")
            header = "julia,enzyme,package_commit,cpu,steps\n"
            row(rev) = "1.13.5,0.13.221,$rev,CPU,40\n"
            # Both a leading zero and an exponent-like substring are valid Git prefixes.
            for rev in ("0828828", "8824279", "24116e3", "88e5221")
                write(csv, header * row(rev))
                @test toolchain(csv).commit == rev
                @test only(table(csv).steps) === 40.0
            end
            write(csv, header * row("0828828") * row("828828e0"))
            @test_throws "several toolchains" toolchain(csv)
        end
    end

    @testset "Object tables require the correct scene and toolchain" begin
        mktempdir() do dir
            root = mkpath(joinpath(dir, "dispersive_joint"))
            data = joinpath(root, "primary_four_metrics.csv")
            receipt = joinpath(root, "primary_all_provenance.csv")
            write(data, "metric\n1\n")
            @test_throws "missing run provenance" toolchain(data)
            note = comment(joinpath(DATA, "primary_summary.csv"))
            for selection in ("asymmetric,all", "primary,clean")
                write(receipt, "$note\nscene,selection\n$selection\n")
                @test_throws "wrong scene or selection" toolchain(data)
            end
            write(receipt, "$note\nscene,selection\nprimary,all\n")
            @test toolchain(data).commit == CODE_COMMIT[]
            for (case, group) in (("four_material", "clean"), ("four_material_noise", "noise"),
                                  ("common_support_fixed_poles", "support"))
                metrics = joinpath(root, "primary_$(case)_metrics.csv")
                write(metrics, "metric\n1\n")
                @test toolchain(metrics).commit == CODE_COMMIT[]
                partial = joinpath(root, "primary_$(group)_provenance.csv")
                stale = replace(note, CODE_COMMIT[] => CODE_COMMIT[] * "-dirty")
                write(partial, "$stale\nscene,selection\nprimary,$group\n")
                @test_throws "several toolchains" toolchain(metrics)
                write(partial, "$note\nscene,selection\nprimary,$group\n")
                @test toolchain(metrics).commit == CODE_COMMIT[]
            end
            open(io -> println(io, replace(note, "fast-math off" => "fast-math on")), receipt, "a")
            @test_throws "invalid toolchain" toolchain(data)
            # A rejected receipt must not be locked until the next GC.
            rm(receipt)
            @test !isfile(receipt)
        end
    end

    @testset "Missing inputs keep the public macro names" begin
        mktempdir() do dir
            # The standalone reproduction package has no manuscript from
            # which to recover names omitted by a partial data set.
            withenv("GPR_DATA"=>dir, "GPR_PAPER"=>dir) do
                partial = Module(gensym(:Partial))
                redirect_stdout(devnull) do
                    Base.include(partial, generator)
                end
                entries = Base.invokelatest(() -> copy(partial.MACROS))
                @test allunique(first.(entries))
                @test issetequal(first.(entries), first.(MACROS))
                values = Dict(entries)
                for name in ("numLambdaLowPeak", "numNoiseSixtyFloorPct", "numNoiseTenScatteredAbs",
                             "numThreeDPeak", "numThreeDAdRmse")
                    @test values[name] == "\\textbf{??}"
                end
            end
        end
    end

    @testset "A penalty sweep cannot combine one trace with another map" begin
        low = convergence("primary_lambda0.1")
        m = table(joinpath(DATA, "primary_lambda0.1_convergence_maps.csv"))
        high = table(joinpath(DATA, "primary_lambda10.0_convergence_maps.csv"))
        @test low_penalty_peak(low, subset(m, reverse(eachindex(m.i)))) == maximum(m.eps_est)
        @test_throws "map and final iterate" low_penalty_peak(low, high)
        @test_throws "window" low_penalty_peak(low, subset(m, 2:length(m.i)))
    end

    @testset "Host inversion means use the true host and the final accepted iterate" begin
        summary = table(joinpath(DATA, "background_summary.csv"))
        for key in ("wrong_host","estimated_host")
            s = row(summary, :case, key)
            h = table(joinpath(DATA, "background_$(key)_history.csv"))
            m = table(joinpath(DATA, "background_$(key)_maps.csv"))
            @test isnothing(check_host_inversion(s,h,m))
            @test_throws "iteration sequence" check_host_inversion((;s...,iterations=s.iterations-1),h,m)
            for bad in ((;s...,contrast_recovery_pct=s.ring_contrast_recovery_pct),
                        (;s...,rmse=s.rmse+0.1), (;s...,target_mean=s.target_extreme))
                @test_throws "summary and map disagree" check_host_inversion(bad,h,m)
            end
            @test_throws "summary and data history" check_host_inversion((;s...,data_reduction_pct=0),h,m)
            @test_throws "invalid host inversion window" check_host_inversion(s,h,subset(m,2:length(m.i)))
            if key == "wrong_host"
                disk = findall(==(15),m.eps_true)
                recovery = sum(i -> m.eps_est[i]-4, disk) / (11 * length(disk))
                @test Dict(MACROS)["numWrongHostRecovery"] == string(round(Int,100recovery))
                @test Dict(MACROS)["numWrongHostIterations"] == string(length(h.iteration)-1)
            end
        end
    end

    @testset "Primary termination and history" begin
        t = table(joinpath(DATA, "primary_summary.csv"))
        ad = without_stop(row(t, :gradient, "checkpointed_ad"))
        hand = without_stop(row(t, :gradient, "hand_adjoint"))
        h = table(joinpath(DATA, "primary_history.csv"))
        maps = table(joinpath(DATA, "primary_maps.csv"))
        a = merge(ad, (; iteration_cap=300, stop_reason="line_search"))
        b = merge(hand, (; iteration_cap=300, stop_reason="line_search"))
        @test check_primary(a, b, h, maps) == (maps.in_window .== 1)
        @test_nowarn check_primary(a, b, h, subset(maps, reverse(eachindex(maps.i))))
        @test_throws "primary target summary" check_primary(
            merge(a, (; contrast_recovery_pct=-a.contrast_recovery_pct)), b, h, maps)
        @test_throws "primary target summary" check_primary(
            a, merge(b, (; target_extreme=b.target_mean)), h, maps)
        duplicate_cell = deepcopy(maps)
        duplicate_cell.i[1] = duplicate_cell.i[2]
        duplicate_cell.x_m[1] = duplicate_cell.x_m[2]
        @test_throws "primary map coordinates" check_primary(a, b, h, duplicate_cell)
        shifted = deepcopy(maps)
        shifted.depth_m[1] += 0.005
        @test_throws "primary map coordinates" check_primary(a, b, h, shifted)
        @test_throws "iteration sequence" check_primary(a, b, subset(h, 1:2), maps)
        duplicate = deepcopy(h)
        duplicate.iteration[2] = first(h.iteration)
        @test_throws "iteration sequence" check_primary(a, b, duplicate, maps)
        @test_throws "data history" check_primary(merge(a, (; data_final=a.data_initial)), b, h, maps)
        @test_throws "loss history" check_primary(merge(a, (; loss_final=a.loss_initial)), b, h, maps)

        # Even a prefix reconciled with its endpoints lacks termination evidence.
        pct_change(v) = 100 * (1 - v[2] / v[1])
        first_step = merge(ad, (; iterations=1, loss_final=h.total[2], data_final=h.data[2],
                                 loss_reduction_pct=pct_change(h.total), data_reduction_pct=pct_change(h.data)))
        @test_throws "requires iteration_cap" check_primary(first_step, merge(hand, (; iterations=1)), subset(h, 1:2), maps)
        @test_throws "requires iteration_cap" check_primary(merge(ad, (; iteration_cap=300)), b, h, maps)
        @test_throws "requires iteration_cap" check_primary(merge(ad, (; stop_reason="line_search")), b, h, maps)
        for reason in ("projected_gradient", "iteration_limit", "line_search_failed", "")
            @test_throws "AD stop_reason" check_primary(merge(a, (; stop_reason=reason)), b, h, maps)
        end
        @test_throws "iteration_cap" check_primary(merge(a, (; iteration_cap=a.iterations)), b, h, maps)
        @test_throws "iteration_cap" check_primary(a, merge(b, (; iteration_cap=b.iterations)), h, maps)
        @test_throws "inconsistent stop_reason" check_primary(a, merge(b, (; stop_reason="iteration_limit")), h, maps)
        @test_nowarn check_primary(a, merge(b, (; iterations=300, stop_reason="iteration_limit")), h, maps)
        @test_nowarn check_primary(a, merge(b, (; stop_reason="projected_gradient")), h, maps)
        for term in (:data, :reg_eps, :reg_sigma)
            invalid = deepcopy(h)
            other = term == :data ? :reg_eps : :data
            # Keep the endpoints, total, and decrease exactly as before.
            getproperty(invalid, other)[2] += getproperty(invalid, term)[2] + 1
            getproperty(invalid, term)[2] = -1
            @test_throws "invalid objective history" check_history(a, invalid, "primary AD")
        end
        small = deepcopy(h)
        small.gradient_norm[end] = 1e-10 * first(small.gradient_norm)
        @test_throws "projected gradient tolerance" check_primary(a, b, small, maps)
        for values in (maps.eps_host, maps.eps_ad, maps.eps_hand), bound in (1.0, 25.0)
            k = findfirst(==(1), maps.in_window)
            saved = values[k]
            values[k] = bound
            @test_throws "endpoint" check_primary(a, b, h, maps)
            values[k] = saved
        end

        @test_throws "requires iteration_cap" check_primary(ad, hand, h, maps)
        @test_throws "requires iteration_cap" check_primary(a, hand, h, maps)
        @test_throws "requires iteration_cap" check_primary(ad, b, h, maps)
    end

    @testset "The penalty sweep uses the recorded weight" begin
        mktempdir() do dir
            high = joinpath(DATA, "primary_lambda10.0_convergence.csv")
            low = "primary_lambda0.1"
            cp(high, joinpath(dir, low * "_convergence.csv"))
            @test_throws "penalty weight" convergence(low, dir)
            cp(high, joinpath(dir, "two_targets_convergence.csv"))
            @test_throws "penalty weight" convergence("two_targets", dir)
            @test convergence(low).parameters == 2091
            @test convergence("window_1500").parameters == 6916
        end
    end

    @testset "Cylinder summaries, models and histories" begin
        label = "cuda_lambda0.001"
        s, model = inversion3d(label)
        control, early = inversion3d(label * "_50")
        @test_throws "3D summary and model" check_cylinder(s, early)
        @test_throws "3D summary and model" check_cylinder(control, model)
        @test_throws "voxel coordinates" check_cylinder(s, subset(model, findall(<=(40), model.k)))
        changed = deepcopy(model)
        changed.target[1] = 1 - changed.target[1]
        @test_throws "target mask" check_cylinder(s, changed)
        @test_nowarn check_cap(merge(control, (; iteration_cap=50)), 50, label)
        @test_throws "iteration_cap" check_cap(merge(control, (; iteration_cap=300)), 50, label)
        mktempdir() do dir
            stem = "inversion3d_$label"
            summary = joinpath(dir, stem * "_summary.csv")
            cp(joinpath(DATA, stem * "_50_summary.csv"), summary)
            @test_throws "requires iteration_cap=300" inversion3d(label, dir)
            # With the cap of the full run, the 50 completed iterations still fail the request.
            rows = readlines(summary)
            h = findfirst(!startswith('#'), rows)
            fields = String.(split(rows[h+1], ','))
            fields[only(findall(==("iteration_cap"), split(rows[h], ',')))] = "300"
            rows[h+1] = join(fields, ',')
            write(summary, join(rows, '\n') * "\n")
            @test_throws "requested mode" inversion3d(label, dir)
            cp(joinpath(DATA, stem * "_summary.csv"), summary; force=true)
            @test_throws "missing supporting table" inversion3d(label, dir)
            cp(joinpath(DATA, stem * "_50_history.csv"), joinpath(dir, stem * "_history.csv"))
            @test_throws "iteration sequence" inversion3d(label, dir)
        end
    end

    @testset "A partial block sweep cannot select a new memory minimum" begin
        blocks = table(joinpath(BENCH, "blocks_primary.csv"))
        @test length(check_block_sweep(subset(blocks, reverse(eachindex(blocks.mode))))) == 14
        # A legitimate exploratory length must not win the published sweep.
        extra = subset(blocks, [eachindex(blocks.mode); only(findall(==(192), blocks.block_size))])
        extra.block_size[end] = 172
        extra.record_bytes[end] = 24 * 2091 * 172
        extra.replayed_steps[end] = 5 * 172
        extra.held_bytes[end] = minimum(blocks.held_bytes) - 1
        @test_throws "block lengths" check_block_sweep(extra)
        short = subset(blocks, findall(in((0, 16, 1028)), blocks.block_size))
        @test_throws "block lengths" check_block_sweep(short)
        k = findfirst(==(128), blocks.block_size)
        @test_throws "block lengths" check_block_sweep(subset(blocks, [eachindex(blocks.mode); k]))
        wrong = deepcopy(blocks)
        wrong.loops[k] = "regions"
        @test_throws "primary window" check_block_sweep(wrong)
        @test_throws "primary window" check_block_sweep(merge(blocks, (; record_bytes=zero(blocks.record_bytes))))
    end

    @testset "Loop and sweep costs refer to their stated grids" begin
        t = table(joinpath(BENCH, "blocks_primary.csv"))
        t.state_bytes[only(findall(==(1028), t.block_size))] *= 2
        @test_throws "state size" check_loop_grid(t, "primary"; sweep=true)
        t = table(joinpath(BENCH, "loops_fine.csv"))
        k = only(findall(==("window"), t.loops))
        t.block_size[k] = 8
        @test_throws "incorrect predicted block count" check_loop_grid(t, "fine")
        # Even an internally consistent count for blocks of eight is
        # incompatible with the fine grid's declared restart schedule.
        @test t.nt[k] == 4112
        t.predicted_blocks[k] = 514
        @test_throws "loop schedule" check_loop_grid(t, "fine")
    end

    @testset "Both gradients use the same five-shot finite difference" begin
        g = table(joinpath(BENCH, "gradients_primary.csv"))
        @test survey_error(g) == survey_error(subset(g, reverse(eachindex(g.method))))
        for method in ("hand", "checkpoint")
            @test_throws "missing five-shot" survey_error(subset(g, findall(!=(method), g.method)))
            k = findfirst(==(method), g.method)
            for (field, value) in ((:shots, 1), (:observations_sha256, "other"), (:fd_step, 1.0))
                bad = deepcopy(g)
                getproperty(bad, field)[k] = value
                @test_throws "gradient inputs" survey_error(bad)
            end
            bad = deepcopy(g)
            bad.gradient_dot_direction[k] *= -1
            @test_throws "directional error" survey_error(bad)
        end
    end

    @testset "Acquisition, derivative directions and sweep grids" begin
        g = table(joinpath(DATA, "gradient_checks.csv"))
        @test_throws "gradient check grid" check_directions(subset(g, 1:18))
        duplicate = deepcopy(g)
        duplicate.relative_step[2] = duplicate.relative_step[1]
        @test_throws "gradient steps" check_directions(duplicate)
        bad = deepcopy(g)
        bad.relative_error[end] = 0
        @test_throws "directional check" check_directions(bad)
        @test_nowarn check_directions(subset(g, reverse(eachindex(g.solver))))

        geo = table(joinpath(DATA, "primary_geometry.csv"))
        arrivals = table(joinpath(DATA, "interface_arrival.csv"))
        @test_throws "interface acquisition" check_arrivals(subset(arrivals, 1:178), geo)
        arrivals.receiver_x_m[2] = arrivals.receiver_x_m[1]
        @test_throws "interface acquisition" check_arrivals(arrivals, geo)
        arrivals = table(joinpath(DATA, "interface_arrival.csv"))
        k = findfirst(==("true"), arrivals.nearest)
        arrivals.nearest[k] = "false"
        @test_throws "nearest receiver" check_arrivals(arrivals, geo)

        for band in ("single_band", "dual_band")
            sweep = table(joinpath(DATA, "crosstalk_$band.csv"))
            @test_throws "cross-talk sweep" check_sweep(subset(sweep, [1, length(sweep.fraction)]), band)
            @test_throws "cross-talk sweep" check_sweep(sweep, "other_band")
            sweep.fraction[2] = sweep.fraction[1]
            @test_throws "cross-talk sweep" check_sweep(sweep, band)
        end
    end

    @testset "Each cost ratio follows from the counts of its table" begin
        # Split and scatter tables: each count over that of the forward row of the table.
        for (file, key, name) in (("split_primary.csv", :part, "split"), ("scatter_primary.csv", :form, "scatter"))
            t = table(joinpath(BENCH, file))
            @test_nowarn check_forward_ratios(subset(t, reverse(eachindex(t.instructions))), key, name)
            for (column, change) in ((:instructions_over_forward, x -> 0.0), (:instructions, x -> x + 1))
                bad = deepcopy(t)
                getproperty(bad, column)[end] = change(getproperty(bad, column)[end])
                @test_throws "$name table disagrees with its counts" check_forward_ratios(bad, key, name)
            end
        end
        # 2D loop and block tables: one forward count per loop structure and the hand adjoint of the table.
        for file in ("loops_primary.csv", "loops_fine.csv", "blocks_primary.csv")
            t = table(joinpath(BENCH, file))
            @test_nowarn check_ratios(subset(t, reverse(eachindex(t.mode))))
            k = findlast(==("ad"), t.mode)
            for column in (:instructions_over_forward, :instructions_over_hand)
                bad = deepcopy(t)
                getproperty(bad, column)[k] *= 1 + 1e-9
                @test_throws "disagree with the counts of its table" check_ratios(bad)
            end
        end
    end

    @testset "The object fit uses one model, profile and final training step" begin
        object(name) = table(joinpath(DATA, "dispersive_joint", "primary_$name.csv"))
        m = only_row(object("four_material_metrics"))
        model = object("four_material_model")
        profile = only_row(object("four_material_profile"))
        h = object("four_material_history")
        @test check_object_map(m, model) == (model.estimated_support .== "true")
        @test_nowarn check_object_map(m, subset(model, reverse(eachindex(model.x))))
        for case in ("four_material_noise", "common_support_fixed_poles")
            stats, image = only_row(object(case * "_metrics")), object(case * "_model")
            @test_nowarn check_object_map(stats, subset(image, reverse(eachindex(image.x))))
        end
        @test_throws "metrics and model" check_object_map(m, object("common_support_fixed_poles_model"))
        @test_throws "metrics and model" check_object_map(m, object("four_material_noise_model"))
        @test_throws "metrics and model" check_object_map(m, merge(model, (; tau_s=model.tau_s .* 1e9)))
        @test_throws "object cells" check_object_map(m, subset(model, 2:length(model.x)))
        @test_nowarn check_object_history(m, h, profile)
        k = findfirst(==("boundary"), h.stage)
        @test_throws "history, profile" check_object_history(m, subset(h, 1:k), profile)
        @test_throws "history, profile" check_object_history(m, h, merge(profile, (; free_loss_native=profile.profile_loss_native)))
    end

    @testset "The fixed image agrees at each cell" begin
        joint = table(joinpath(DATA, "joint_runs", "joint_true_poles_lambda0_maps.csv"))
        control = table(joinpath(DATA, "joint_runs", "joint_image_eps_sigma_maps.csv"))
        @test_nowarn check_fixed_image(subset(control, reverse(eachindex(control.i))), joint)
        @test_throws "window" check_fixed_image(subset(control, 2:length(control.i)), joint)
        # Exchange two host estimates. This preserves the two summary statistics.
        k = findfirst(==(4), control.eps_true)
        j = findfirst(i -> control.eps_true[i] == 4 && control.eps_est[i] != control.eps_est[k],
                      eachindex(control.i))
        control.eps_est[k], control.eps_est[j] = control.eps_est[j], control.eps_est[k]
        @test_throws "differs from the joint image" check_fixed_image(control, joint)
    end

    @testset "Noise rows and their collected copy" begin
        mktempdir() do dir
            folder = joinpath(dir, "noise_runs")
            cp(joinpath(DATA, "noise_runs"), folder)
            summary = joinpath(dir, "noise_summary.csv")
            lines = readlines(joinpath(DATA, "noise_summary.csv"))
            header = findfirst(!startswith('#'), lines)
            reverse!(lines, header+1, length(lines))
            write(summary, join(lines, '\n') * "\n")
            @test length(noise_runs(dir)) == 60
            write(summary, join([lines; last(lines)], '\n') * "\n")
            @test_throws "duplicate key" noise_runs(dir)
            write(summary, join(lines[1:end-1], '\n') * "\n")
            @test_throws "noise summary disagrees" noise_runs(dir)
            # Simulate one seed rerun before collection.
            path = joinpath(folder, "noise_10dB_seed_1.csv")
            seed = readlines(path)
            column = findfirst(==("iterations"), split(seed[end-1], ','))
            fields = String.(split(last(seed), ','))
            fields[column] = "1"
            seed[end] = join(fields, ',')
            write(path, join(seed, '\n') * "\n")
            write(summary, join(lines, '\n') * "\n")
            @test_throws "noise summary disagrees" noise_runs(dir)
            # Once the rows agree again, the recorded cap still has to be
            # right. A matching summary is not evidence of a full campaign.
            function campaign(cap; note="# Julia 1.13.5, run A\n")
                open(summary, "w") do io
                    header = "snr_db,seed,iterations,iteration_cap\n"
                    print(io, header)
                    for db in 10:10:60, seed in 1:10
                        limit = (db, seed) == (10, 1) ? cap : 300
                        line = "$db,$seed,$limit,$limit\n"
                        write(joinpath(folder, "noise_$(db)dB_seed_$(seed).csv"), note * header * line)
                        print(io, line)
                    end
                end
            end
            # Every seed file names the code that wrote it, and all name the same code.
            campaign(300; note="")
            @test_throws "noise provenance" noise_runs(dir)
            campaign(300)
            @test length(noise_runs(dir)) == 60
            write(path, replace(read(path, String), "run A" => "run B"))
            @test_throws "noise provenance" noise_runs(dir)
            campaign(1)
            @test_throws "iteration_cap" noise_runs(dir)
        end
    end

    @testset "Count and memory checks apply to the sweep and the fine grid" begin
        for (file, scale, sweep) in (("blocks_primary.csv", "primary", true), ("loops_fine.csv", "fine", false))
            t = table(joinpath(BENCH, file))
            k = first(findall(==("window"), t.loops))
            r = at(t, k)
            @test isequal(check_count(r), r)
            # A count is a positive whole number, and a call cannot hold more memory than it allocates.
            for change in ((; instructions=r.instructions + 0.5), (; instructions=0.0),
                           (; held_bytes=r.allocated_bytes + 1), (; held_bytes=0.0))
                @test_throws "invalid count or memory" check_count(merge(r, change))
            end
            bad = deepcopy(t)
            bad.allocated_bytes[k] = r.held_bytes - 1
            @test_throws "invalid count or memory" check_loop_grid(bad, scale; sweep)
        end
    end

    @testset "The call includes the recorded data and every predicted block" begin
        b = table(joinpath(BENCH, "blocks_primary.csv"))
        k = only(findall(==(128), b.block_size))
        # Eight field states and one block of three Float64 values per window cell.
        b.held_bytes[k] = 8 * 1_206_400 + 128 * 3 * 8 * 2091 - 1
        @test_throws "2D memory is smaller" check_loop_grid(b, "primary"; sweep=true)
        c = table(joinpath(BENCH, "ad3d_extruded.csv"))
        j = only(findall(==("two_level"), c.method))
        r = at(c, j)
        predicted = 5 * r.block_intercept + 1312 * r.block_slope
        @test_throws "not predicted from short blocks" check_3d_count(merge(r, (; instructions=predicted - 1)))
        c.held_bytes[j] = 4 * 478_176_000 + 319 * 9 * 8 * 85731 - 1
        @test_throws "3D memory is smaller" check_3d_grid(c, "extruded")
        c = table(joinpath(BENCH, "ad3d_cylinder.csv"))
        c.hand_history_bytes[only(findall(==("hand_adjoint_poles"), c.method))] ÷= 2
        @test_throws "3D hand history" check_3d_grid(c, "cylinder")
    end

    @testset "The thread table counts each setting once against its own forward solve" begin
        trials = table(joinpath(BENCH, "threads_primary.csv"))
        @test sort(collect(zip(trials.default_threads, trials.interactive_threads))) == [(1, 0), (2, 0)]
        @test all(k -> trials.ad_over_forward[k] == trials.ad_instructions[k] / trials.forward_instructions[k],
                  eachindex(trials.default_threads))
    end

    @testset "The 3D reference grid and default schedules agree with the headers" begin
        cylinder() = table(joinpath(BENCH, "ad3d_cylinder.csv"))
        native(t) = only(findall(==("native_two_level"), t.method))
        t = cylinder()
        t.nt[native(t)] = 320
        @test_throws "wrong 3D grid" check_3d_grid(t, "cylinder")
        t = cylinder()
        t.segment_size[native(t)] += t.block_size[native(t)]
        @test_throws "wrong native 3D schedule" check_3d_grid(t, "cylinder")
        t = cylinder()
        t.replayed_steps[only(findall(==("two_level"), t.method))] -= 1
        @test_throws "replay" check_3d_grid(t, "cylinder")
    end

    @testset "CSV columns preserve empty and mixed fields" begin
        mktempdir() do dir
            file = joinpath(dir, "sample.csv")
            write(file, "# study\nx,y,z,empty\n1,03,-0.0,\n,4,Inf,\n2,label,NaN,\n")
            t = table(file)
            @test isequal(t.x, [1.0, NaN, 2.0])
            @test t.y == ["03", "4", "label"]
            @test isequal(t.z, [-0.0, Inf, NaN])
            @test t.empty == ["", "", ""]
            write(file, "i,j\n1,2\n2\n")
            @test_throws "missing field" table(file)
            write(file, "i,j\n1,2,3\n")
            @test_throws "extra field" table(file)
        end
    end

    @testset "Benchmark parts and the schedules of the forward step as it stands" begin
        r = row(table(joinpath(BENCH, "ad3d_cylinder.csv")), :method, "native_two_level")
        @test isequal(check_3d_count(r), r)
        for change in ((; instructions=0.0), (; instructions=r.instructions + 0.5), (; held_bytes=r.allocated_bytes + 1))
            @test_throws "invalid 3D count or memory" check_3d_count(merge(r, change))
        end
        # The blocks of a gradient are predicted from short blocks; a forward solve or hand adjoint has none.
        for change in ((; block_slope=NaN), (; block_slope=0.0), (; predicted_blocks=0.0))
            @test_throws "not predicted from short blocks" check_3d_count(merge(r, change))
        end
        e = row(table(joinpath(BENCH, "ad3d_extruded.csv")), :method, "hand_adjoint")
        @test isequal(check_3d_count(e), e)
        for change in ((; block_slope=1.0), (; predicted_blocks=1.0))
            @test_throws "not predicted from short blocks" check_3d_count(merge(e, change))
        end
        sweep = table(joinpath(BENCH, "ad3d_cylinder_native.csv"))
        @test_nowarn check_scale(sweep, "cylinder_native")
        # 560 = 43 * 13 + 1. The last step must be counted directly, also
        # for a two-level schedule that ends with a short segment.
        for name in ("native_block_13", "native_two_level_13_91")
            tail = row(sweep, :method, name)
            @test tail.predicted_blocks == 43
            # 43 blocks of 13 predicted steps and an independently counted tail.
            predicted = 43 * (tail.block_intercept + 13 * tail.block_slope)
            @test valid_prediction(merge(tail, (; instructions=predicted + 1)), false)
            @test !valid_prediction(merge(tail, (; instructions=predicted - 1)), false)
            @test_throws "not predicted from short blocks" check_3d_count(merge(tail, (; predicted_blocks=44)))
        end
        @test_throws "3D methods" check_scale(subset(sweep, 1:2), "cylinder_native")
        @test_throws "3D methods" check_scale(subset(sweep, 1:length(sweep.method)-1), "cylinder_native")
        invalid = deepcopy(sweep)
        invalid.block_size[1] += 1
        @test_throws "block and segment" check_scale(invalid, "cylinder_native")
        sweep.restart_bytes[1] += 1
        @test_throws "checkpoint or replay" check_scale(sweep, "cylinder_native")
        mktempdir() do dir
            for name in readdir(BENCH)
                startswith(name, "ad3d") && endswith(name, ".csv") || continue
                cp(joinpath(BENCH, name), joinpath(dir, name))
            end
            joined = joinpath(dir, "ad3d.csv")
            lines = readlines(joined)
            header = findfirst(!startswith('#'), lines)
            reverse!(lines, header+1, length(lines))
            write(joined, join(lines, '\n') * "\n")
            @test ad3d(dir).method == reverse(ad3d().method)
            write(joined, join([lines; last(lines)], '\n') * "\n")
            @test_throws "duplicate key" ad3d(dir)
            write(joined, join(lines, '\n') * "\n")
            part = joinpath(dir, "ad3d_cylinder.csv")
            lines = readlines(part)
            header = findfirst(!startswith('#'), lines)
            write(part, join(lines[1:header+1], '\n') * "\n")
            @test_throws "3D methods" ad3d(dir)
        end
    end
end
