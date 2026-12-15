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
legacy(r) = (; (k => v for (k, v) in pairs(r) if k ∉ (:iteration_cap, :stop_reason))...)

@testset "Complete experiment inputs" begin
    @test isempty(MISSING)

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
                             "numThreeDPeak", "numThreeDAdRmse", "numWindowPathDifference")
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

    @testset "Primary termination and history" begin
        t = table(joinpath(DATA, "primary_summary.csv"))
        ad = legacy(row(t, :gradient, "checkpointed_ad"))
        hand = legacy(row(t, :gradient, "hand_adjoint"))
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
        @test_throws "require iteration_cap" check_primary(first_step, merge(hand, (; iterations=1)), subset(h, 1:2), maps)
        @test_throws "require iteration_cap" check_primary(merge(ad, (; iteration_cap=300)), b, h, maps)
        @test_throws "require iteration_cap" check_primary(merge(ad, (; stop_reason="line_search")), b, h, maps)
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

        @test_throws "require iteration_cap" check_primary(ad, hand, h, maps)
        @test_throws "require iteration_cap" check_primary(a, hand, h, maps)
        @test_throws "require iteration_cap" check_primary(ad, b, h, maps)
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
        extra.peak_memory_rise_bytes[end] = minimum(blocks.peak_memory_rise_bytes) - 1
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
        t.block_size[only(findall(==("window"), t.loops))] = 8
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

    @testset "Each paired cost is consistent with the forward reference" begin
        for (file, key) in (("split_primary.csv", :part), ("scatter_primary.csv", :form))
            t = table(joinpath(BENCH, file))
            @test_nowarn check_pass_times(t, key)
            t.paired_over_forward[end] = 0.0
            @test_throws "paired time" check_pass_times(t, key)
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
            function campaign(cap)
                open(summary, "w") do io
                    header = "snr_db,seed,iterations,iteration_cap\n"
                    print(io, header)
                    for db in 10:10:60, seed in 1:10
                        limit = (db, seed) == (10, 1) ? cap : 300
                        line = "$db,$seed,$limit,$limit\n"
                        write(joinpath(folder, "noise_$(db)dB_seed_$(seed).csv"), header * line)
                        print(io, line)
                    end
                end
            end
            campaign(300)
            @test length(noise_runs(dir)) == 60
            for source in readdir(folder; join=true)
                write(source, "# Julia 1.13.5, run A\n" * read(source, String))
            end
            @test length(noise_runs(dir)) == 60
            write(path, replace(read(path, String), "run A" => "run B"))
            @test_throws "noise provenance" noise_runs(dir)
            campaign(1)
            @test_throws "iteration_cap" noise_runs(dir)
        end
    end

    @testset "Paired 2D timing bounds apply to the sweep and fine grid" begin
        for file in ("blocks_primary.csv", "loops_fine.csv")
            t = table(joinpath(BENCH, file))
            r = at(t, first(findall(==("window"), t.loops)))
            @test_nowarn check_2d_time(r)
            high = r.median_seconds / r.own_forward_minimum_seconds
            @test_throws "paired times" check_2d_time(merge(r, (; paired_over_forward=nextfloat(high))))
            @test_throws "2D minimum" check_2d_time(merge(r, (; minimum_seconds=2r.median_seconds)))
        end
    end

    @testset "Thread cost uses each repetition once and its own forward time" begin
        trials = table(joinpath(BENCH, "threads_primary.csv"))
        # Repetitions in a process share the same load but are distinct rows.
        @test all(k -> at(trials, k) in TIMING_LOADS, eachindex(trials.repetition))
        pair = (; repetition=[1, 2], other_load_processors=[5.0, 5.0])
        @test quoted_load_bound([pair], [at(pair, 1)]) == "5"
        @test_throws "quoted timing row" quoted_load_bound([subset(pair, 2:2)], [at(pair, 1)])
        @test_nowarn check_thread_repetitions(subset(trials, reverse(eachindex(trials.repetition))))
        @test load_bound([19.95, 19.0]) == "20"
        @test_throws "processor load" load_bound([20.01, 19.0])
        @test_throws "processor load" load_bound([NaN, 19.0])
        ids = findall(==(2), trials.default_threads)
        duplicate = collect(eachindex(trials.repetition))
        duplicate[last(ids)] = first(ids)
        @test_throws "complete set" check_thread_repetitions(subset(trials, duplicate))
        shifted = deepcopy(trials)
        shifted.repetition[ids] .+= 1
        @test_throws "complete set" check_thread_repetitions(shifted)
        wrong = deepcopy(trials)
        wrong.forward_seconds[first(ids)] *= 2
        @test_throws "paired times" check_thread_ratios(wrong)
    end

    @testset "The 3D reference grid and default schedule agree with the headers" begin
        t = previous3d("cylinder")
        t.nt[only(findall(==("two_level"), t.method))] = 320
        @test_throws "wrong 3D grid" check_3d_grid(t, "cylinder"; previous=true)
        t = table(joinpath(BENCH, "ad3d_cylinder.csv"))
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

    @testset "Benchmark parts and the historical schedule" begin
        r = row(previous3d("cylinder"), :method, "two_level")
        @test_nowarn check_3d_time(r)
        @test_throws "paired cost" check_3d_time(merge(r, (; paired_over_forward=100.0)))
        e = row(table(joinpath(BENCH, "ad3d_extruded.csv")), :method, "two_level")
        @test_throws "3D hand reference" check_3d_time(merge(e, (; hand_adjoint_minimum_seconds=e.hand_adjoint_seconds / 2)))
        sweep = previous3d("cylinder_blocks")
        @test_throws "3D methods" check_scale(subset(sweep, 1:2), "cylinder_blocks")
        @test_throws "3D methods" check_scale(subset(sweep, 1:length(sweep.method)-1), "cylinder_blocks")
        invalid = deepcopy(sweep)
        invalid.block_size[1] += 1
        @test_throws "block and segment" check_scale(invalid, "cylinder_blocks")
        sweep.restart_bytes[1] += 1
        @test_throws "checkpoint or replay" check_scale(sweep, "cylinder_blocks")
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
