include(joinpath(@__DIR__, "..", "examples", "run_fwi_noisy_multiseed.jl"))

@testset verbose = true "Noisy multi-seed resume helpers" begin
    function rewrite_cache_row(source::String, destination::String,
                               prefix::String, replacement::String)
        lines = readlines(source)
        matches = findall(line -> startswith(line, prefix), lines)
        length(matches) == 1 || error("expected exactly one cache row with prefix $prefix")
        lines[only(matches)] = replacement
        write(destination, join(lines, '\n') * "\n")
        return destination
    end

    @test fixed_length_loss_history([4.0, 2.0], 5) == [4.0, 2.0, 2.0, 2.0, 2.0]
    @test _accepted_loss_iterations(
        fixed_length_loss_history([4.0, 2.0], 5),
    ) == 1
    @test_throws ArgumentError fixed_length_loss_history(Float64[], 5)
    @test_throws DimensionMismatch fixed_length_loss_history([3.0, 2.0], 1)
    @test_throws ArgumentError fixed_length_loss_history([3.0, NaN], 3)

    @test parse_noise_schedule("40,30,20", "2") == ([40, 30, 20], 2)
    @test_throws ArgumentError parse_noise_schedule("40,40", "2")
    @test_throws ArgumentError parse_noise_schedule("40,30", "1")

    mktempdir() do directory
        destination = joinpath(directory, "atomic.txt")
        write(destination, "previous\n")
        chmod(destination, 0o640)
        original_mode = filemode(destination) & 0o777
        @test_throws ErrorException _atomic_write(destination) do io
            write(io, "partial replacement\n")
            error("injected writer failure")
        end
        @test read(destination, String) == "previous\n" # failed write is invisible
        @test isempty(filter(name -> startswith(name, ".atomic.txt.tmp-"),
                             readdir(directory))) # failed staging is cleaned
        _atomic_write(destination) do io
            write(io, "complete replacement\n")
        end
        @test read(destination, String) == "complete replacement\n"
        @test filemode(destination) & 0o777 == original_mode

        clean_path = joinpath(directory, "clean.csv")
        profile = [4.0, 5.0, 6.0]
        clean_recovery = 100.0 * 14.0 / 15.0
        save_clean_cache(clean_path, 1.0, 15.0, 14.0, clean_recovery, 80.0, profile)
        # Windows exposes the read-only attribute in place of POSIX group permissions.
        @test filemode(clean_path) & 0o777 == (Sys.iswindows() ? 0o666 : 0o644)
        clean = load_clean_cache(clean_path, length(profile))
        @test clean !== nothing
        @test clean.profile == profile
        @test clean.peak_true == 15.0
        @test isnothing(load_clean_cache(clean_path, length(profile) + 1))

        clean_negative_rmse = joinpath(directory, "clean_negative_rmse.csv")
        rewrite_cache_row(clean_path, clean_negative_rmse, "rmse,", "rmse,-1.0")
        @test isnothing(load_clean_cache(clean_negative_rmse, length(profile)))

        clean_bad_recovery = joinpath(directory, "clean_bad_recovery.csv")
        rewrite_cache_row(clean_path, clean_bad_recovery, "recovery,", "recovery,99.0")
        @test isnothing(load_clean_cache(clean_bad_recovery, length(profile)))

        clean_bad_profile = joinpath(directory, "clean_bad_profile.csv")
        rewrite_cache_row(clean_path, clean_bad_profile, "profile_2,", "profile_2,26.0")
        @test isnothing(load_clean_cache(clean_bad_profile, length(profile)))

        clean_wrong_identity = joinpath(directory, "clean_wrong_identity.csv")
        clean_lines = readlines(clean_path)
        clean_lines[1] = "# unrelated cache"
        write(clean_wrong_identity, join(clean_lines, '\n') * "\n")
        @test isnothing(load_clean_cache(clean_wrong_identity, length(profile)))

        clean_convergence_path = joinpath(directory, "clean_convergence.csv")
        write(clean_convergence_path,
              "# Full-domain clean reference (Fig. 7 setup), max_iter=4\n" *
              "$CLEAN_CONVERGENCE_COLUMNS\n" *
              "0,10.0,2.0\n" *
              "1,8.0,1.0\n" *
              "2,6.0,0.5\n")
        clean_convergence = load_clean_convergence(
            clean_convergence_path, 4, 40.0,
        )
        @test clean_convergence !== nothing
        @test clean_convergence.n_iter == 2
        @test clean_convergence.loss == [10.0, 8.0, 6.0]
        @test isnothing(load_clean_convergence(
            joinpath(directory, "missing_clean_convergence.csv"), 4, 40.0,
        ))
        @test isnothing(load_clean_convergence(
            clean_convergence_path, 4, 39.0,
        ))

        clean_convergence_nonmonotone =
            joinpath(directory, "clean_convergence_nonmonotone.csv")
        rewrite_cache_row(
            clean_convergence_path, clean_convergence_nonmonotone,
            "1,", "1,11.0,1.0",
        )
        @test isnothing(load_clean_convergence(
            clean_convergence_nonmonotone, 4, 40.0,
        ))

        clean_convergence_bad_gradient =
            joinpath(directory, "clean_convergence_bad_gradient.csv")
        rewrite_cache_row(
            clean_convergence_path, clean_convergence_bad_gradient,
            "1,", "1,8.0,-1.0",
        )
        @test isnothing(load_clean_convergence(
            clean_convergence_bad_gradient, 4, 40.0,
        ))

        seed_path = seed_cache_path(directory, 40, 14001)
        losses = [10.0, 8.0, 8.0]
        seed_recovery = 100.0 * 15.5 / 15.0
        save_seed_cache(seed_path, 40, 14001, 40.1, 12.0, 2.5,
                        15.0, 15.5, seed_recovery, 20.0, losses, profile)
        seed = load_seed_cache(seed_path, length(losses), length(profile), 40, 14001)
        @test seed !== nothing
        @test seed.loss == losses
        @test seed.n_iter == 1 # one strict decrease followed by resume padding
        @test seed.profile == profile
        @test isnothing(load_seed_cache(seed_path, length(losses),
                                        length(profile), 30, 13001))
        @test load_seed_cache_for_run(
            seed_path, length(losses), length(profile), 40, 14001, true,
        ) !== nothing
        missing_during_replay = joinpath(directory, "missing_during_replay.csv")
        @test isnothing(load_seed_cache_for_run(
            missing_during_replay, length(losses), length(profile),
            40, 14002, false,
        ))
        @test_throws ErrorException load_seed_cache_for_run(
            missing_during_replay, length(losses), length(profile),
            40, 14002, true,
        )

        seed_negative_runtime = joinpath(directory, "seed_negative_runtime.csv")
        rewrite_cache_row(seed_path, seed_negative_runtime,
                          "runtime_s,", "runtime_s,0,-12.0")
        @test isnothing(load_seed_cache(seed_negative_runtime, length(losses),
                                        length(profile), 40, 14001))

        seed_bad_scalar_index = joinpath(directory, "seed_bad_scalar_index.csv")
        rewrite_cache_row(seed_path, seed_bad_scalar_index,
                          "runtime_s,", "runtime_s,1,12.0")
        @test isnothing(load_seed_cache(seed_bad_scalar_index, length(losses),
                                        length(profile), 40, 14001))

        seed_wrong_snr = joinpath(directory, "seed_wrong_snr.csv")
        rewrite_cache_row(seed_path, seed_wrong_snr,
                          "snr_actual,", "snr_actual,0,50.0")
        @test isnothing(load_seed_cache(seed_wrong_snr, length(losses),
                                        length(profile), 40, 14001))

        seed_nonmonotone_loss = joinpath(directory, "seed_nonmonotone_loss.csv")
        rewrite_cache_row(seed_path, seed_nonmonotone_loss,
                          "loss,2,", "loss,2,11.0")
        @test isnothing(load_seed_cache(seed_nonmonotone_loss, length(losses),
                                        length(profile), 40, 14001))

        seed_nonterminal_padding = joinpath(directory, "seed_nonterminal_padding.csv")
        rewrite_cache_row(seed_path, seed_nonterminal_padding,
                          "loss,2,", "loss,2,10.0")
        @test isnothing(load_seed_cache(seed_nonterminal_padding, length(losses),
                                        length(profile), 40, 14001))

        seed_negative_loss = joinpath(directory, "seed_negative_loss.csv")
        rewrite_cache_row(seed_path, seed_negative_loss,
                          "loss,2,", "loss,2,-1.0")
        @test isnothing(load_seed_cache(seed_negative_loss, length(losses),
                                        length(profile), 40, 14001))

        seed_bad_recovery = joinpath(directory, "seed_bad_recovery.csv")
        rewrite_cache_row(seed_path, seed_bad_recovery,
                          "recovery,", "recovery,0,99.0")
        @test isnothing(load_seed_cache(seed_bad_recovery, length(losses),
                                        length(profile), 40, 14001))

        seed_bad_reduction = joinpath(directory, "seed_bad_reduction.csv")
        rewrite_cache_row(seed_path, seed_bad_reduction,
                          "reduction,", "reduction,0,19.0")
        @test isnothing(load_seed_cache(seed_bad_reduction, length(losses),
                                        length(profile), 40, 14001))

        seed_bad_profile = joinpath(directory, "seed_bad_profile.csv")
        rewrite_cache_row(seed_path, seed_bad_profile,
                          "profile,2,", "profile,2,26.0")
        @test isnothing(load_seed_cache(seed_bad_profile, length(losses),
                                        length(profile), 40, 14001))

        seed_unknown_scalar = joinpath(directory, "seed_unknown_scalar.csv")
        rewrite_cache_row(seed_path, seed_unknown_scalar,
                          "runtime_s,", "unexpected,0,12.0")
        @test isnothing(load_seed_cache(seed_unknown_scalar, length(losses),
                                        length(profile), 40, 14001))

        seed_duplicate_header = joinpath(directory, "seed_duplicate_header.csv")
        duplicate_header_lines = readlines(seed_path)
        insert!(duplicate_header_lines, 3, "key,index,value")
        write(seed_duplicate_header, join(duplicate_header_lines, '\n') * "\n")
        @test isnothing(load_seed_cache(seed_duplicate_header, length(losses),
                                        length(profile), 40, 14001))

        seed_duplicate_identity = joinpath(directory, "seed_duplicate_identity.csv")
        duplicate_identity_lines = readlines(seed_path)
        insert!(duplicate_identity_lines, 2, duplicate_identity_lines[1])
        write(seed_duplicate_identity, join(duplicate_identity_lines, '\n') * "\n")
        @test isnothing(load_seed_cache(seed_duplicate_identity, length(losses),
                                        length(profile), 40, 14001))

        malformed_path = joinpath(directory, "malformed.csv")
        open(malformed_path, "w") do io
            write(io, "# Per-seed cache (resume aid), SNR=40dB, seed=14001\n")
            write(io, "key,index,value\nloss,1,NaN\n")
        end
        @test isnothing(load_seed_cache(malformed_path, 1, 1, 40, 14001))

        live_path = joinpath(directory, "fwi_noisy_multiseed_records_live.csv")
        write(live_path,
              "# stale diagnostic file\n" *
              "snr_db,seed_id,snr_actual_db,runtime_s,loss_initial,loss_final,loss_reduction_pct,rmse,peak_true,peak_est,peak_recovery_pct\n" *
              "40,14001,40.1,12.0,10.0,8.0,20.0,2.5,15.0,15.5,$seed_recovery\n" *
              "40,14001,40.1,12.0,10.0,8.0,20.0,2.5,15.0,15.5,$seed_recovery\n" *
              "40,14002,40.0,1.0,1.0,1.0,0.0,1.0,15.0,15.0,100.0\n")
        rebuild_live_records!(directory, [40], 2,
                              length(losses), length(profile))
        live_lines = filter(line -> !isempty(line) && !startswith(line, "#"),
                            readlines(live_path))
        @test live_lines[1] ==
              "snr_db,seed_id,snr_actual_db,runtime_s,accepted_iterations,loss_initial,loss_final,loss_reduction_pct,rmse,peak_true,peak_est,peak_recovery_pct"
        @test length(live_lines) == 2 # header plus the sole authoritative cache
        live_cells = split(live_lines[2], ',')
        @test live_cells[1:2] == ["40", "14001"]
        @test parse(Int, live_cells[5]) == 1
        @test parse(Float64, live_cells[6]) == losses[1]
        @test parse(Float64, live_cells[7]) == losses[end]

        aggregate_record = (
            snr_db=40, seed_id=14001, snr_actual_db=40.1, runtime_s=12.0,
            accepted_iterations=seed.n_iter, loss_initial=losses[1],
            loss_final=losses[end], loss_reduction_pct=20.0, rmse=2.5,
            peak_true=15.0, peak_est=15.5,
            peak_recovery_pct=seed_recovery,
        )
        records_path, _, _ = write_aggregate_csvs(
            directory, [aggregate_record], NamedTuple[], NamedTuple[],
            1.0, 14.0, clean_recovery, 80.0, 15.0,
        )
        aggregate_lines = filter(
            line -> !isempty(line) && !startswith(line, "#"),
            readlines(records_path),
        )
        @test aggregate_lines[1] == LIVE_RECORD_COLUMNS
        @test parse(Int, split(aggregate_lines[2], ',')[5]) == seed.n_iter

        @test_throws ErrorException validate_required_seed_caches(
            directory, [40], 2, length(losses), length(profile),
        )
        second_seed_path = seed_cache_path(directory, 40, 14002)
        save_seed_cache(second_seed_path, 40, 14002, 40.0, 13.0, 2.6,
                        15.0, 15.4, 100.0 * 15.4 / 15.0, 20.0,
                        losses, profile)
        @test isnothing(validate_required_seed_caches(
            directory, [40], 2, length(losses), length(profile),
        ))

        lock_path = noise_lock_path(directory)
        first = with_noise_lock(directory; stale_age=1.0, refresh=0.1) do
            @test isfile(lock_path) # held lock is externally visible
            return 1
        end
        second = with_noise_lock(directory; stale_age=1.0, refresh=0.1) do
            return 2
        end
        @test (first, second) == (1, 2) # release permits immediate reacquisition
        @test !ispath(lock_path) # do-block cleanup removes the pidfile

        held = FileWatching.Pidfile.mkpidlock(
            lock_path; wait=false, stale_age=1.0, refresh=0.1,
        )
        try
            @test_throws FileWatching.Pidfile.PidlockedError with_noise_lock(
                directory; stale_age=1.0, refresh=0.1,
            ) do
                return :should_not_run
            end
        finally
            close(held)
        end

        write(lock_path, "2147483647") # independently invalid local owner PID
        sleep(0.08) # exceed both the stale threshold and its 5x hard-age fallback
        recovered = with_noise_lock(directory; stale_age=0.01, refresh=0.005) do
            return :recovered
        end
        @test recovered == :recovered # stale dead-owner lock is recoverable
        @test !ispath(lock_path)
    end
end
