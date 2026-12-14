using Test, LinearAlgebra, GPRADFWI, Enzyme, Random

@testset "Masked electric trajectories for the hand adjoint" begin
    for width in (0, 2)
        config = create_config(nx=13, ny=11, dx=0.01, fc=650e6, npml=width,
                               src_ix=5, src_iy=5, rx_iy=5, rx_ix_list=[5, 5, 8], nt=30)
        nx, ny = config.nx, config.ny
        e, s = fill(2.4, nx, ny), fill(0.004, nx, ny)
        d, t = fill(1.3, nx, ny), fill(0.3e-9, nx, ny)
        t[5, 5] = 0.0                      # instantaneous pole at the source
        t[7, 6] = config.dt / 100          # finite pole faster than one step
        t[nx-1, ny-1] = config.dt / 2     # stiff case on an interior CPML node
        mask = falses(nx, ny)
        mask[5, 5] = mask[7, 6] = mask[nx-1, ny-1] = true
        wave = zeros(config.nt)
        wave[1:3] .= [8e-4, -3e-4, 1e-4]
        obs = run_forward!(config, e .+ 0.3 .* mask, d, t, s .+ 0.001 .* mask, wave)

        for mode in (:eps_inf, :sigma, :both)
            x = mode === :eps_inf ? e[mask] : mode === :sigma ? s[mask] :
                vec(permutedims(hcat(e[mask], s[mask])))
            args = (config, obs, wave, e, d, t, s, mask, mode)
            compact = hand_adjoint_gradient(x, args...; return_value=true)
            oracle = fd_gradient(y -> forward_misfit(y, args...), x; h=1e-6)
            @test compact.misfit ≈ forward_misfit(x, args...) rtol=1e-13
            # Compare each block separately so the larger conductivity norm
            # cannot conceal an error in permittivity.
            for indices in (mode === :both ? (1:2:length(x), 2:2:length(x)) : (eachindex(x),))
                @test norm(compact.gradient[indices]-oracle[indices]) / norm(oracle[indices]) < 2e-7
            end
            if mode === :both
                ad = zeros(length(x))
                Enzyme.autodiff(Reverse, forward_misfit, Active, Duplicated(x, ad), map(Const, args)...)
                for indices in (1:2:length(x), 2:2:length(x))
                    @test norm(ad[indices]-compact.gradient[indices]) / norm(oracle[indices]) < 2e-12
                end
            end
            full = hand_adjoint_gradient(x, args...; diagnostics=true)
            @test keys(full) == (:gradient, :gradient_map, :synthetic, :tape, :store_all_bytes)
            @test norm(full.gradient-compact.gradient) / norm(compact.gradient) < 2e-13
            @test full.store_all_bytes == sum(sizeof(getfield(full.tape, k))
                                               for k in fieldnames(typeof(full.tape)))
            @test hand_adjoint_gradient(x, config, obs, wave, e, d, t, s, Matrix(mask), mode) ≈
                  compact.gradient rtol=1e-14
        end
        # A malformed background formerly reached unchecked flat-parameter writes.
        @test_throws DimensionMismatch hand_adjoint_gradient(e[mask], config, obs, wave,
            e[1:3, 1:3], d, t, s, mask)
        bad_obs = copy(obs)
        bad_obs[end, 1] = NaN
        @test_throws ArgumentError hand_adjoint_gradient(config, bad_obs, wave, e, d, t, s, mask)
    end
end

include(joinpath(@__DIR__, "..", "examples", "estimate_3d_resources.jl"))
@testset "3D resource projections count distinct state and communication arrays" begin
    args = (; npml=1, poles=2, block_size=3, shots=5, receivers=7,
            active_shots=2, parameters=11, partitions=(2,1,1))
    x = estimate_3d_resources((4,5,6), 7; args...)
    @test x.field_bytes == 6 * 120 * 8
    @test x.polarization_bytes == 2 * 3 * 120 * 8
    @test x.cpml_bytes == (30+24+20) * 2 * 4 * 8
    @test x.per_shot_store_all_bytes == 8 * (5760+5760+4736)
    @test x.per_shot_restart_bytes == 2 * x.state_bytes
    @test x.simultaneous_block_trajectory_bytes == 2 * (2+4) * x.state_bytes
    @test x.survey_receiver_bytes == 5*7*7*8
    @test x.shot_group_gradient_reduce_sent_bytes == (2-1)*11*8
    # One face of 5*6 nodes: two tangential E one way and two tangential H the other way,
    # one message each (the subdomain test below).
    @test x.halo_sent_bytes_per_step_per_shot == 30*4*8
    @test x.halo_messages_per_step_per_shot == 2
    @test x.replay_steps_per_survey == 6*5
    @test x.survey_disk_checkpoint_io_bytes == 2 * 2 * 16256 * 5
    @test x.checkpointed_survey_halo_sent_bytes == (2*7+6)*5*30*4*8
    @test x.checkpointed_survey_halo_messages == (2*7+6)*5*2
    # The record of a step may differ from one state, as in reverse-mode AD.
    @test x.record_bytes_per_step == x.state_bytes == 16256
    @test x.per_shot_restart_states == 2 && x.per_shot_block_bytes == 4 * x.state_bytes
    r = estimate_3d_resources((4,5,6), 7; args..., record_bytes_per_step=1000)
    @test r.record_bytes_per_step == 1000
    @test r.per_shot_store_all_bytes == 16256 + 7*1000
    @test r.per_shot_block_bytes == 16256 + 3*1000
    @test r.per_shot_restart_bytes == x.per_shot_restart_bytes
    @test r.simultaneous_block_trajectory_bytes == 2 * (2*16256 + 16256 + 3*1000)
    @test_throws ArgumentError estimate_3d_resources((4,5,6), 7; args..., record_bytes_per_step=0)
    # Two levels: 37 steps in 13 blocks of 3 and 4 segments of 4 blocks hold
    # 3 segment states and 3 block states and replay 3*12 + (13-4)*3 steps,
    # the counts that test_ad3d.jl finds for `ad_gradient3d`.
    two = estimate_3d_resources((4,5,6), 37; args..., segment_size=12)
    @test two.per_shot_restart_states == 6 && two.per_shot_restart_bytes == 6 * 16256
    @test two.replay_steps_per_survey == 5 * 63
    # Kept on disk, the starts of blocks 2 to 13 are each written and read once.
    @test two.survey_disk_checkpoint_io_bytes == 2 * 12 * 16256 * 5
    @test two.per_shot_block_bytes == x.per_shot_block_bytes
    @test two.checkpointed_survey_halo_messages == (2*37+63)*5*2
    level = estimate_3d_resources((4,5,6), 37; args...)
    @test level.per_shot_restart_states == 12 && level.replay_steps_per_survey == 5 * 36
    whole = estimate_3d_resources((4,5,6), 37; args..., segment_size=39)
    @test whole.per_shot_restart_states == 12 && whole.replay_steps_per_survey == 5 * 36
    long = estimate_3d_resources((4,5,6), 7; args..., block_size=9, segment_size=18)
    @test long.per_shot_restart_states == 0 && iszero(long.replay_steps_per_survey)
    @test long.per_shot_block_bytes == 8 * 16256
    @test_throws ArgumentError estimate_3d_resources((4,5,6), 37; args..., segment_size=7)
    @test_throws ArgumentError estimate_3d_resources((4,5,6), 37; args..., segment_size=0)
    one = estimate_3d_resources((4,5,6), 1; args..., npml=0, poles=0, partitions=(1,1,1))
    @test iszero(one.cpml_bytes + one.polarization_bytes + one.per_shot_restart_bytes)
    @test iszero(one.halo_sent_bytes_per_step_per_shot)
    huge = estimate_3d_resources((100000,100000,100000), 1000; args...)
    @test huge.per_shot_store_all_bytes > typemax(Int64)
    # Each complete two-step segment replays both steps to reach the next
    # segment and its first step to reverse the first block.
    nt = typemax(Int)
    many_steps = estimate_3d_resources((4,5,6), nt; args..., block_size=1, segment_size=2)
    @test many_steps.replay_steps_per_survey == 3 * big(nt ÷ 2) * args.shots
    @test_throws ArgumentError estimate_3d_resources((4,5,6), 7; args..., npml=2)
    @test_throws ArgumentError estimate_3d_resources((4,5,6), 7; args..., active_shots=6)
    @test_throws ArgumentError estimate_3d_resources((4,5,6), 7; args..., partitions=(5,1,1))
    wide = create_config(nx=10^6, ny=10^6, dx=0.01, fc=300e6, npml=10,
                         src_ix=5, src_iy=5, rx_ix_list=[5], rx_iy=5, nt=10^6)
    @test_throws OverflowError hand_adjoint_store_all_bytes(wide)
end

# The halo of estimate_3d_resources: across a face normal to axis A, the update of the
# subdomain below needs the two tangential E components of the first layer above before its
# magnetic update, and the subdomain above needs the two tangential H components of the last
# layer below before its electric update. NaN in every other value beyond the face must not
# reach a subdomain's update, and NaN in any one of the four components must.
@testset "A 3D subdomain step needs two tangential components of each field across a face" begin
    G = GPRADFWI
    rng = MersenneTwister(17)
    n = (12, 11, 10)
    grid = YeeGrid3D(n...; spacing=0.01, npml=2)
    field(lo, hi) = lo .+ (hi - lo) .* rand(rng, n...)
    model = DebyeModel3D(field(1.0, 9.0), field(0.0, 0.05); strengths=(field(0.0, 5.0),),
                         relaxation_times=(field(0.1e-9, 1e-9),))
    ctx = G._yee3_prepare(grid, model, nothing, Float64)
    g, dc, profiles = ctx.g, ctx.dc, ctx.profiles
    start = G._yee3_state(ctx.backend, g, 1, Float64)
    for a in (start.E..., start.H..., start.Q..., start.psiH..., start.psiE...)
        a .= randn(rng, size(a))
    end
    hsweep!(s) = (G._yee3_hsweeps!(s, profiles, g, 1:n[3]); s)
    esweep!(s) = (G._yee3_esweeps!(s, dc, dc, profiles, g, 1:n[3]); s)
    half = hsweep!(deepcopy(start))     # H half a step later
    whole = esweep!(deepcopy(half))     # E and the polarization one step later
    "NaN in E, H and Q at the layers `layers` of axis A, except the (field, component) pairs `keep`."
    function poison!(s, A, layers; keep=())
        for (name, parts) in ((:E, s.E), (:H, s.H), (:Q, s.Q)), C in 1:3
            (name, C) in keep || (selectdim(parts[C], A, layers) .= NaN)
        end
        return s
    end
    same(a, b, A, layers) = all(C -> selectdim(a[C], A, layers) == selectdim(b[C], A, layers), 1:3)
    for A in 1:3, K in (g.p[A], n[A] ÷ 2)
        tangential = filter(!=(A), 1:3)
        below, above = 1:K, (K+1):n[A]
        # The magnetic update below the face reads the tangential E of layer K+1 and nothing else above.
        halo_e(components) = poison!(poison!(deepcopy(start), A, (K+2):n[A]), A, (K+1):(K+1);
                                     keep=[(:E, C) for C in components])
        @test same(hsweep!(halo_e(tangential)).H, half.H, A, below)
        for C in tangential
            @test !same(hsweep!(halo_e(filter(!=(C), tangential))).H, half.H, A, below)
        end
        @test same(hsweep!(poison!(deepcopy(start), A, below)).H, half.H, A, above)
        # The electric update above the face reads the tangential H of layer K and nothing else below.
        halo_h(components) = poison!(poison!(deepcopy(half), A, 1:(K-1)), A, K:K; keep=[(:H, C) for C in components])
        s = esweep!(halo_h(tangential))
        @test same(s.E, whole.E, A, above) && same(s.Q, whole.Q, A, above)
        for C in tangential
            @test !same(esweep!(halo_h(filter(!=(C), tangential))).E, whole.E, A, above)
        end
        s = esweep!(poison!(deepcopy(half), A, above))
        @test same(s.E, whole.E, A, below) && same(s.Q, whole.Q, A, below)
    end
end
