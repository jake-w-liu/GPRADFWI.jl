using Test, LinearAlgebra, GPRADFWI

@testset "Checkpointed Debye–CPML reverse" begin
    nx, ny, nt = 16, 13, 37
    source_cell = CartesianIndex(8, 6)
    cfg = create_config(nx=nx, ny=ny, dx=0.012, fc=750e6, npml=3,
                        src_ix=8, src_iy=6, rx_ix_list=[4, 8, 8, 13], rx_iy=6, nt=nt)
    wave = zeros(nt)
    wave[1:3] = [1e-4, -8e-5, 2e-5]
    eps_bg = fill(3.2, nx, ny)
    sigma = fill(0.004, nx, ny)
    deps = fill(1.3, nx, ny)
    tau = fill(0.27e-9, nx, ny)
    tau[5, 6] = 0.0      # instantaneous pole
    deps[13, 6] = 0.0    # nondispersive cell
    mask = falses(nx, ny)
    mask[source_cell] = mask[5, 6] = mask[13, 6] = mask[14, 6] = mask[8, 3] = true
    eps_true = copy(eps_bg)
    eps_true[mask] .+= 0.4
    sig_true = copy(sigma)
    sig_true[mask] .+= 0.001
    obs = run_forward!(cfg, eps_true, deps, tau, sig_true, wave)

    @testset "All restart arrays match independent state histories" begin
        _, tape = GPRADFWI.run_forward_hand_tape(cfg, eps_bg, deps, tau, sigma, wave)
        state, profiles = GPRADFWI._wave_workspace(cfg)
        dc = GPRADFWI._forward_coefficients(cfg, eps_bg, deps, tau, sigma)
        for n in 1:19
            GPRADFWI._wave_step!(state, dc, profiles, cfg, wave[n])
        end
        restart = map(copy, state)
        for n in 20:nt
            GPRADFWI._wave_step!(restart, dc, profiles, cfg, wave[n])
        end
        for name in keys(restart)
            reference = getproperty(tape, name)
            @test getproperty(state, name) ≈ reference[:, :, 20] rtol=5e-13
            @test getproperty(restart, name) ≈ reference[:, :, end] rtol=5e-13
        end
        sched = checkpoint_schedule(cfg; block_size=9)
        @test sched.nblocks == 5
        @test sched.checkpoints == 4
        @test sched.replayed_steps == 36
        @test sched.state_bytes == sum(sizeof, restart)
        @test sched.checkpoint_bytes == 4 * sum(sizeof, restart)
        @test_throws ArgumentError checkpoint_schedule(cfg; block_size=0)
        @test_throws ArgumentError checkpoint_schedule(cfg; npoles=0)
        two_poles = checkpoint_schedule(cfg; npoles=2, block_size=9)
        @test two_poles.state_bytes == sched.state_bytes + sizeof(Float64) * nx * ny
        # The default block length holds the fewest states, nt/B + 1.8B. For 37
        # steps B = round(sqrt(37/1.8)) = 5 (16.40 states, against 16.45 for 4 and
        # 16.97 for 6) in 8 blocks; for 1028 steps B = 24 (86.03, against 86.10
        # for 23 and 86.12 for 25).
        @test checkpoint_schedule(cfg).block_size == 5
        @test checkpoint_schedule(cfg).checkpoints == 7
        long = create_config(nx=nx, ny=ny, dx=0.012, fc=750e6, npml=3,
                             src_ix=8, src_iy=6, rx_ix_list=[4], rx_iy=6, nt=1028)
        @test checkpoint_schedule(long).block_size == 24
    end

    @testset "Source, duplicate receivers, CPML and parameter packing" begin
        for kind in (:eps_inf, :sigma, :both)
            x = if kind === :both
                vec(permutedims(hcat(eps_bg[mask], sigma[mask])))
            else
                kind === :sigma ? sigma[mask] : eps_bg[mask]
            end
            args = (cfg, obs, wave, eps_bg, deps, tau, sigma, mask, kind)
            objective(z) = forward_misfit(z, args...)
            result = checkpointed_gradient(x, args...; block_size=9)
            @test result.stats.checkpoint_bytes == result.schedule.checkpoint_bytes
            @test result.stats.replayed_steps == cfg.nt - 1
            # Centered component differences have independent perturbations in
            # the physical units of each parameter, including the source cell.
            grad_fd = map(eachindex(x)) do i
                delta = zeros(length(x))
                h = 1e-5 * abs(x[i])
                delta[i] = h
                (objective(x + delta) - objective(x - delta)) / (2h)
            end
            @test isapprox(result.misfit, objective(x); rtol=2e-13)
            @test norm(result.gradient - grad_fd) <= 2e-7 * norm(grad_fd)
            if kind === :eps_inf
                grad_hand = hand_adjoint_gradient(x, cfg, obs, wave, eps_bg, deps, tau, sigma, mask)
                @test result.gradient ≈ grad_hand rtol=2e-11
                for steps in (1, nt, typemax(Int))
                    result2 = checkpointed_gradient(x, args...; block_size=steps)
                    @test result2.gradient ≈ grad_hand rtol=2e-11
                    @test result2.misfit ≈ result.misfit rtol=2e-13
                end
                @test_throws DimensionMismatch checkpointed_gradient(x[1:end-1], args...)
            elseif kind === :both
                @test result.gradient[1:2:end] ≈ grad_fd[1:2:end] rtol=2e-7
                @test result.gradient[2:2:end] ≈ grad_fd[2:2:end] rtol=2e-7
            end
        end
    end

    @testset "Invalid shot samples fail before propagation" begin
        wave_bad = copy(wave)
        wave_bad[2] = NaN
        @test_throws ArgumentError run_forward!(cfg, eps_bg, deps, tau, sigma, wave_bad)
        obs_bad = copy(obs)
        obs_bad[end, end] = Inf
        args = (cfg, obs_bad, wave, eps_bg, deps, tau, sigma, mask, :eps_inf)
        @test_throws ArgumentError forward_misfit(eps_bg[mask], args...)
        @test_throws ArgumentError checkpointed_gradient(eps_bg[mask], args...)
    end

    @testset "One step without CPML" begin
        c = create_config(nx=7, ny=7, dx=0.01, fc=500e6, npml=0,
                          src_ix=4, src_iy=4, rx_ix_list=[4], rx_iy=4, nt=1)
        selected = falses(7, 7)
        selected[4, 4] = true
        e = fill(4.0, 7, 7)
        z = zeros(7, 7)
        w = [1e-4]
        amplitude = c.dt * w[1] / (eps0 * 4 * c.dx * c.dy)
        result = checkpointed_gradient([4.0], c, zeros(1, 1), w, e, z, z, z, selected)
        @test result.misfit ≈ amplitude^2 / 2 rtol=1e-14
        @test only(result.gradient) ≈ -amplitude^2 / 4 rtol=1e-14
        @test result.schedule.replayed_steps == 0
        @test result.schedule.checkpoint_bytes == 0
    end

    @testset "Rectangular cells and limiting CPML widths" begin
        for p in (0, 1, 4)
            base = create_config(nx=9, ny=11, dx=0.01, fc=500e6, npml=p, src_ix=5,
                                 src_iy=6, rx_ix_list=[2, 3, 5, 7, 8], rx_iy=6, nt=23)
            c = FDTDConfig(base.nx, base.ny, base.dx, 0.017, base.dt, base.nt,
                           base.cpml, base.source, base.rx_ix, base.rx_iy)
            e, d, t, s = fill(3.0, 9, 11), fill(0.7, 9, 11), fill(0.2e-9, 9, 11), fill(0.002, 9, 11)
            w = zeros(23)
            w[1] = 0.001
            reference, tape = GPRADFWI.run_forward_hand_tape(c, e, d, t, s, w)
            traces, snapshots = run_forward_snapshots(c, e, d, t, s, w, [23, 1])
            @test traces ≈ reference rtol=4e-14
            @test snapshots[1] ≈ tape.Ez[:, :, end] rtol=4e-14
            @test snapshots[2] ≈ tape.Ez[:, :, 2] rtol=4e-14
        end
    end
end

@testset "A first arrival with a small coefficient derivative" begin
    distance = 170
    c = create_config(nx=distance+5,ny=5,dx=.01,fc=500e6,npml=0,nt=distance+1,
                      src_ix=3,src_iy=3,rx_iy=3,rx_ix_list=[3,3+distance])
    e = fill(4.,c.nx,c.ny)
    d,t,s = zero(e),zero(e),zero(e)
    mask = falses(size(e))
    mask[3+distance,3] = true
    d[mask] .= 1.25
    t[mask] .= .2e-9
    w = zeros(c.nt)
    w[1] = 0x1p-10
    # Only the receiving cell is dispersive. Its first nonzero E depends
    # on tau through the final denominator B. Differentiate before rounding.
    h, D, area = big(c.dt), 4big(eps0), big(c.dx)^2
    H = big(.2e-9) + h/2
    B = D + big(eps0)*1.25h/H
    E = h*w[1]/(B*area) * (h^2/(D*big(mu0)*area))^distance
    expected = Float64(E^2*big(eps0)*1.25h/(B*H^2))
    @test expected > floatmin(Float64)
    for block_size in (21,c.nt)
        r = debye_gradient(c,zeros(c.nt,2),w,e,d,t,s,mask;block_size)
        # Allow rounding over the 170 field updates along the path.
        @test only(r.gradient.tau) ≈ expected rtol=3e-13
        @test r.stats.replayed_steps == r.schedule.replayed_steps
    end
end

@testset "A matched late pulse cannot erase an earlier 2D gradient" begin
    base = create_config(nx=5,ny=5,dx=1.,fc=1e6,npml=0,nt=2,
                         src_ix=3,src_iy=3,rx_iy=3,rx_ix_list=[3,4])
    c = FDTDConfig(5,5,1.,1.,4eps0,2,base.cpml,base.source,base.rx_ix,base.rx_iy)
    e = fill(4.,5,5)
    z = zero(e)
    mask = falses(size(e))
    mask[3,3] = true
    # cb = 1. Step two rounds to exactly the observed pulse. Only step one
    # contributes, with derivatives -E/4 and -E/2 in the two material units.
    scratch = Any[]
    for a in (0x1p-460,0x1p-510,0x1p-522), b in (0.5,0x1p450,0x1p451,0x1p482), block_size in (1,2), other in (0.,1.)
        w = [a,b]
        obs = run_forward!(c,e,z,z,z,w)
        @test obs[:,1] == w && iszero(obs[1,2])
        # The second channel cannot depend on the source cell at step one.
        obs[1,1], obs[1,2] = 0., other
        out = checkpointed_gradient([4.,0.],c,obs,w,e,z,z,z,mask,:both;block_size,scratch)
        @test out.misfit == a^2/2 + other^2/2
        @test out.stats.replayed_steps == out.schedule.replayed_steps + (b > 0x1p256 ? c.nt : 0)
        @test out.gradient ≈ -a^2 .* [.25,.5] rtol=4eps() # rounded denominator pullback
    end
end

@testset "A late pulse cannot erase an unrelated 2D derivative" begin
    b = create_config(nx=7,ny=7,dx=1.,fc=1e6,npml=0,nt=2,
                      src_ix=3,src_iy=3,rx_iy=3,rx_ix_list=[3,4,5])
    c = FDTDConfig(7,7,1.,1.,4eps0,2,b.cpml,b.source,b.rx_ix,b.rx_iy)
    e = fill(4.,7,7)
    z = zero(e)
    medium = MultiPoleDebyeMedium(cat(z,z;dims=3),cat(z,z;dims=3))
    mask = falses(size(e))
    scratch = Any[]
    for physics in ((z,z),(medium,)), block_size in (1,2),
            (a,peak) in ((0x1p-460,0x1p320),(0x1p-460,0x1p482),(0x1p-490,0x1p500),(0x1p-500,0x1p500),(0x1p-460,1.))
        w = [a,peak]
        # cb = 1. The first pulse reaches the neighbor in two steps.
        # A change there cannot affect the source receiver until step three.
        mask[3,3], mask[4,3] = false, true
        out = checkpointed_gradient([4.,0.],c,zeros(2,3),w,e,physics...,z,mask,:both;
                                    block_size,scratch)
        E = a*c.dt/mu0
        @test all(isapprox.(out.gradient,-E^2 .* [.25,.5];rtol=2e-14))
        if peak > 1.
            # At a drive of 2^500 the two cells can require different seeds.
            mask[3,3] = true
            pair = checkpointed_gradient([4.,4.],c,zeros(2,3),w,e,physics...,z,mask,:eps_inf;
                                         block_size,scratch)
            @test first(pair.gradient) ≈ -peak^2/4 rtol=2e-14
            @test last(pair.gradient) ≈ -E^2/4 rtol=2e-14
            if peak >= 0x1p450
                @test pair.stats.replayed_steps == 2 * (c.nt + pair.schedule.replayed_steps)
            end
        end

        # Match the late source. The far receiver still sees no field.
        # Its residual contributes to the loss but has zero derivative.
        mask[3,3], mask[4,3] = true, false
        obs = run_forward!(c,e,z,z,z,w)
        obs[1,1], obs[2,3] = 0., 0x1p500
        far = checkpointed_gradient([4.],c,obs,w,e,physics...,z,mask;block_size,scratch)
        @test far.misfit == 0x1p999
        @test only(far.gradient) ≈ -a^2/4 rtol=2e-14
    end
end

@testset "The 2D reverse sweep preserves extreme finite derivatives" begin
    c = create_config(nx=7, ny=7, dx=0.01, fc=500e6, npml=2, nt=1,
                      src_ix=3, src_iy=3, rx_iy=3, rx_ix_list=[3])
    e,d,t,s = map(v -> fill(v,7,7), (4.0,0.7,3c.dt,0.005))
    medium = MultiPoleDebyeMedium(cat(d,0.4d;dims=3),cat(t,2t;dims=3))
    mask = falses(7,7)
    mask[3,3] = true
    obs = zeros(1,1)
    for a in (1e-157,5e145,1e146), physics in ((d,t),(medium,))
        # Collocated first sample. Compute the electric denominator and
        # differentiate its reciprocal before rounding any product.
        h = big(c.dt)
        b = big(d[1])*h/(big(t[1])+h/2)
        if length(physics) == 1
            b += big(medium.deps[1,1,2])*h/(big(medium.tau[1,1,2])+h/2)
        end
        D = big(eps0)*(big(e[1])+b) + big(s[1])*h/2
        E = h*big(a)/(big(c.dx)*big(c.dy)*D)
        scale = -E^2/D
        expected = Float64.(scale .* [big(eps0), h/2])
        r = checkpointed_gradient([4.0,0.005], c, obs, [a], e, physics..., s, mask, :both)
        # Separate relative tests for the two physical units.
        @test all(isapprox.(r.gradient,expected;rtol=2e-14))
        @test r.misfit ≈ Float64(E^2/2) rtol=2e-14
        if length(physics) == 2
            time_grad = Float64(-scale*eps0*b/(big(t[1])+h/2))
            if isinf(time_grad)
                @test_throws DomainError debye_gradient(c,obs,[a],e,d,t,s,mask)
                continue
            end
            g = debye_gradient(c,obs,[a],e,d,t,s,mask).gradient
            @test only(g.eps_inf) ≈ expected[1] rtol=2e-14
            @test only(g.sigma) ≈ expected[2] rtol=2e-14
            @test only(g.deps) ≈ Float64(scale*eps0*h/(big(t[1])+h/2)) rtol=2e-14
            @test only(g.tau) ≈ time_grad rtol=2e-14
        end
    end
end

@testset "A late pulse cannot suppress an attenuated first arrival" begin
    distance = 100
    c = create_config(nx=distance+5,ny=5,dx=.01,fc=500e6,npml=0,nt=distance+1,
                      src_ix=3,src_iy=3,rx_iy=3,rx_ix_list=[3,3+distance])
    e = fill(16.,c.nx,c.ny)
    z = zero(e)
    mask = falses(size(e))
    mask[3+distance,3] = true
    w = zeros(c.nt)
    w[1], w[end] = 0x1p-10, 0x1p473
    data = zeros(c.nt,2)
    # One horizontal path reaches the last receiver on the last step.
    # Only its last electric update depends on the selected permittivity.
    h, D = big(c.dt), 16big(eps0)
    field = h*w[1]/(D*big(c.dx)^2) * (h^2/(D*big(mu0)*big(c.dx)^2))^distance
    expected = Float64(-field^2/16)
    @test abs(expected) > floatmin(Float64)
    scratch = Any[]
    for block_size in (17,c.nt)
        r = checkpointed_gradient([16.],c,data,w,e,z,z,z,mask;block_size,scratch)
        # Allow roundoff over the 100-cell propagation path.
        @test only(r.gradient) ≈ expected rtol=2e-13
        @test r.stats.replayed_steps == 2*(c.nt + r.schedule.replayed_steps)
    end
    fit = run_fwi(c,data,w,e,z,z,z,mask;gradient_backend=:enzyme,max_iter=0,verbose=false)
    @test only(fit.grad_norm_history) ≈ abs(expected) rtol=2e-13
end

@testset "A late pulse in the unit-seed range preserves the first arrival" begin
    distance = 103
    c = create_config(nx=distance+5,ny=5,dx=.005,fc=500e6,npml=0,nt=distance+1,
                      src_ix=3,src_iy=3,rx_iy=3,rx_ix_list=[3,3+distance])
    e = fill(16.,c.nx,c.ny)
    d,t,s = zero(e),zero(e),zero(e)
    mask = falses(size(e))
    mask[3+distance,3] = true
    d[mask] .= 1.25
    t[mask] .= .2e-9
    w = zeros(c.nt)
    w[1] = 0x1p-15
    # The final pulse cannot reach the selected receiver. Differentiate
    # its first arrival through the final electric denominator alone.
    h, D, area = big(c.dt), 16big(eps0), big(c.dx)^2
    H = big(.2e-9) + h/2
    B = D + big(eps0)*1.25h/H
    E = h*w[1]/(B*area) * (h^2/(D*big(mu0)*area))^distance
    expected = Float64(E^2*big(eps0)*1.25h/(B*H^2))
    @test expected > floatmin(Float64)
    scratch = Any[]
    for block_size in (15,c.nt), peak in (0x1p257,0x1p320,0x1p450,0x1p256)
        w[end] = peak
        r = debye_gradient(c,zeros(c.nt,2),w,e,d,t,s,mask;block_size,scratch)
        # Allow accumulated rounding along the 103-cell path.
        @test only(r.gradient.tau) ≈ expected rtol=3e-13
        replay = r.schedule.replayed_steps
        @test r.stats.replayed_steps == (peak > 0x1p256 ? c.nt + 2replay : replay)
    end
end
