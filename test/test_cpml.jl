@testset verbose = true "CPML" begin

    @testset "Representable gains on a long grid axis" begin
        # At x=2^1014 the product with dt is subnormal. At 2^1018 the
        # denominator of the peak also overflows and the graded sigma
        # is subnormal. Half-depth, unit kappa and zero alpha give c=b-1.
        layer=CPMLParams(npml=1,sigma_fac=16.,kappa_max=1.,alpha_max=0.)
        for x in (0x1p1014,0x1p1018)
            g=YeeGrid3D(5,5,5;spacing=(x,1.,1.),npml=1,kappa_max=1.)
            cfg=FDTDConfig(5,5,x,1.,g.dt,1,layer,SourceConfig(1e7,3,3,0.),[3],[3])
            two=GPRADFWI.init_cpml(cfg).ch_x[1]
            three=GPRADFWI._yee3_axis_profile(g,1,true,Float64).c[1]
            for (gain,factor) in ((two,big(layer.sigma_fac)),(three,-log(big(g.reflection))))
                sigma=factor*(g.order+1)*big(.5)^g.order/(2big(eta0)*x)
                expected=Float64(expm1(-sigma*g.dt/big(eps0)))
                @test abs(expected) > floatmin()
                # The subnormal graded conductivity has at least 49 bits.
                @test gain ≈ expected rtol=8eps()
            end
        end
        # The ratio also survives when both products overflow.
        @test GPRADFWI._pml_peak(0x1p1023,3,2eta0,0x1p1023) == 2/eta0
    end

    @testset "Finite passive limits on graded strips" begin
        config=create_config(nx=7, ny=7, dx=.01, fc=1e9, npml=2,
                             src_ix=3, src_iy=3, rx_iy=3, rx_ix_list=[3], nt=3)
        layer=CPMLParams(npml=2,order=800,alpha_max=0.,kappa_max=3.,sigma_fac=1.)
        steep=FDTDConfig(7,7,config.dx,config.dy,config.dt,3,layer,config.source,config.rx_ix,config.rx_iy)
        p=GPRADFWI.init_cpml(steep)
        @test all(isfinite,p.ch_x) && all(isfinite,p.ch_y)
        @test p.bh_x[2]==1 && p.ch_x[2]==0
        z=zeros(7,7)
        @test iszero(run_forward!(steep,ones(7,7),z,z,z,zeros(3)))
        # In weak damping b rounds to one while its convolution coefficient
        # remains representable. In large stretching κσ can overflow.
        b,c,_=GPRADFWI._pml2_coefficients(.25,2,32,1.,1.,0.,eps0)
        @test b==1
        @test c ≈ -(.25^32) rtol=2eps()
        # On the first interior electric node d = 1/2. The decay differs
        # from one by two ulps, but the convolution gain still has full precision.
        weak=CPMLParams(npml=2,sigma_fac=1e-15,kappa_max=1.,alpha_max=0.)
        cfg=FDTDConfig(7,7,config.dx,config.dy,config.dt,3,weak,config.source,config.rx_ix,config.rx_iy)
        prof=GPRADFWI.init_cpml(cfg)
        rate=big(weak.sigma_fac)*2*(1//2)^3/(big(eta0)*big(cfg.dx))
        gain=Float64(expm1(-rate*big(cfg.dt)/big(eps0)))
        @test prof.be_x[2] < 1
        @test prof.ce_x[2] ≈ gain rtol=4eps() # rounded profile and exponent
        _,c,_=GPRADFWI._pml2_coefficients(1.,2,3,1e200,1e200,0.,eps0)
        @test c ≈ expm1(-1.)/1e200 rtol=2eps()
    end

    # ── Category A: PML distance functions ────────────────────────────────

    @testset "PML distance — E-nodes" begin
        pml_dist_e = GPRADFWI._pml_distance_e
        n = 100
        npml = 10

        # At left boundary edge (i=1): distance = (10-1+1)/10 = 1.0
        @test pml_dist_e(1, n, npml) == 1.0  # outermost PML cell

        # At PML-interior interface (i=npml=10): distance = (10-10+1)/10 = 0.1
        @test pml_dist_e(npml, n, npml) == 1.0 / npml  # innermost PML cell

        # Just inside interior (i=npml+1=11): not in PML
        @test pml_dist_e(npml + 1, n, npml) == -1.0  # outside PML

        # At right boundary edge (i=n=100): distance = (100-(100-10))/10 = 1.0
        @test pml_dist_e(n, n, npml) == 1.0  # outermost right PML cell

        # Interior cell: should return -1.0
        @test pml_dist_e(50, n, npml) == -1.0  # mid-domain
    end

    @testset "PML distance — H-nodes (half-integer offset)" begin
        pml_dist_h = GPRADFWI._pml_distance_h
        n = 100
        npml = 10

        # At left boundary (i=1): distance = (10-1+0.5)/10 = 0.95
        @test pml_dist_h(1, n, npml) == 0.95  # half-cell offset from E-node

        # H-node distance should differ from E-node by 0.5/npml
        pml_dist_e = GPRADFWI._pml_distance_e
        for i in 1:npml
            de = pml_dist_e(i, n, npml)
            dh = pml_dist_h(i, n, npml)
            @test isapprox(de - dh, 0.5 / npml; atol=1e-15)  # half-cell shift
        end
    end

    # ── Category A: PML profile ───────────────────────────────────────────

    @testset "PML profile — polynomial grading" begin
        pml_profile = GPRADFWI._pml_profile
        npml = 10
        order = 3
        sigma_opt = 1.0  # normalized
        kappa_max = 11.0
        alpha_max = 0.05

        # At d=0 (interior boundary): σ=0, κ=1, α=α_max
        s0, k0, a0 = pml_profile(0.0, npml, order, sigma_opt, kappa_max, alpha_max)
        @test s0 == 0.0   # σ = σ_opt · 0^order = 0
        @test k0 == 1.0   # κ = 1 + (κ_max-1)·0^order = 1
        @test a0 == alpha_max  # α = α_max·(1-0) = α_max

        # At d=1 (outer boundary): σ=σ_opt, κ=κ_max, α=0
        s1, k1, a1 = pml_profile(1.0, npml, order, sigma_opt, kappa_max, alpha_max)
        @test s1 == sigma_opt  # σ = σ_opt · 1^order
        @test k1 == kappa_max  # κ = 1 + (κ_max-1)·1
        @test a1 == 0.0        # α = α_max·(1-1) = 0

        # At d=0.5: σ = σ_opt·0.125, κ = 1+10·0.125 = 2.25, α = 0.025
        s5, k5, a5 = pml_profile(0.5, npml, order, sigma_opt, kappa_max, alpha_max)
        @test isapprox(s5, sigma_opt * 0.5^order; atol=1e-15)
        @test isapprox(k5, 1.0 + (kappa_max - 1.0) * 0.5^order; atol=1e-15)
        @test isapprox(a5, alpha_max * 0.5; atol=1e-15)
    end

    # ── Category B: Monotonicity ──────────────────────────────────────────

    @testset "Profile monotonicity" begin
        pml_profile = GPRADFWI._pml_profile
        npml = 10
        order = 3
        sigma_opt = 1.0
        kappa_max = 11.0
        alpha_max = 0.05

        # σ and κ must increase from d=0 to d=1
        # α must decrease from d=0 to d=1
        ds = range(0, 1; length=50)
        sigmas = Float64[]
        kappas = Float64[]
        alphas = Float64[]
        for d in ds
            s, k, a = pml_profile(d, npml, order, sigma_opt, kappa_max, alpha_max)
            push!(sigmas, s)
            push!(kappas, k)
            push!(alphas, a)
        end

        # σ(d) monotonically non-decreasing
        @test all(diff(sigmas) .>= 0.0)  # polynomial grading: d^m is monotone
        # κ(d) monotonically non-decreasing
        @test all(diff(kappas) .>= 0.0)
        # α(d) monotonically non-increasing
        @test all(diff(alphas) .<= 0.0)
    end

    # ── Category A: CPML coefficient computation ──────────────────────────

    @testset "CPML coefficients b and c" begin
        # Verify b = exp(-(σ/κ + α)·dt/ε₀)
        # and    c = σ/(σκ + κ²α)·(b - 1)
        config = create_config(
            nx=40, ny=30, dx=0.01, fc=300e6, npml=5,
            src_ix=20, src_iy=10, rx_iy=5, rx_ix_list=[20],
            nt=10
        )
        cpml = GPRADFWI.init_cpml(config)

        # Check a PML cell on the left boundary (i=1)
        pml_profile = GPRADFWI._pml_profile
        pml_dist_e = GPRADFWI._pml_distance_e
        de = pml_dist_e(1, config.nx, config.cpml.npml)
        sigma_opt_x = config.cpml.sigma_fac * (config.cpml.order + 1) / (2.0 * eta0 * config.dx)
        se, ke, ae = pml_profile(de, config.cpml.npml, config.cpml.order,
                                  sigma_opt_x, config.cpml.kappa_max, config.cpml.alpha_max)

        b_expected = exp(-(se / ke + ae) * config.dt / eps0)
        # c = σ/(σκ + κ²α)·(b-1), handle division carefully
        c_expected = se / (se * ke + ke^2 * ae) * (b_expected - 1.0)

        @test isapprox(cpml.be_x[1], b_expected; rtol=1e-14)  # rtol=1e-14: exp well-conditioned
        @test isapprox(cpml.ce_x[1], c_expected; rtol=1e-12)  # rtol=1e-12: (b-1) near zero subtractive cancellation
    end

    # ── Category D: Interior cells have zero CPML ─────────────────────────

    @testset "Interior cells: zero CPML coefficients" begin
        config = create_config(
            nx=40, ny=30, dx=0.01, fc=300e6, npml=5,
            src_ix=20, src_iy=10, rx_iy=5, rx_ix_list=[20],
            nt=10
        )
        cpml = GPRADFWI.init_cpml(config)

        # Interior cells (away from PML) should have b=0, c=0
        mid_x = config.nx ÷ 2
        mid_y = config.ny ÷ 2
        @test cpml.be_x[mid_x] == 0.0  # no PML in interior
        @test cpml.ce_x[mid_x] == 0.0
        @test cpml.be_y[mid_y] == 0.0
        @test cpml.ce_y[mid_y] == 0.0
    end

    # ── Category B: Auxiliary field sizes ──────────────────────────────────

    @testset "Auxiliary ψ field dimensions" begin
        npml = 8
        config = create_config(
            nx=50, ny=40, dx=0.005, fc=500e6, npml=npml,
            src_ix=25, src_iy=10, rx_iy=5, rx_ix_list=[25],
            nt=10
        )
        cpml = GPRADFWI.init_cpml(config)

        # ψ fields should be sized (npml × ny) for x-boundaries
        @test size(cpml.psi_ezx_x1) == (npml, config.ny)
        @test size(cpml.psi_ezx_x2) == (npml, config.ny)
        @test size(cpml.psi_hyx_x1) == (npml, config.ny)
        @test size(cpml.psi_hyx_x2) == (npml, config.ny)

        # ψ fields should be sized (nx × npml) for y-boundaries
        @test size(cpml.psi_ezy_y1) == (config.nx, npml)
        @test size(cpml.psi_ezy_y2) == (config.nx, npml)
        @test size(cpml.psi_hxy_y1) == (config.nx, npml)
        @test size(cpml.psi_hxy_y2) == (config.nx, npml)

        # All initialized to zero
        @test all(cpml.psi_ezx_x1 .== 0.0)
        @test all(cpml.psi_ezy_y1 .== 0.0)
    end

    @testset "Magnetic update places the right and top CPML histories on staggered nodes" begin
        nx, ny, npml = 24, 20, 4
        config = create_config(; nx, ny, npml, dx=0.01, fc=300e6,
                               src_ix=12, src_iy=10, rx_ix_list=[12], rx_iy=10, nt=2)
        state, profiles = GPRADFWI._wave_workspace(config)
        # This polynomial has distinct, exactly representable Yee differences in both axes.
        state.Ez .= [i^2 + 3i*j - 2j^2 for i in 1:nx, j in 1:ny]
        right_x = nx-npml:nx-1
        top_y = ny-npml:ny-1
        delta_x = [2i + 1 + 3j for i in right_x, j in 1:ny]
        delta_y = [3i - 4j - 2 for i in 1:nx, j in top_y]
        expected_x = delta_x .* profiles.ch_x[right_x]
        expected_y = delta_y .* permutedims(profiles.ch_y[top_y])
        ax, ay = config.dt/(mu0*config.dx), config.dt/(mu0*config.dy)

        GPRADFWI._update_H!(state.Hx, state.Hy, state.Ez, ax, ay, profiles, nx, ny, state)
        @test state.psi_hyx_x2 == expected_x
        @test state.psi_hxy_y2 == expected_y
        expected_hy = ax .* (delta_x ./ profiles.kappa_hx[right_x] .+ expected_x)
        expected_hx = -ay .* (delta_y ./ permutedims(profiles.kappa_hy[top_y]) .+ expected_y)
        @test state.Hy[right_x,:] ≈ expected_hy rtol=8eps(Float64)
        @test state.Hx[:,top_y] ≈ expected_hx rtol=8eps(Float64)

        # Holding E fixed gives psi₂ = (1 + b) psi₁ at every physical H node.
        GPRADFWI._update_H!(state.Hx, state.Hy, state.Ez, ax, ay, profiles, nx, ny, state)
        @test state.psi_hyx_x2 ≈ expected_x .* (1 .+ profiles.bh_x[right_x]) rtol=8eps(Float64)
        @test state.psi_hxy_y2 ≈ expected_y .* (1 .+ permutedims(profiles.bh_y[top_y])) rtol=8eps(Float64)
    end

    @testset "Zero-width CPML is a finite no-PML configuration" begin
        config = create_config(
            nx=20, ny=18, dx=0.01, fc=300e6, npml=0,
            src_ix=10, src_iy=9, rx_iy=9, rx_ix_list=[8, 10, 12], nt=20,
        )
        cpml = GPRADFWI.init_cpml(config)
        @test GPRADFWI._pml_distance_e(config.nx, config.nx, 0) == -1.0
        @test GPRADFWI._pml_distance_h(config.nx, config.nx, 0) == -1.0
        @test all(isfinite, vcat(cpml.be_x, cpml.ce_x, cpml.bh_x, cpml.ch_x,
                                cpml.kappa_ex, cpml.kappa_hx, cpml.be_y,
                                cpml.ce_y, cpml.bh_y, cpml.ch_y,
                                cpml.kappa_ey, cpml.kappa_hy))
        @test size(cpml.psi_ezx_x1) == (0, config.ny)
        @test size(cpml.psi_ezy_y1) == (config.nx, 0)

        eps_inf = fill(4.0, config.nx, config.ny)
        rec = run_forward!(config, eps_inf, zeros(size(eps_inf)),
                           zeros(size(eps_inf)), zeros(size(eps_inf)),
                           create_source(config))
        @test all(isfinite, rec)
    end
end

@testset "CPML profiles mirror each other and scale with their own axis" begin
    b0 = create_config(nx=40, ny=33, dx=0.01, fc=300e6, npml=6, src_ix=20, src_iy=16, rx_iy=16, rx_ix_list=[20], nt=10)
    c = FDTDConfig(b0.nx, b0.ny, b0.dx, 1.7 * b0.dy, b0.dt, b0.nt, b0.cpml, b0.source, b0.rx_ix, b0.rx_iy)
    p = GPRADFWI.init_cpml(c)
    n = c.cpml.npml
    for (be, ce, ke, bh, ch, kh, N) in ((p.be_x, p.ce_x, p.kappa_ex, p.bh_x, p.ch_x, p.kappa_hx, c.nx),
                                        (p.be_y, p.ce_y, p.kappa_ey, p.bh_y, p.ch_y, p.kappa_hy, c.ny))
        # Electric node i mirrors node N+1-i, and the magnetic half-cell i mirrors half-cell N-i.
        for v in (be, ce, ke)
            @test v[1:n] == reverse(v[N-n+1:N])
        end
        for v in (bh, ch, kh)
            @test v[1:n] == reverse(v[N-n:N-1])
        end
        @test all(iszero, ce[n+1:N-n]) && all(iszero, ch[n+1:N-n-1])
        @test all(isone, ke[n+1:N-n]) && all(isone, kh[n+1:N-n-1])
    end
    # Outermost electric node of a y layer: depth 1, so sigma = 1.2*4/(2 eta0 dy), kappa = 11 and alpha = 0.
    sy = 1.2 * 4 / (2 * eta0 * c.dy)
    by = exp(-(sy / 11) * c.dt / eps0)
    @test p.be_y[1] ≈ by rtol=1e-14
    @test p.ce_y[1] ≈ (by - 1) / 11 rtol=1e-12
    # First magnetic half-cell of the high x layer: depth 0.5/6 of the layer.
    d = 0.5 / 6
    sx, kx, ax = 1.2 * 4 / (2 * eta0 * c.dx) * d^3, 1 + 10 * d^3, 0.05 * (1 - d)
    bx = exp(-(sx / kx + ax) * c.dt / eps0)
    @test p.bh_x[c.nx-n] ≈ bx rtol=1e-14
    @test p.ch_x[c.nx-n] ≈ sx * (bx - 1) / (sx * kx + kx^2 * ax) rtol=1e-12
    @test p.kappa_hx[c.nx-n] ≈ kx rtol=1e-14
end

@testset "A ten-cell CPML returns less than 0.2% of a pulse" begin
    # The reference is the same source and receiver in a box of 501 cells, whose walls lie 250
    # cells away: the shortest echo path of 485 cells is longer than the 420 cells that light
    # travels in the 600 steps of the record. The echo is the difference from that trace.
    function trace(n, npml; soil=false)
        s = (n + 1) ÷ 2
        c = create_config(nx=n, ny=n, dx=0.01, fc=500e6, npml=npml, src_ix=s, src_iy=s, rx_iy=s, rx_ix_list=[s + 15], nt=600)
        e, d, t, g = soil ? (4.0, 4.0, 0.3e-9, 0.005) : (1.0, 0.0, 0.0, 0.0)
        return run_forward!(c, fill(e, n, n), fill(d, n, n), fill(t, n, n), fill(g, n, n), create_source(c))[:, 1]
    end
    for soil in (false, true)
        reference = trace(501, 0; soil)
        echo(npml) = norm(trace(81, npml; soil) - reference) / norm(reference)
        # Measured 4.5e-4 in vacuum and 2.2e-4 in the Debye soil (-67 and -73 dB); the layer of
        # five cells returns 1.4e-2 and 5.8e-3, and bare walls 2.0 and 0.11.
        @test echo(10) < 2e-3
        @test echo(5) < 5e-2
        @test echo(10) < echo(5) / 10
        @test echo(0) > (soil ? 0.05 : 1.0)
    end
end
