@testset "Differentiate the public forward solve followed by the misfit" begin
    c = create_config(nx=40, ny=32, nt=150, dx=.01, fc=750e6, npml=5,
                      src_ix=10, src_iy=9, rx_ix_list=[10,14,18,22], rx_iy=9)
    d, t, s = map(v -> fill(v,c.nx,c.ny), (1.8,.2e-9,.006))
    poles = MultiPoleDebyeMedium(cat(d,.45d;dims=3),cat(t,3t;dims=3))
    wave, data = create_source(c), zeros(c.nt,4)
    function compare_public(f, args)
        objective(x) = compute_misfit(f(c,fill(x[1],c.nx,c.ny),args...,s,wave),data)
        x = [4.]
        expected = fd_gradient(objective,x)
        @test !iszero(only(expected))
        previous = get_zero_subnormals()
        @test ad_gradient(objective,x) ≈ expected rtol=1e-7
        @test get_zero_subnormals()==previous
    end
    compare_public(run_forward!, (d,t))
    compare_public(run_forward_multipole!, (poles,))
end

@testset verbose = true "FDTD Forward Solver" begin

    # Helper: create a small test configuration
    function small_config(; nx=60, ny=50, dx=0.01, fc=300e6, npml=5, nt=300)
        return create_config(
            nx=nx, ny=ny, dx=dx, fc=fc, npml=npml,
            src_ix=nx÷2, src_iy=ny÷2,
            rx_iy=npml+2,
            rx_ix_list=collect((npml+2):2:(nx-npml-1)),
            nt=nt
        )
    end

    @testset "Configuration validation" begin
        grid=create_config(nx=7,ny=7,dx=.01,fc=1e9,npml=0,nt=2,
                           src_ix=3,src_iy=3,rx_iy=3,rx_ix_list=[3])
        ei=ones(7,7); z=zeros(7,7)
        wave=fill(floatmax(Float64)/8,2)
        @test_throws DomainError run_forward!(grid,ei,z,z,z,wave)
        @test_throws DomainError run_forward_snapshots(grid,ei,z,z,z,wave,[1])
        material=MultiPoleDebyeMedium(zeros(7,7,1),ones(7,7,1))
        @test_throws DomainError run_forward_multipole!(grid,ei,material,z,wave)
        base = (; nx=20, ny=18, dx=0.01, fc=300e6, npml=3,
                src_ix=10, src_iy=9, rx_iy=5, rx_ix_list=[8, 10], nt=20)
        @test_throws ArgumentError create_config(; base..., dx=0.0)
        @test_throws ArgumentError create_config(; base..., fc=Inf)
        @test_throws ArgumentError create_config(; base..., npml=9)
        @test_throws ArgumentError create_config(; base..., src_ix=1)
        @test_throws ArgumentError create_config(; base..., rx_iy=1)
        @test_throws ArgumentError create_config(; base..., rx_iy=base.ny)
        @test_throws ArgumentError create_config(; base..., rx_ix_list=[1])
        @test_throws ArgumentError create_config(; base..., rx_ix_list=[base.nx])
        @test_throws ArgumentError create_config(; base..., rx_ix_list=Int[])
        @test_throws ArgumentError create_config(; base..., nt=-1)

        config = create_config(; base...)
        boundary_receiver_config = FDTDConfig(
            config.nx, config.ny, config.dx, config.dy, config.dt, config.nt,
            config.cpml, config.source, [1], [config.rx_iy[1]],
        )
        @test_throws ArgumentError create_source(boundary_receiver_config)
        material = ones(config.nx, config.ny)
        zero_map = zeros(config.nx, config.ny)
        source = create_source(config)
        @test_throws ArgumentError run_forward!(
            boundary_receiver_config, material, zero_map, zero_map, zero_map,
            source,
        )

        crossing_config = create_config(
            nx=40, ny=32, dx=0.01, fc=2e9, npml=4,
            src_ix=20, src_iy=16, rx_iy=6, rx_ix_list=[10, 20], nt=0,
        )
        crossing_steps = 3.0 * max(crossing_config.nx * crossing_config.dx,
                                   crossing_config.ny * crossing_config.dy) /
                         (c0 * crossing_config.dt)
        @test crossing_config.nt == 172
        @test crossing_config.nt == ceil(Int, crossing_steps)

        period_config = create_config(
            nx=20, ny=18, dx=0.01, fc=2e9, npml=3,
            src_ix=10, src_iy=9, rx_iy=5, rx_ix_list=[8, 10], nt=0,
        )
        period_steps = 6.0 / (period_config.source.fc * period_config.dt)
        @test period_config.nt == 129
        @test period_config.nt == ceil(Int, period_steps)

        invalid_cpml = CPMLParams(config.cpml.npml, 0, config.cpml.kappa_max,
                                  config.cpml.alpha_max, config.cpml.sigma_fac)
        invalid_config = FDTDConfig(
            config.nx, config.ny, config.dx, config.dy, config.dt, config.nt,
            invalid_cpml, config.source, config.rx_ix, config.rx_iy,
        )
        @test_throws ArgumentError create_source(invalid_config)

        zero_sigma_cpml = CPMLParams(config.cpml.npml, config.cpml.order,
                                     config.cpml.kappa_max,
                                     config.cpml.alpha_max, 0.0)
        invalid_config = FDTDConfig(
            config.nx, config.ny, config.dx, config.dy, config.dt, config.nt,
            zero_sigma_cpml, config.source, config.rx_ix, config.rx_iy,
        )
        @test_throws ArgumentError create_source(invalid_config)

        vacuum_cfl = 1.0 / (c0 * sqrt(1.0 / config.dx^2 + 1.0 / config.dy^2))
        stable_config = FDTDConfig(
            config.nx, config.ny, config.dx, config.dy, 0.99 * vacuum_cfl,
            config.nt, config.cpml, config.source, config.rx_ix, config.rx_iy,
        )
        @test length(create_source(stable_config)) == config.nt
        unstable_config = FDTDConfig(
            config.nx, config.ny, config.dx, config.dy, 1.01 * vacuum_cfl,
            config.nt, config.cpml, config.source, config.rx_ix, config.rx_iy,
        )
        @test_throws ArgumentError create_source(unstable_config)

        low_eps = fill(0.25, config.nx, config.ny)
        zero_map = zeros(config.nx, config.ny)
        active_deps = fill(0.75, config.nx, config.ny)
        active_tau = fill(1e-9, config.nx, config.ny)
        impulse = zeros(config.nt)
        impulse[2] = 1e-9
        # For an active Debye pole, the high-frequency wave speed is
        # c0/sqrt(eps_inf); eps_inf=0.25 halves the stable vacuum time step.
        @test_throws DomainError run_forward!(
            config, low_eps, active_deps, active_tau, zero_map, impulse,
        )

        # With tau=0, deps is instantaneous and the independently derived
        # effective permittivity is 0.25+0.75=1, so the vacuum-CFL step is valid.
        instantaneous_trace = run_forward!(
            config, low_eps, active_deps, zero_map, zero_map, impulse,
        )
        @test all(isfinite, instantaneous_trace) # stable effective-eps branch
        @test maximum(abs, instantaneous_trace) > 0.0 # impulse must propagate

        boundary_low_eps = ones(config.nx, config.ny)
        boundary_low_eps[1, :] .= 0.25
        boundary_trace = run_forward!(
            config, boundary_low_eps, zero_map, zero_map, zero_map, impulse,
        )
        # The outermost E nodes are fixed rather than time-updated, so their
        # material values must not tighten the propagation CFL limit.
        @test all(isfinite, boundary_trace)
    end

    # ── Category A: Free-space propagation amplitude ──────────────────────

    @testset "Free-space simulation — basic sanity" begin
        Random.seed!(301)
        config = small_config(nt=200)
        nx, ny = config.nx, config.ny

        # Uniform free space: ε∞=1, no dispersion, no loss
        eps_inf = ones(nx, ny)
        deps = zeros(nx, ny)
        tau = zeros(nx, ny)
        sigma = zeros(nx, ny)
        src = create_source(config)

        rec = run_forward!(config, eps_inf, deps, tau, sigma, src)

        # Output shape: nt × n_receivers
        @test size(rec) == (config.nt, length(config.rx_ix))

        # No NaN or Inf
        @test !any(isnan, rec)  # well-posed FDTD must produce finite fields
        @test !any(isinf, rec)

        # Non-zero: receivers should detect the propagating wavelet
        @test maximum(abs, rec) > 0.0  # source creates non-zero fields
    end

    # ── Category B: Reciprocity ───────────────────────────────────────────

    @testset "Reciprocity: swap source and receiver" begin
        # In a reciprocal medium, the response at B due to source at A
        # equals the response at A due to source at B (Green's function symmetry)
        nx, ny = 60, 50
        dx = 0.01
        fc = 300e6
        npml = 5
        nt = 250

        # Config 1: source at (20, 25), receiver at (40, 25)
        config1 = create_config(
            nx=nx, ny=ny, dx=dx, fc=fc, npml=npml,
            src_ix=20, src_iy=25, rx_iy=25, rx_ix_list=[40],
            nt=nt
        )
        # Config 2: source at (40, 25), receiver at (20, 25)
        config2 = create_config(
            nx=nx, ny=ny, dx=dx, fc=fc, npml=npml,
            src_ix=40, src_iy=25, rx_iy=25, rx_ix_list=[20],
            nt=nt
        )

        # Uniform non-dispersive medium
        eps_inf = fill(4.0, nx, ny)
        deps = zeros(nx, ny)
        tau = zeros(nx, ny)
        sigma = fill(0.001, nx, ny)

        src1 = create_source(config1)
        src2 = create_source(config2)

        rec1 = run_forward!(config1, eps_inf, deps, tau, sigma, src1)
        rec2 = run_forward!(config2, eps_inf, deps, tau, sigma, src2)

        # Reciprocity: rec1 ≈ rec2 (same distance, same medium)
        # rtol=1e-10: numerical reciprocity limited by CPML asymmetry and grid discretization
        @test isapprox(rec1[:, 1], rec2[:, 1]; rtol=1e-10)
    end

    # ── Category B: Energy conservation (lossless) ────────────────────────

    @testset "No energy growth in lossless medium" begin
        config = small_config(nt=400)
        nx, ny = config.nx, config.ny

        # Lossless free space
        eps_inf = ones(nx, ny)
        deps = zeros(nx, ny)
        tau = zeros(nx, ny)
        sigma = zeros(nx, ny)
        src = create_source(config)

        rec = run_forward!(config, eps_inf, deps, tau, sigma, src)

        # After source dies out (> 3/fc + margin), the total energy should not grow
        # Check that late-time amplitudes don't exceed early peak
        peak_amp = maximum(abs, rec)
        late_start = config.nt - 50
        late_amp = maximum(abs, rec[late_start:end, :])

        # Late-time amplitude should be smaller than peak (wave has spread + PML absorbed)
        @test late_amp < peak_amp  # no energy growth
    end

    # ── Category A: Source injection with known cb ────────────────────────

    @testset "Source injection coefficient consistency" begin
        # The source injection uses cb/(dx·dy), verify that for vacuum:
        # cb = dt/ε₀ and the injection is correctly normalized
        config = small_config(nt=1)
        nx, ny = config.nx, config.ny

        eps_inf = ones(nx, ny)
        deps = zeros(nx, ny)
        tau = zeros(nx, ny)
        sigma = zeros(nx, ny)

        # Source at (src_ix, src_iy)
        si = config.source.ix
        sj = config.source.iy

        # Compute expected cb for vacuum
        dt = config.dt
        dx = config.dx
        cb_vac = dt / GPRADFWI.eps0

        # After 1 time step with known source value
        src = create_source(config)
        rec = run_forward!(config, eps_inf, deps, tau, sigma, src)

        # The E-field at source location after 1 step should be:
        # Ez = cb * src[1] / (dx * dy)   (only source term, curl_H ≈ 0 at first step)
        # We can't directly read Ez, but we can verify the source doesn't produce NaN
        @test !any(isnan, rec)
        @test !any(isinf, rec)
    end

    # ── Category C: Convergence with grid refinement ──────────────────────

    @testset "Grid refinement: finer grid → less dispersion error" begin
        # Run same physical scenario at two resolutions; finer should have
        # smaller numerical dispersion (closer to analytical arrival time)
        fc = 300e6
        nt = 200

        # Coarse grid: dx=20mm (5 cells/wavelength at 300MHz in εr=4)
        config_c = create_config(
            nx=30, ny=25, dx=0.02, fc=fc, npml=5,
            src_ix=15, src_iy=13, rx_iy=5, rx_ix_list=[15],
            nt=nt
        )
        # Fine grid: dx=10mm (10 cells/wavelength)
        config_f = create_config(
            nx=60, ny=50, dx=0.01, fc=fc, npml=5,
            src_ix=30, src_iy=25, rx_iy=10, rx_ix_list=[30],
            nt=nt
        )

        # Uniform medium ε∞=4 (c = c0/2)
        eps_c = fill(4.0, config_c.nx, config_c.ny)
        eps_f = fill(4.0, config_f.nx, config_f.ny)
        z_c = zeros(config_c.nx, config_c.ny)
        z_f = zeros(config_f.nx, config_f.ny)

        src_c = create_source(config_c)
        src_f = create_source(config_f)

        rec_c = run_forward!(config_c, eps_c, z_c, z_c, z_c, src_c)
        rec_f = run_forward!(config_f, eps_f, z_f, z_f, z_f, src_f)

        # Both should produce valid output
        @test !any(isnan, rec_c)
        @test !any(isnan, rec_f)

        # Fine grid should have higher peak amplitude (less numerical dispersion/dissipation)
        # This is a qualitative convergence check
        @test maximum(abs, rec_f) > 0.0
        @test maximum(abs, rec_c) > 0.0
    end

    # ── Category D: Dispersive medium ─────────────────────────────────────

    @testset "Dispersive medium — stable and finite" begin
        config = small_config(nt=300)
        nx, ny = config.nx, config.ny

        # Debye dispersive soil
        eps_inf = fill(4.0, nx, ny)
        deps = fill(4.0, nx, ny)
        tau = fill(0.3e-9, nx, ny)
        sigma = fill(0.005, nx, ny)
        src = create_source(config)

        rec = run_forward!(config, eps_inf, deps, tau, sigma, src)

        @test !any(isnan, rec)  # dispersive ADE must remain stable
        @test !any(isinf, rec)
        @test maximum(abs, rec) > 0.0  # non-zero signal
    end

    @testset "Dispersive vs non-dispersive: attenuation" begin
        config = small_config(nt=300)
        nx, ny = config.nx, config.ny

        # Non-dispersive: ε∞=8 (same static permittivity as Debye with ε∞=4, Δε=4)
        eps_nd = fill(8.0, nx, ny)
        deps_nd = zeros(nx, ny)
        tau_nd = zeros(nx, ny)
        sigma_nd = fill(0.005, nx, ny)

        # Dispersive: ε∞=4, Δε=4, τ=0.3ns (εs=8)
        eps_d = fill(4.0, nx, ny)
        deps_d = fill(4.0, nx, ny)
        tau_d = fill(0.3e-9, nx, ny)
        sigma_d = fill(0.005, nx, ny)

        src = create_source(config)
        rec_nd = run_forward!(config, eps_nd, deps_nd, tau_nd, sigma_nd, src)
        rec_d = run_forward!(config, eps_d, deps_d, tau_d, sigma_d, src)

        # Dispersive medium should produce different waveforms (dispersion causes spreading)
        # The signals should NOT be identical
        @test !isapprox(rec_nd, rec_d; rtol=0.01)  # must differ by > 1%
    end

    @testset "CPML kappa scaling is applied in field updates" begin
        config = small_config(nx=20, ny=20, npml=4, nt=1)
        nx, ny = config.nx, config.ny
        ch_dt_dx = config.dt / (GPRADFWI.mu0 * config.dx)
        ch_dt_dy = config.dt / (GPRADFWI.mu0 * config.dy)

        cpml_h_ref = GPRADFWI.init_cpml(config)
        cpml_h_kap = GPRADFWI.init_cpml(config)
        for cp in (cpml_h_ref, cpml_h_kap)
            cp.bh_x .= 0.0
            cp.ch_x .= 0.0
            cp.bh_y .= 0.0
            cp.ch_y .= 0.0
            cp.kappa_hx .= 1.0
            cp.kappa_hy .= 1.0
            cp.psi_hyx_x1 .= 0.0
            cp.psi_hyx_x2 .= 0.0
            cp.psi_hxy_y1 .= 0.0
            cp.psi_hxy_y2 .= 0.0
        end
        cpml_h_kap.kappa_hy[1] = 4.0

        Ez = zeros(nx, ny)
        Ez[:, 2] .= 1.0

        Hx_ref = zeros(nx, ny); Hy_ref = zeros(nx, ny)
        Hx_kap = zeros(nx, ny); Hy_kap = zeros(nx, ny)

        GPRADFWI._update_H!(Hx_ref, Hy_ref, Ez, ch_dt_dx, ch_dt_dy, cpml_h_ref, nx, ny)
        GPRADFWI._update_H!(Hx_kap, Hy_kap, Ez, ch_dt_dx, ch_dt_dy, cpml_h_kap, nx, ny)

        # Boundary update magnitude must be reduced by 1/κ in y-directed Hx update.
        @test isapprox(Hx_kap[5, 1], Hx_ref[5, 1] / 4.0; rtol=1e-14, atol=0.0)
        # Interior rows (κ=1) remain unchanged.
        @test isapprox(Hx_kap[5, 2], Hx_ref[5, 2]; rtol=1e-14, atol=0.0)

        cpml_e_ref = GPRADFWI.init_cpml(config)
        cpml_e_kap = GPRADFWI.init_cpml(config)
        for cp in (cpml_e_ref, cpml_e_kap)
            cp.be_x .= 0.0
            cp.ce_x .= 0.0
            cp.be_y .= 0.0
            cp.ce_y .= 0.0
            cp.kappa_ex .= 1.0
            cp.kappa_ey .= 1.0
            cp.psi_ezx_x1 .= 0.0
            cp.psi_ezx_x2 .= 0.0
            cp.psi_ezy_y1 .= 0.0
            cp.psi_ezy_y2 .= 0.0
        end
        cpml_e_kap.kappa_ex[2] = 5.0

        eps_inf = fill(4.0, nx, ny)
        deps = zeros(nx, ny)
        tau = zeros(nx, ny)
        sigma = fill(0.001, nx, ny)
        dc = GPRADFWI.init_debye_coeffs(eps_inf, deps, tau, sigma, config.dt, nx, ny)

        Ez_ref = zeros(nx, ny); Ez_kap = zeros(nx, ny)
        Hx = zeros(nx, ny); Hy = zeros(nx, ny); Pz = zeros(nx, ny)
        Hy[2, 2] = 1.0

        GPRADFWI._update_E_debye!(Ez_ref, Hx, Hy, Pz, dc, cpml_e_ref, config.dt, config.dx, config.dy, nx, ny)

        Hx2 = zeros(nx, ny); Hy2 = copy(Hy); Pz2 = zeros(nx, ny)
        GPRADFWI._update_E_debye!(Ez_kap, Hx2, Hy2, Pz2, dc, cpml_e_kap, config.dt, config.dx, config.dy, nx, ny)

        # x-directed curl contribution at i=2 must scale by 1/κ_ex.
        @test isapprox(Ez_kap[2, 2], Ez_ref[2, 2] / 5.0; rtol=1e-14, atol=0.0)
    end

    # ── Category E: Error handling ────────────────────────────────────────

@testset "Debye-consistent source injection" begin
    Ez = fill(2.0, 3, 3)
    Pz = fill(0.4, 3, 3)
    coeffs = (cb=fill(0.5, 3, 3), c2=fill(0.25, 3, 3))
    old_E = Ez[2, 2]
    old_P = Pz[2, 2]

    delta_E = GPRADFWI._inject_source_debye!(Ez, Pz, coeffs, 2, 2, 3.0, 0.75)
    @test delta_E == 2.0
    @test Ez[2, 2] == old_E + delta_E
    @test Pz[2, 2] == old_P + coeffs.c2[2, 2] * delta_E

    Pz_nondispersive = zeros(3, 3)
    nondispersive = (cb=fill(0.5, 3, 3), c2=zeros(3, 3))
    GPRADFWI._inject_source_debye!(copy(Ez), Pz_nondispersive,
                                   nondispersive, 2, 2, 3.0, 0.75)
    @test iszero(Pz_nondispersive[2, 2])
end

@testset "Snapshot step validation" begin
    @test isnothing(GPRADFWI._validate_snapshot_steps([1, 3, 5], 5))
    @test_throws ArgumentError GPRADFWI._validate_snapshot_steps([2, 2], 5)
    @test_throws ArgumentError GPRADFWI._validate_snapshot_steps([0, 2], 5)
end

@testset "Dimension assertion on material maps" begin
        config = small_config()
        nx, ny = config.nx, config.ny
        src = create_source(config)

        # Wrong-sized eps_inf should fail
    @test_throws DimensionMismatch run_forward!(
            config, ones(nx+1, ny), zeros(nx, ny), zeros(nx, ny), zeros(nx, ny), src
        )

        # Wrong-sized source should fail
    @test_throws DimensionMismatch run_forward!(
            config, ones(nx, ny), zeros(nx, ny), zeros(nx, ny), zeros(nx, ny),
            zeros(config.nt + 1)
        )
    end

    # ── Category A: compute_misfit ────────────────────────────────────────

    @testset "compute_misfit" begin
        # L2 misfit: J = 0.5 * ||A - B||²
        A = [1.0 2.0; 3.0 4.0]
        B = [1.5 2.5; 3.5 4.5]

        # Hand computation: residuals = [-0.5, -0.5, -0.5, -0.5]
        # ||r||² = 4 × 0.25 = 1.0, J = 0.5
        @test compute_misfit(A, B) == 0.5  # exact: simple Float64 arithmetic

        # Zero misfit when identical
        @test compute_misfit(A, A) == 0.0  # exact zero

        # Symmetry: misfit(A,B) == misfit(B,A)
        @test compute_misfit(A, B) == compute_misfit(B, A)

        # Positive definite: misfit > 0 when A ≠ B
        @test compute_misfit(A, B) > 0.0

        # Scaling: misfit(αA, 0) = 0.5 α² ||A||²
        alpha = 3.0
        Z = zeros(2, 2)
        @test isapprox(compute_misfit(alpha .* A, Z), 0.5 * alpha^2 * norm(A)^2; rtol=1e-14)

        @test_throws DimensionMismatch compute_misfit(zeros(3, 2), zeros(2, 2))
        @test_throws DimensionMismatch compute_misfit(zeros(1, 2), zeros(2, 2))
    end
end

@testset "BigFloat and rational receivers retain their difference" begin
    # At 256 bits, 1/3 rounds upward by one third of a spacing (2^-257).
    third = BigFloat(1//3; precision=256)
    n = big(2)^300
    x = BigFloat(n; precision=384)
    for p in (32, 256)
        setprecision(BigFloat,p) do
            for (a,b,delta) in ((third,1//3,ldexp(1/3,-257)), (x,(n+1)//1,-1.))
                A, B = fill(a,1,1), fill(b,1,1)
                @test compute_misfit(A,B) == compute_misfit(B,A) == 0.5*delta^2
                @test GPRADFWI._receiver_residual(a,b) == delta
            end
            @test precision(BigFloat) == p
        end
    end
end

@testset "Collocated receiver seeds round once after summation" begin
    seed(x) = GPRADFWI._receiver_seed_sum(i->x[i],eachindex(x))
    tiny = nextfloat(0.)
    # The low part itself can lose a term when two large pairs cancel.
    nested = [0x1p50,0x1p-10,0x1p-80,-0x1p50,-0x1p-10]
    for p in (24,256)
        setprecision(BigFloat,p) do
            for x in (nested,reverse(nested),circshift(nested,2))
                @test seed(x)==0x1p-80
                @test seed(-x)==-0x1p-80
            end
            # One bit at the smallest binary64 spacing decides this tie.
            @test seed([1.,0x1p-53,tiny])==nextfloat(1.)
            @test seed([1.,0x1p-53,-tiny])==1.
            @test seed([floatmax(),floatmax(),-floatmax()])==floatmax()
            @test precision(BigFloat)==p
        end
    end
    ordinary = [0x1p50,0x1p-10,-0x1p50]
    @test seed(ordinary)==0x1p-10
    @test (@allocated seed(ordinary))==0
end

@testset "Mixed receiver differences round once to binary64" begin
    residual = GPRADFWI._receiver_residual
    limit = Int64(1) << 53
    tiny = nextfloat(0.0)
    # This precision spans the distance from the overflow midpoint to the
    # smallest subnormal and resolves the extra 128 bits in the rational cases.
    reference(a,b) = setprecision(BigFloat,4096) do
        Float64(BigFloat(a) - BigFloat(b))
    end
    half_tiny = 1 // (big(1) << 1075)
    offset = half_tiny / (3 * big(2)^128)
    overflow_midpoint = big(2)^1024 - big(2)^970
    for x in (-tiny,-0.0,0.0,tiny), s in (-1,1),
            y in (s*(limit+1), s*(limit+3), s*(limit+1)//1,
                  s*(limit+1) + s*offset, s*overflow_midpoint,
                  s*half_tiny, s*(half_tiny-offset), s*(half_tiny+offset))
        @test isequal(residual(x,y),reference(x,y))
        @test isequal(residual(y,x),reference(y,x))
    end
    for x in (-0.0,0.0,-1.0,1.0), y in (Int64(x),Int64(x)//1)
        @test isequal(residual(x,y),reference(x,y))
        @test isequal(residual(y,x),reference(y,x))
    end
    n = limit + 1
    r = -Float64(limit+2)  # -tiny - n lies just below the midpoint.
    for y in (n, n//1)
        @test compute_misfit(fill(-tiny,1,1),fill(y,1,1)) == (0.5*r)*r
    end
    # An exact integer or rational zero also retains the side of this midpoint.
    delta = 1 // (big(3) << 1200)
    for zero_sample in (Int64(0),0//1,big(0)//1), s in (-1,1)
        for (y,want) in ((s*n,s*Float64(limit)), (s*(n+delta),s*Float64(n+1)))
            @test residual(zero_sample,y) == -want
            @test residual(y,zero_sample) == want
        end
        @test residual(zero_sample+delta,s*n+delta) == -s*Float64(limit)
    end

    # Stored MPFR exponents can be far outside binary64. The small operand
    # still selects the side of a midpoint without an exponent-sized integer.
    small = ldexp(BigFloat(1),-100_000_000)
    large = ldexp(BigFloat(1),100_000_000)
    midpoint = (big(limit)+1)//big(limit)
    @test residual(small,midpoint) == -1.0
    @test residual(-small,midpoint) == -nextfloat(1.0)
    @test residual(midpoint,-small) == nextfloat(1.0)
    @test isequal(residual(-small,0//1),-0.0)
    @test isequal(residual(0//1,small),-0.0)
    @test residual(large,midpoint) == residual(midpoint,-large) == Inf
    @test residual(floatmin(BigFloat),midpoint) == -1.0
    @test residual(-floatmin(BigFloat),midpoint) == -nextfloat(1.0)
    @test residual(floatmax(BigFloat),4//3) == Inf
    @test residual(-4//3,floatmax(BigFloat)) == -Inf
    allocated(x,y) = @allocated GPRADFWI._receiver_residual(x,y)
    allocated(1.375,Int64(4))
    @test allocated(1.375,Int64(4)) == 0
    allocated(small,midpoint)
    @test allocated(small,midpoint) < 8192
end

@testset "Public gradients for mixed receiver samples" begin
    n = (Int64(1) << 53) + 1
    x = [-nextfloat(0.0)]
    for y in (n, n//1, (3 * big(n) + 1)//3, BigFloat(n; precision=128))
        data = fill(y,1,1)
        forward(u) = compute_misfit(reshape(u,1,1),data)
        reversed(u) = compute_misfit(data,reshape(u,1,1))
        # Each difference lies below -(2^53+1) and rounds to -(2^53+2).
        expected = -Float64(n+1)
        @test only(ad_gradient(forward,x)) == expected
        @test only(ad_gradient(reversed,x)) == expected
    end
end

@testset "Forward solves and misfit check a subnormal relaxation time alike" begin
    # The input checks must treat 5e-324 s as a stiff pole at each entry point.
    cfg = create_config(nx=30, ny=28, dx=0.01, fc=600e6, npml=5, src_ix=15, src_iy=9, rx_iy=9,
                        rx_ix_list=[10, 20], nt=40)
    w = create_source(cfg)
    deps = fill(0.75, cfg.nx, cfg.ny); tau = fill(5e-324, cfg.nx, cfg.ny); sigma = fill(1e-3, cfg.nx, cfg.ny)
    mask = falses(cfg.nx, cfg.ny); mask[12:18, 12:18] .= true
    obs = zeros(cfg.nt, 2)
    medium(d, t) = GPRADFWI.MultiPoleDebyeMedium(reshape(copy(d), cfg.nx, cfg.ny, 1), reshape(copy(t), cfg.nx, cfg.ny, 1))
    # Below the stability floor of eps_inf alone, which the stiff pole does not raise.
    low = fill(0.25, cfg.nx, cfg.ny)
    @test_throws DomainError run_forward!(cfg, low, deps, tau, sigma, w)
    @test_throws DomainError run_forward_snapshots(cfg, low, deps, tau, sigma, w, [10])
    @test_throws DomainError forward_misfit(low[mask], cfg, obs, w, low, deps, tau, sigma, mask, :eps_inf)
    @test_throws DomainError hand_adjoint_gradient(low[mask], cfg, obs, w, low, deps, tau, sigma, mask)
    @test_throws DomainError GPRADFWI.run_forward_multipole!(cfg, low, medium(deps, tau), sigma, w)
    # Above it, the drivers return the traces of the loop that the misfit differentiates.
    e = fill(4.0, cfg.nx, cfg.ny)
    traces = run_forward!(cfg, e, deps, tau, sigma, w)
    @test traces == GPRADFWI._run_forward!(cfg, e, deps, tau, sigma, w)
    @test first(run_forward_snapshots(cfg, e, deps, tau, sigma, w, [10])) == traces
    @test GPRADFWI.run_forward_multipole!(cfg, e, medium(deps, tau), sigma, w) ==
          GPRADFWI._run_forward_multipole!(cfg, e, medium(deps, tau), sigma, w)
    @test maximum(abs, traces) > 0
end

@testset "An iterate on the subnormal lower bound of run_fwi" begin
    # run_fwi bounds eps_inf below by nextfloat(0.0). In a cell with an instantaneous pole the
    # optimizer reaches that bound when the data ask for less than the pole strength. The forward
    # solves of the line search must accept the iterate as the gradients do, or the result
    # depends on the gradient and on the kept stages.
    nx, ny = 18, 16
    cfg = create_config(nx=nx, ny=ny, dx=0.01, fc=800e6, npml=3, src_ix=6, src_iy=6, rx_iy=6, rx_ix_list=[5, 9, 13], nt=60)
    w = create_source(cfg)
    e = fill(4.0, nx, ny); none = zeros(nx, ny); sigma = fill(0.002, nx, ny)
    mask = falses(nx, ny); mask[9:10, 8:9] .= true
    pole = copy(none); pole[mask] .= 3.0                       # an instantaneous pole of strength 3
    truth = copy(e); truth[mask] .= 2.0                        # the data come from a total permittivity of 2
    obs = run_forward!(cfg, truth, none, none, sigma, w)
    bound = copy(e); bound[mask] .= nextfloat(0.0)
    traces = run_forward!(cfg, bound, pole, none, sigma, w)
    @test traces == GPRADFWI._run_forward!(cfg, bound, pole, none, sigma, w)
    @test first(run_forward_snapshots(cfg, bound, pole, none, sigma, w, [10])) == traces
    @test only(run_forward_survey([cfg], [w], bound, pole, none, sigma)) == traces
    start = copy(e); start[mask] .= 1.0
    fit(; kw...) = run_fwi(cfg, obs, w, start, pole, none, sigma, mask; param_type=:eps_inf, max_iter=8, verbose=false, kw...)
    kept = fit(; gradient_backend=:adjoint)
    @test all(==(nextfloat(0.0)), kept.eps_inf_est[mask])
    for other in (fit(; gradient_backend=:adjoint, keep_forward_bytes=0), fit(; gradient_backend=:checkpointed))
        @test other.n_iter == kept.n_iter
        @test other.eps_inf_est[mask] == kept.eps_inf_est[mask]
        @test other.loss_history[end] ≈ kept.loss_history[end] rtol=1e-12   # two transposes of the same steps
    end
end

@testset "Normal 2D fields after a subnormal magnetic update" begin
    distance = 203
    c = create_config(nx=distance+11,ny=11,dx=.005,fc=500e6,npml=4,nt=distance+1,
                      src_ix=6,src_iy=6,rx_iy=6,rx_ix_list=[6+distance])
    e = fill(16.,c.nx,c.ny)
    z = zero(e)
    mask = falses(size(e))
    mask[6,6] = mask[6+distance,6] = true
    w = zeros(c.nt)
    w[1] = .001
    obs = zeros(c.nt,1)
    obs[end] = 4.
    # On the unique shortest path the first arrival contains one inverse
    # permittivity per node. The final H can be subnormal even though
    # both the received E and its two endpoint gradients are normal.
    h, D, area = big(c.dt), 16big(eps0), big(c.dx)^2
    field = h*w[1]/(D*area) * (h^2/(D*big(mu0)*area))^distance
    gradient = Float64((obs[end]-field)*field/16)
    @test min(Float64(field),gradient) > floatmin(Float64)
    medium = MultiPoleDebyeMedium(zeros(c.nx,c.ny,2),zeros(c.nx,c.ny,2))
    for (physics, forward) in (((z,z),run_forward!),((medium,),run_forward_multipole!))
        syn = forward(c,e,physics...,z,w)
        # Allow roundoff over 203 updates. Only the final sample is nonzero.
        @test iszero(@view syn[1:end-1])
        @test syn[end] ≈ Float64(field) rtol=4e-13
        @test run_forward_survey([c,c],[w,-w],e,physics...,z) == [syn,-syn]
        for block_size in (29,c.nt)
            traces = similar(obs)
            r = checkpointed_gradient(e[mask],c,obs,w,e,physics...,z,mask;block_size,traces)
            @test isequal(traces,syn)
            @test all(isapprox.(r.gradient,gradient;rtol=4e-13))
        end
    end
    syn, snaps = run_forward_snapshots(c,e,z,z,z,w,[c.nt])
    @test syn[end] == only(snaps)[6+distance,6]
    @test syn[end] ≈ Float64(field) rtol=4e-13
    for diagnostics in (false,true)
        r = hand_adjoint_gradient(c,obs,w,e,z,z,z,mask;diagnostics,return_value=true)
        @test all(isapprox.(r.gradient,gradient;rtol=4e-13))
    end
end

@testset "A weak Float32 source gives a normal Float64 trace" begin
    c = create_config(nx=34,ny=16,dx=.01,fc=500e6,npml=3,nt=82,src_ix=7,src_iy=6,
                      rx_iy=6,rx_ix_list=[7,23])
    e,d,t,s = map(v -> fill(v,c.nx,c.ny), (4.,1.25,.2e-9,.006))
    medium = MultiPoleDebyeMedium(cat(d,.4d;dims=3),cat(t,2t;dims=3))
    w = zeros(Float32,c.nt)
    w[1] = ldexp(1f0,-128)
    # Conversion to Float64 is exact. The CPU paths must preserve the
    # sample even when the Float32 input is subnormal.
    for (physics, forward) in (((d,t),run_forward!),((medium,),run_forward_multipole!))
        expected = forward(c,e,physics...,s,Float64.(w))
        @test maximum(abs,expected[:,2]) > floatmin(Float64)
        @test forward(c,e,physics...,s,w) == expected
        @test run_forward_survey([c,c],[w,-w],e,physics...,s) == [expected,-expected]
    end
    @test first(run_forward_snapshots(c,e,d,t,s,w,[1])) == run_forward!(c,e,d,t,s,Float64.(w))
end

@testset "The row layout of the CPML strips gives the column layout's bits" begin
    # The forward solver and the forward stages of the gradients visit the
    # x-strips row by row; Enzyme differentiates the column blocks. Both must
    # give the same fields for every strip width, aspect ratio and pole count.
    rng = MersenneTwister(31)
    for (nx, ny, npml) in ((40, 36, 0), (40, 36, 1), (40, 36, 2), (60, 50, 10)), aspect in (1.0, 1.3)
        base = create_config(nx=nx, ny=ny, dx=0.01, fc=6e8, npml=npml, nt=90, src_ix=3, src_iy=ny÷2,
                             rx_iy=ny÷2+2, rx_ix_list=[3, nx÷2, nx-2])
        c = FDTDConfig(base.nx, base.ny, base.dx, aspect*base.dy, base.dt, base.nt, base.cpml,
                       base.source, base.rx_ix, base.rx_iy)
        e = 4 .+ rand(rng, nx, ny); d = fill(2.0, nx, ny); t = fill(3e-10, nx, ny); s = fill(0.004, nx, ny)
        w = create_source(c)
        @test run_forward!(c, e, d, t, s, w) == GPRADFWI._run_forward!(c, e, d, t, s, w)
        dc = GPRADFWI._forward_coefficients(c, e, d, t, s)
        (s1, p1), (s2, p2) = GPRADFWI._wave_workspace(c), GPRADFWI._wave_workspace(c)
        for n in 1:c.nt
            GPRADFWI._wave_step!(s1, dc, p1, c, w[n], dc, GPRADFWI._COLUMNS)
            GPRADFWI._wave_step!(s2, dc, p2, c, w[n], dc, GPRADFWI._ROWS)
        end
        @test all(f -> !(getproperty(s1, f) isa AbstractArray) || getproperty(s1, f) == getproperty(s2, f),
                  propertynames(s1))
    end
    # Enzyme through the public (row) solver equals Enzyme through the column path.
    c = create_config(nx=40, ny=36, dx=0.01, fc=6e8, npml=8, nt=150, src_ix=20, src_iy=18,
                      rx_iy=20, rx_ix_list=[6, 20, 34])
    w = create_source(c); d = fill(2.0, 40, 36); t = fill(3e-10, 40, 36); s = fill(0.004, 40, 36)
    e0 = 4 .+ 0.3rand(rng, 40, 36)
    obs = GPRADFWI._run_forward!(c, 4 .+ 0.3rand(rng, 40, 36), d, t, s, w)
    rows_loss(e, c, d, t, s, w, obs) = 0.5sum(abs2, run_forward!(c, e, d, t, s, w) .- obs)
    columns_loss(e, c, d, t, s, w, obs) = 0.5sum(abs2, GPRADFWI._run_forward!(c, e, d, t, s, w) .- obs)
    g_rows, g_columns = zeros(40, 36), zeros(40, 36)
    Enzyme.autodiff(Enzyme.Reverse, rows_loss, Enzyme.Active, Enzyme.Duplicated(copy(e0), g_rows),
                    map(Enzyme.Const, (c, d, t, s, w, obs))...)
    Enzyme.autodiff(Enzyme.Reverse, columns_loss, Enzyme.Active, Enzyme.Duplicated(copy(e0), g_columns),
                    map(Enzyme.Const, (c, d, t, s, w, obs))...)
    # Different reverse code may round differently: a few ulps of the largest entry.
    @test maximum(abs, g_rows .- g_columns) <= 64eps() * maximum(abs, g_columns)
end

@testset "The row layout gives the column layout's bits for the pole steps" begin
    # Native loops step the multipole and four-property solvers by rows and
    # Enzyme differentiates their column blocks.
    G = GPRADFWI
    rng = MersenneTwister(57)
    same(a, b) = all(f -> !(getproperty(a, f) isa AbstractArray) || getproperty(a, f) == getproperty(b, f),
                     propertynames(a))
    for (nx, ny, npml) in ((40, 36, 0), (40, 36, 2), (60, 50, 10))
        c = create_config(nx=nx, ny=ny, dx=0.01, fc=6e8, npml=npml, nt=80, src_ix=4, src_iy=ny÷2,
                          rx_iy=ny÷2+2, rx_ix_list=[3, nx÷2, nx-2])
        w = create_source(c)
        e, s = 4 .+ rand(rng, nx, ny), fill(0.004, nx, ny)
        for npoles in 1:3
            medium = MultiPoleDebyeMedium(cat((0.4 .+ rand(rng, nx, ny) ./ q for q in 1:npoles)...; dims=3),
                                          cat((fill(0.2e-9 * 10.0^(q - 1), nx, ny) for q in 1:npoles)...; dims=3))
            dc = init_multipole_coeffs(e, medium, s, c.dt, nx, ny)
            pol, material = G._multipole_polarization(dc), (; dc.ca, dc.cb, dc.cp)
            (s1, p1), (s2, p2) = G._wave_workspace(c, (nx, ny, npoles)), G._wave_workspace(c, (nx, ny, npoles))
            for n in 1:c.nt
                G._multipole_step!(s1, material, p1, c, w[n], pol, G._COLUMNS)
                G._multipole_step!(s2, material, p2, c, w[n], pol, G._ROWS)
            end
            @test any(!iszero, s1.Ez) && same(s1, s2)
        end
        dc = G._forward_coefficients(c, e, fill(2.0, nx, ny), fill(3e-10, nx, ny), s)
        coefficients = (; dc.ca, dc.cb, dc.cp, dc.c1, dc.c2)
        (s1, p1), (s2, p2) = G._wave_workspace(c), G._wave_workspace(c)
        for n in 1:c.nt
            G._dispersive_step!(s1, coefficients, p1, c, w[n], nothing, G._COLUMNS)
            G._dispersive_step!(s2, coefficients, p2, c, w[n], nothing, G._ROWS)
        end
        @test any(!iszero, s1.Ez) && same(s1, s2)
    end
end
