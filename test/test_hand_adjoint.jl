using Test
using Random
using LinearAlgebra
using Enzyme
using GPRADFWI

function _matched_hand_problem()
    nx, ny, p, nt = 18, 16, 3, 38
    config = create_config(
        nx=nx, ny=ny, dx=0.01, fc=600e6, npml=p,
        src_ix=9, src_iy=7, rx_iy=5, rx_ix_list=[4, 9, 14], nt=nt,
    )
    src = zeros(nt)
    src[2] = 1.0e-3
    src[3] = -6.0e-4
    src[4] = 2.0e-4

    eps_bg = fill(3.2, nx, ny)
    deps = fill(1.4, nx, ny)
    tau = fill(0.35e-9, nx, ny)
    sigma = fill(0.002, nx, ny)

    mask = falses(nx, ny)
    mask[9, 8] = true
    mask[10, 8] = true
    mask[nx - p, 8] = true
    mask[nx - p + 1, 8] = true
    mask[9, ny - p] = true
    mask[9, ny - p + 1] = true

    eps_true = copy(eps_bg)
    increments = (0.7, 0.4, 0.3, 0.5, 0.25, 0.45)
    k = 0
    for j in 1:ny, i in 1:nx
        if mask[i, j]
            k += 1
            eps_true[i, j] += increments[k]
        end
    end
    obs = run_forward!(config, eps_true, deps, tau, sigma, src)
    x0 = [eps_bg[i, j] for j in 1:ny for i in 1:nx if mask[i, j]]
    return (; config, src, eps_bg, deps, tau, sigma, mask, obs, x0)
end

@testset "Full Debye+CPML hand adjoint" begin
    @testset "source updates polarization consistently" begin
        config = create_config(
            nx=10, ny=9, dx=0.01, fc=600e6, npml=2,
            src_ix=5, src_iy=5, rx_iy=5, rx_ix_list=[5], nt=1,
        )
        eps_inf = fill(3.0, 10, 9)
        deps = fill(1.2, 10, 9)
        tau = fill(0.4e-9, 10, 9)
        sigma = fill(0.001, 10, 9)
        src = [2.0e-4]
        rec, tape = GPRADFWI.run_forward_hand_tape(
            config, eps_inf, deps, tau, sigma, src,
        )
        dc = GPRADFWI.init_debye_coeffs(
            eps_inf, deps, tau, sigma, config.dt, config.nx, config.ny,
        )
        delta_e = dc.cb[5, 5] * src[1] / (config.dx * config.dy)
        @test tape.Ez[5, 5, 2] == delta_e
        @test isapprox(tape.Pz[5, 5, 2], dc.c2[5, 5] * delta_e; rtol=1e-14, atol=0.0)
        @test rec[1, 1] == tape.Ez[5, 5, 2]
    end

    @testset "multistep H identity adjoint" begin
        config = create_config(
            nx=10, ny=9, dx=0.01, fc=600e6, npml=2,
            src_ix=5, src_iy=5, rx_iy=5, rx_ix_list=[5, 6], nt=3,
        )
        src = [1.0e-3, 0.0, 0.0]
        eps_inf = fill(3.0, 10, 9)
        deps = fill(1.2, 10, 9)
        tau = fill(0.4e-9, 10, 9)
        sigma = fill(0.001, 10, 9)
        mask = falses(10, 9)
        mask[5, 5] = true
        mask[6, 5] = true
        eps_true = copy(eps_inf)
        eps_true[5, 5] = 3.5
        eps_true[6, 5] = 3.4
        obs = run_forward!(config, eps_true, deps, tau, sigma, src)
        x0 = [3.0, 3.0]
        g_hand = GPRADFWI.hand_adjoint_gradient(
            x0, config, obs, src, eps_inf, deps, tau, sigma, mask,
        )
        objective(x) = forward_misfit(
            x, config, obs, src, eps_inf, deps, tau, sigma, mask, :eps_inf,
        )
        h = 1e-5
        g_fd = [
            (objective(x0 .+ h .* [1.0, 0.0]) - objective(x0 .- h .* [1.0, 0.0])) / (2h),
            (objective(x0 .+ h .* [0.0, 1.0]) - objective(x0 .- h .* [0.0, 1.0])) / (2h),
        ]
        @test norm(g_hand - g_fd) / norm(g_fd) < 2e-9
    end

    problem = _matched_hand_problem()

    @testset "input validation matches production solver" begin
        @test_throws DimensionMismatch GPRADFWI.hand_adjoint_gradient(
            problem.x0, problem.config, problem.obs[1:end-1, :], problem.src,
            problem.eps_bg, problem.deps, problem.tau, problem.sigma, problem.mask,
        )
        @test_throws DimensionMismatch GPRADFWI.hand_adjoint_gradient(
            problem.x0[1:end-1], problem.config, problem.obs, problem.src,
            problem.eps_bg, problem.deps, problem.tau, problem.sigma, problem.mask,
        )

        oversized_mask = falses(problem.config.nx + 1, problem.config.ny)
        oversized_mask[problem.config.nx + 1, problem.config.ny ÷ 2] = true
        # Shape validation must precede the flat overload's @inbounds unpacking.
        @test_throws DimensionMismatch GPRADFWI.hand_adjoint_gradient(
            [4.0], problem.config, problem.obs, problem.src, problem.eps_bg,
            problem.deps, problem.tau, problem.sigma, oversized_mask,
        )

        boundary_mask = falses(problem.config.nx, problem.config.ny)
        boundary_mask[1, problem.config.ny ÷ 2] = true
        @test_throws ArgumentError GPRADFWI.hand_adjoint_gradient(
            [4.0], problem.config, problem.obs, problem.src, problem.eps_bg,
            problem.deps, problem.tau, problem.sigma, boundary_mask,
        )

        interior_cpml_mask = falses(problem.config.nx, problem.config.ny)
        interior_cpml_mask[2, 2] = true
        interior_gradient = GPRADFWI.hand_adjoint_gradient(
            [problem.eps_bg[2, 2]], problem.config, problem.obs, problem.src,
            problem.eps_bg, problem.deps, problem.tau, problem.sigma,
            interior_cpml_mask,
        )
        @test length(interior_gradient) == 1 # exactly one selected CPML cell
        @test isfinite(only(interior_gradient)) # reverse remains numerically valid
    end

    @testset "matched corrected production forward" begin
        rec_prod = run_forward!(
            problem.config, problem.eps_bg, problem.deps, problem.tau,
            problem.sigma, problem.src,
        )
        rec_hand, tape = GPRADFWI.run_forward_hand_tape(
            problem.config, problem.eps_bg, problem.deps, problem.tau,
            problem.sigma, problem.src,
        )
        @test isapprox(rec_hand, rec_prod; rtol=2e-13, atol=1e-13)
        @test any(!iszero, tape.psi_hyx_x2)
        @test any(!iszero, tape.psi_hxy_y2)
        @test any(!iszero, tape.psi_ezx_x2)
        @test any(!iszero, tape.psi_ezy_y2)
        @test iszero(@view tape.Ez[[1,end],:,:])
        @test iszero(@view tape.Pz[:,[1,end],:])
        @test iszero(@view tape.Hx[:,end,:])
        @test iszero(@view tape.Hy[end,:,:])
        @test iszero(@view tape.psi_ezx_x1[1,:,:])
        @test iszero(@view tape.psi_ezy_y2[:,end,:])

        expected = sizeof(Float64) * (problem.config.nt + 1) *
                   (4 * problem.config.nx * problem.config.ny +
                    4 * problem.config.cpml.npml * problem.config.ny +
                    4 * problem.config.nx * problem.config.cpml.npml)
        @test GPRADFWI.hand_adjoint_store_all_bytes(problem.config) == expected
    end

    @testset "Enzyme and hand gradients agree" begin
        g_hand = GPRADFWI.hand_adjoint_gradient(
            problem.x0, problem.config, problem.obs, problem.src,
            problem.eps_bg, problem.deps, problem.tau, problem.sigma,
            problem.mask,
        )
        g_ad = zeros(length(problem.x0))
        Enzyme.autodiff(
            Enzyme.Reverse, GPRADFWI.forward_misfit, Enzyme.Active,
            Enzyme.Duplicated(problem.x0, g_ad),
            Enzyme.Const(problem.config), Enzyme.Const(problem.obs),
            Enzyme.Const(problem.src), Enzyme.Const(problem.eps_bg),
            Enzyme.Const(problem.deps), Enzyme.Const(problem.tau),
            Enzyme.Const(problem.sigma), Enzyme.Const(problem.mask),
            Enzyme.Const(:eps_inf),
        )
        rel_l2 = norm(g_hand - g_ad) / max(norm(g_ad), 1e-30)
        cosine = dot(g_hand, g_ad) / max(norm(g_hand) * norm(g_ad), 1e-30)
        @test rel_l2 < 1e-9
        @test cosine > 1.0 - 1e-11
        @test all(isfinite, g_hand)

        # The selected cells deliberately straddle the first right/top E-PML
        # nodes, so this comparison exercises the corrected staggered mapping.
        @test problem.mask[problem.config.nx - problem.config.cpml.npml + 1, 8]
        @test problem.mask[9, problem.config.ny - problem.config.cpml.npml + 1]
    end

    @testset "first time step at the source cell" begin
        # In the first step the field is nonzero only at the source cell, so the
        # first reverse step adds to the gradient only there. With the source cell
        # in the window, a sweep that skips that step disagrees with Enzyme.
        q = problem
        mask = copy(q.mask)
        mask[q.config.source.ix, q.config.source.iy] = true
        x0 = [q.eps_bg[i, j] for j in 1:q.config.ny for i in 1:q.config.nx if mask[i, j]]
        g_hand = GPRADFWI.hand_adjoint_gradient(x0, q.config, q.obs, q.src,
                                                q.eps_bg, q.deps, q.tau, q.sigma, mask)
        g_ad = zeros(length(x0))
        Enzyme.autodiff(Enzyme.Reverse, GPRADFWI.forward_misfit, Enzyme.Active,
                        Enzyme.Duplicated(x0, g_ad), Enzyme.Const(q.config), Enzyme.Const(q.obs),
                        Enzyme.Const(q.src), Enzyme.Const(q.eps_bg), Enzyme.Const(q.deps),
                        Enzyme.Const(q.tau), Enzyme.Const(q.sigma), Enzyme.Const(mask),
                        Enzyme.Const(:eps_inf))
        @test norm(g_hand - g_ad) / norm(g_ad) < 1e-9
    end

    @testset "directional finite difference" begin
        Random.seed!(20260716)
        direction = randn(length(problem.x0))
        direction ./= norm(direction)
        g_hand = GPRADFWI.hand_adjoint_gradient(
            problem.x0, problem.config, problem.obs, problem.src,
            problem.eps_bg, problem.deps, problem.tau, problem.sigma,
            problem.mask,
        )
        objective(x) = GPRADFWI.forward_misfit(
            x, problem.config, problem.obs, problem.src, problem.eps_bg,
            problem.deps, problem.tau, problem.sigma, problem.mask, :eps_inf,
        )
        h = 1e-5
        fd = (objective(problem.x0 .+ h .* direction) -
              objective(problem.x0 .- h .* direction)) / (2.0 * h)
        adj = dot(g_hand, direction)
        rel = abs(adj - fd) / max(abs(adj), abs(fd), 1e-12)
        @test rel < 2e-4
    end

    @testset "zero-relaxation eps_inf gradient (tau=0, deps!=0)" begin
        # Exercises the zero-relaxation branch of init_debye_coeffs, where deps
        # folds into the effective permittivity instead of into c2. The hand
        # reverse must reconstruct the same effective denominator; a mismatch
        # here mis-scales d(ca)/d(eps_inf) and d(cb)/d(eps_inf).
        nx, ny, p, nt = 18, 16, 3, 38
        config = create_config(
            nx=nx, ny=ny, dx=0.01, fc=600e6, npml=p,
            src_ix=9, src_iy=7, rx_iy=5, rx_ix_list=[4, 9, 14], nt=nt,
        )
        src = zeros(nt); src[2] = 1.0e-3; src[3] = -6.0e-4; src[4] = 2.0e-4
        eps_bg = fill(3.2, nx, ny)
        deps = fill(1.4, nx, ny)          # nonzero relaxation strength
        tau = zeros(nx, ny)               # zero relaxation time -> instantaneous
        sigma = fill(0.002, nx, ny)
        mask = falses(nx, ny)
        mask[9, 8] = true; mask[10, 8] = true
        mask[nx - p, 8] = true; mask[9, ny - p] = true
        eps_true = copy(eps_bg)
        for (k, idx) in enumerate(findall(mask))
            i, j = Tuple(idx)
            eps_true[i, j] += (0.6, 0.35, 0.5, 0.4)[k]
        end
        obs = run_forward!(config, eps_true, deps, tau, sigma, src)
        x0 = [eps_bg[i, j] for j in 1:ny for i in 1:nx if mask[i, j]]
        g_hand = GPRADFWI.hand_adjoint_gradient(
            x0, config, obs, src, eps_bg, deps, tau, sigma, mask,
        )
        g_ad = zeros(length(x0))
        Enzyme.autodiff(
            Enzyme.Reverse, GPRADFWI.forward_misfit, Enzyme.Active,
            Enzyme.Duplicated(x0, g_ad),
            Enzyme.Const(config), Enzyme.Const(obs), Enzyme.Const(src),
            Enzyme.Const(eps_bg), Enzyme.Const(deps), Enzyme.Const(tau),
            Enzyme.Const(sigma), Enzyme.Const(mask), Enzyme.Const(:eps_inf),
        )
        rel_l2 = norm(g_hand - g_ad) / max(norm(g_ad), 1e-30)
        @test rel_l2 < 1e-9
        @test all(isfinite, g_hand)
    end
end

@testset "A normal hand gradient can sum subnormal terms" begin
    c = create_config(nx=3, ny=3, dx=0.01, fc=500e6, npml=0, nt=16,
                      src_ix=2, src_iy=2, rx_iy=2, rx_ix_list=[2])
    e = fill(4.0,3,3)
    z = zero(e)
    mask = falses(3,3)
    mask[2,2] = true
    grad(w) = hand_adjoint_gradient([4.0,0.0], c, zeros(c.nt,1), w, e, z, z, z, mask, :both)
    # With zero observations a binary change of source amplitude enters
    # twice, once through E and once through the receiver residual.
    expected = ldexp.(grad(ones(c.nt)), -1048)
    @test all(v -> abs(v) > floatmin(Float64), expected)
    @test grad(fill(0x1p-524,c.nt)) == expected
end

@testset "A separate receiver cannot suppress a weak hand gradient" begin
    c = create_config(nx=4,ny=3,dx=.01,fc=500e6,npml=0,nt=16,
                      src_ix=2,src_iy=2,rx_iy=2,rx_ix_list=[2,3])
    e = fill(4.,4,3)
    z = zero(e)
    mask = falses(size(e))
    mask[2,2] = true
    data = zeros(c.nt,2)
    grad(w;kw...) = hand_adjoint_gradient(c,data,w,e,z,z,z,mask,:both;kw...)
    # The first sample one cell away is independent of the material.
    # With zero data elsewhere the two gradients scale as the drive squared.
    expected = ldexp.(grad(ones(c.nt)), -1048)
    @test all(v -> abs(v) > floatmin(Float64), expected)
    w = fill(0x1p-524,c.nt)
    data[1,2] = 1.
    # Allow rounding of the individual products in the subnormal range.
    @test all(isapprox.(grad(w),expected;rtol=2e-14))
    full = grad(w;diagnostics=true)
    @test iszero(full.synthetic[1,2])
    @test all(isapprox.(full.gradient,expected;rtol=2e-14))
end
