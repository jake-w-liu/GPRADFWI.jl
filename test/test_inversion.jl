@testset verbose = true "Inversion" begin

    small_config(; nx=20, ny=20, npml=4, nt=40) = create_config(
        nx=nx, ny=ny, dx=0.01, fc=300e6, npml=npml,
        src_ix=nx ÷ 2, src_iy=ny ÷ 2,
        rx_iy=npml + 2,
        rx_ix_list=collect((npml + 2):3:(nx - npml - 1)),
        nt=nt,
    )

    # ── Helper: small test problem matching the paper ─────────────────────

    function setup_small_inversion(; nt=100)
        nx, ny = 40, 30
        dx = 0.01
        fc = 300e6
        npml = 5

        config = create_config(
            nx=nx, ny=ny, dx=dx, fc=fc, npml=npml,
            src_ix=nx÷2, src_iy=ny÷2,
            rx_iy=npml+2,
            rx_ix_list=collect((npml+2):3:(nx-npml-1)),
            nt=nt
        )

        # Background: uniform ε∞=3, non-dispersive
        eps_inf_bg = fill(3.0, nx, ny)
        deps = zeros(nx, ny)
        tau = zeros(nx, ny)
        sigma = fill(0.001, nx, ny)

        # True model: anomaly with ε∞=5 in a 3×3 patch at center
        eps_inf_true = copy(eps_inf_bg)
        cx, cy = nx÷2, ny÷2
        for j in (cy-1):(cy+1), i in (cx-1):(cx+1)
            eps_inf_true[i, j] = 5.0
        end

        # Inversion mask: 7×7 region around anomaly
        param_mask = falses(nx, ny)
        for j in (cy-3):(cy+3), i in (cx-3):(cx+3)
            param_mask[i, j] = true
        end

        src = create_source(config)

        # Generate observed data from true model
        obs_data = run_forward!(config, eps_inf_true, deps, tau, sigma, src)

        return config, eps_inf_bg, eps_inf_true, deps, tau, sigma,
               param_mask, src, obs_data
    end

    # ── Category A: Finite-difference gradient ────────────────────────────

    @testset "fd_gradient — quadratic function" begin
        # Test on f(x) = 0.5 * ||x||², gradient = x
        f_quad(x) = 0.5 * dot(x, x)
        x = [1.0, -2.0, 3.0, 0.5]
        g = fd_gradient(f_quad, x)

        # Central FD of quadratic is exact to machine precision
        # Error bound: O(h²) for central FD; for quadratic, higher-order terms vanish
        # → limited only by Float64 round-off
        @test isapprox(g, x; rtol=1e-9)  # rtol=1e-9: h=1e-5, round-off ≈ eps/h ≈ 1e-11
        @test_throws ArgumentError fd_gradient(f_quad, x; h=0.0)
        @test_throws ArgumentError fd_gradient(f_quad, x; h=Inf)
    end

    @testset "Exact objective samples on a finite-difference stencil" begin
        # At the stencil points (0.75, 1, 1.25, 1.5) these linear functions
        # return exact integers. Subtraction in the result type can wrap.
        for lower in (nothing, [1.0])
            @test fd_gradient(x -> UInt(8-4only(x)), [1.0]; h=0.25, lower) == [-4.0]
            @test fd_gradient(x -> (UInt(1)<<60) + UInt(4only(x)), [1.0]; h=0.25, lower) == [4.0]
        end
        f(x) = Int(0x1p64*(only(x)-1))
        @test fd_gradient(f, [1.0]; h=0.25) == [0x1p64]
        @test fd_gradient(x -> f(x)//3, [1.0]; h=0.25) == [0x1p64/3]
        # Rounding via a finite-precision intermediate can erase the bit
        # just above a binary64 midpoint, even at default BigFloat precision.
        Q = Rational{BigInt}
        slope = 1 + Q(0x1p-53) + Q(0x1p-1000)
        @test fd_gradient(z -> Q(only(z))*slope, [0.]; h=.5) == [nextfloat(1.)]
        setprecision(BigFloat,32) do
            @test fd_gradient(z -> (7-8Q(only(z)))/3, [0.]; h=.5) == [-8/3]
        end
    end

    @testset "fd_gradient — Rosenbrock function" begin
        # f(x,y) = (1-x)² + 100(y-x²)²
        # ∇f = [-2(1-x) - 400x(y-x²), 200(y-x²)]
        f_rosen(v) = (1.0 - v[1])^2 + 100.0 * (v[2] - v[1]^2)^2
        x = [1.5, 2.0]
        g = fd_gradient(f_rosen, x)

        grad_exact = [
            -2.0 * (1.0 - x[1]) - 400.0 * x[1] * (x[2] - x[1]^2),
            200.0 * (x[2] - x[1]^2)
        ]

        # rtol=1e-6: central FD with h=1e-5 on polynomial → O(h²)=O(1e-10),
        # but function values ~O(1) so absolute error dominates at ~1e-10 level;
        # relative error on gradient components ~1e-8 to 1e-6
        @test isapprox(g, grad_exact; rtol=1e-6)
    end

    @testset "fd_gradient — active bounds stay physical" begin
        lower = [0.0, -2.0, 1.0]
        upper = [4.0, 1.0, 1.0]
        x = [0.0, 1.0, 1.0]
        function bounded_quadratic(v)
            (all(lower .<= v) && all(v .<= upper)) ||
                throw(DomainError(v, "probe left bounds"))
            return (v[1] - 2.0)^2 + 3.0 * v[2]^2 + 7.0 * v[3]
        end

        gradient = fd_gradient(bounded_quadratic, x; h=1e-4,
                               lower=lower, upper=upper)
        # One-sided second-order differences are exact for the two quadratic
        # terms; h=1e-4 limits cancellation to O(eps/h), while 2e-10 remains
        # well below the error caused by a sign or stencil-factor mutation.
        # The fixed third coordinate has projected derivative zero.
        @test isapprox(gradient, [-4.0, 6.0, 0.0]; rtol=2e-10, atol=2e-10)
        @test_throws DimensionMismatch fd_gradient(
            bounded_quadratic, x; lower=lower[1:2], upper=upper,
        )
        @test_throws DomainError fd_gradient(
            bounded_quadratic, [-0.1, 1.0, 1.0]; lower=lower, upper=upper,
        )
        # Recover the slope of a translated linear function down to one
        # representable neighbor, keeping every evaluation inside the box.
        for (lo, hi, h) in ((1.,nextfloat(1.),1e-5), (prevfloat(1.),1.,1e-5),
                            (prevfloat(1.),nextfloat(1.),1e-5), (-Inf,Inf,1e-20))
            function linear(v)
                lo <= only(v) <= hi || error("probe outside interval")
                return 3 * (only(v) - 1)
            end
            @test fd_gradient(linear,[1.]; lower=[lo],upper=[hi],h) == [3.]
        end
        narrow(v) = ((only(v)-1) / eps())^2
        @test fd_gradient(narrow,[1.]; lower=[prevfloat(1.)],upper=[nextfloat(1.)]) == [0.]
        @test fd_gradient(only,[0.]; h=1e308) == [1.]
        @test fd_gradient(v -> only(v)-1, [1.]; h=eps(), scales=[big"1.4"]) == [1.]
    end

    # ── Category F: AD vs FD cross-validation ─────────────────────────────

    @testset "AD gradient matches FD gradient — quadratic" begin
        f_quad(x) = 0.5 * dot(x, x)
        x = [1.0, -2.0, 3.0]

        g_fd = fd_gradient(f_quad, x)
        g_ad = ad_gradient(f_quad, x)

        # Both should match the analytical gradient x
        # rtol=1e-9: FD limited by h², AD exact up to Float64
        @test isapprox(g_ad, x; rtol=1e-12)    # AD of quadratic is exact
        @test isapprox(g_ad, g_fd; rtol=1e-8)  # AD vs FD agree
    end

@testset "Forward-misfit parameter layout validation" begin
    config = small_config(nx=20, ny=20, npml=4, nt=4)
    eps_inf = fill(4.0, config.nx, config.ny)
    deps = zeros(config.nx, config.ny)
    tau = fill(1e-9, config.nx, config.ny)
    sigma = zeros(config.nx, config.ny)
    src = zeros(config.nt)
    obs = zeros(config.nt, length(config.rx_ix))
    mask = falses(config.nx, config.ny)
    mask[10, 10] = true

    args = (config, obs, src, eps_inf, deps, tau, sigma, mask)
    @test_throws ArgumentError forward_misfit([4.0], args..., :unknown)
    @test_throws DimensionMismatch forward_misfit(Float64[], args..., :eps_inf)
    @test_throws DimensionMismatch forward_misfit([4.0, 5.0], args..., :eps_inf)
    @test_throws DimensionMismatch forward_misfit([4.0], config, obs, src,
                                                   eps_inf, deps, tau[1:end-1, :],
                                                   sigma, mask, :eps_inf)
    @test_throws DimensionMismatch forward_misfit([4.0], config, obs, src,
                                                   eps_inf, deps, tau,
                                                   sigma[1:end-1, :], mask, :eps_inf)

    boundary_cells = (
        (1, config.ny ÷ 2), (config.nx, config.ny ÷ 2),
        (config.nx ÷ 2, 1), (config.nx ÷ 2, config.ny),
    )
    for (i, j) in boundary_cells
        boundary_mask = falses(config.nx, config.ny)
        boundary_mask[i, j] = true
        @test_throws ArgumentError forward_misfit(
            [4.0], config, obs, src, eps_inf, deps, tau, sigma,
            boundary_mask, :eps_inf,
        )
    end

    interior_cpml_mask = falses(config.nx, config.ny)
    interior_cpml_mask[2, 2] = true
    # Cell (2,2) lies inside the CPML strip but is an updated E node, so it is
    # a valid inversion cell; substituting the unchanged value gives zero loss.
    @test forward_misfit(
        [4.0], config, obs, src, eps_inf, deps, tau, sigma,
        interior_cpml_mask, :eps_inf,
    ) == 0.0
end

@testset "Sigma-only regularization diagnostics" begin
    config = small_config(nx=20, ny=20, npml=4, nt=4)
    eps_inf = fill(4.0, config.nx, config.ny)
    deps = zeros(config.nx, config.ny)
    tau = fill(1e-9, config.nx, config.ny)
    sigma = zeros(config.nx, config.ny)
    sigma[10, 10] = 1e-3
    sigma[11, 10] = 3e-3
    src = zeros(config.nt)
    obs = zeros(config.nt, length(config.rx_ix))
    mask = falses(config.nx, config.ny)
    mask[10:11, 10] .= true

    callback_records = NamedTuple[]
    callback = state -> push!(callback_records, state)
    result = run_fwi_multisource([config], [obs], [src], eps_inf, deps, tau,
                                 sigma, mask; max_iter=1, param_type=:sigma,
                                 use_ad=false, verbose=false, lambda=0.0,
                                 lambda_sigma=1.0, callback=callback)
    expected = (sigma[11, 10] - sigma[10, 10])^2
    @test result.loss_reg_eps_history[1] == 0.0
    @test result.loss_reg_sigma_history[1] ≈ expected
    @test result.loss_history[1] ≈ result.loss_reg_sigma_history[1]
    @test length(callback_records) == 2
    @test callback_records[1].iteration == 0
    @test callback_records[2].iteration == 1
    @test callback_records[end].loss_total ≈ result.loss_history[end]
    @test all(0.0 .<= callback_records[end].params .<= 0.1)
end

@testset "Returned FWI model matches final history entry" begin
    config = small_config(nx=20, ny=20, npml=4, nt=40)
    eps_init = fill(4.0, config.nx, config.ny)
    eps_true = copy(eps_init)
    eps_true[config.source.ix, config.source.iy] = 6.0
    deps = zeros(config.nx, config.ny)
    tau = fill(1e-9, config.nx, config.ny)
    sigma = zeros(config.nx, config.ny)
    src = zeros(config.nt)
    src[2] = 1e-9
    obs = run_forward!(config, eps_true, deps, tau, sigma, src)
    mask = falses(config.nx, config.ny)
    mask[config.source.ix, config.source.iy] = true

    result = run_fwi(config, obs, src, eps_init, deps, tau, sigma, mask;
                     max_iter=1, param_type=:eps_inf, use_ad=false,
                     verbose=false)
    final_params = [result.eps_inf_est[config.source.ix, config.source.iy]]
    final_loss = forward_misfit(final_params, config, obs, src, eps_init,
                                deps, tau, sigma, mask, :eps_inf)
    # The losses are near 1e-12 (a source of 1e-9 A m), so only a relative tolerance compares
    # them: with an absolute 1e-12 a model 1% away from the returned one would pass.
    @test final_loss ≈ result.loss_history[end] rtol=1e-12
end

@testset "AD gradient matches FD gradient — FDTD misfit" begin
        Random.seed!(401)
        config, eps_inf_bg, eps_inf_true, deps, tau, sigma,
            param_mask, src, obs_data = setup_small_inversion(nt=50)

        # Pack initial parameters
        np = count(param_mask)
        x0 = Float64[]
        for j in 1:config.ny, i in 1:config.nx
            if param_mask[i, j]
                push!(x0, eps_inf_bg[i, j])
            end
        end

        objective(x) = forward_misfit(x, config, obs_data, src,
                                       eps_inf_bg, deps, tau, sigma,
                                       param_mask, :eps_inf)

        g_fd = fd_gradient(objective, x0; h=1e-5)

        # Use direct Enzyme.autodiff on forward_misfit (not closures)
        dx = zeros(length(x0))
        Enzyme.autodiff(Enzyme.Reverse, forward_misfit, Enzyme.Active,
            Enzyme.Duplicated(x0, dx),
            Enzyme.Const(config),
            Enzyme.Const(obs_data),
            Enzyme.Const(src),
            Enzyme.Const(eps_inf_bg),
            Enzyme.Const(deps),
            Enzyme.Const(tau),
            Enzyme.Const(sigma),
            Enzyme.Const(param_mask),
            Enzyme.Const(:eps_inf))

        # The AD and FD gradients should agree to within FD truncation error
        # Central FD: error ~ O(h²) ≈ 1e-10, relative to gradient norm
        rel_err = norm(dx - g_fd) / max(norm(g_fd), 1e-20)
        @test rel_err < 1e-5  # conservative: allow for FDTD accumulation through nt=50 steps
    end

    # ── Category A: forward_misfit zero at true model ─────────────────────

    @testset "forward_misfit is zero at true model" begin
        Random.seed!(402)
        config, eps_inf_bg, eps_inf_true, deps, tau, sigma,
            param_mask, src, obs_data = setup_small_inversion(nt=50)

        # Pack TRUE parameters
        x_true = Float64[]
        for j in 1:config.ny, i in 1:config.nx
            if param_mask[i, j]
                push!(x_true, eps_inf_true[i, j])
            end
        end

        misfit = forward_misfit(x_true, config, obs_data, src,
                                 eps_inf_bg, deps, tau, sigma,
                                 param_mask, :eps_inf)

        # Misfit at true model should be exactly zero (synthetic data = forward(true))
        @test isapprox(misfit, 0.0; atol=1e-10)  # atol=1e-10: Float64 accumulation over nt×nrx
    end

    @testset "forward_misfit is positive at wrong model" begin
        Random.seed!(403)
        config, eps_inf_bg, eps_inf_true, deps, tau, sigma,
            param_mask, src, obs_data = setup_small_inversion(nt=50)

        # Pack BACKGROUND (wrong) parameters
        x_wrong = Float64[]
        for j in 1:config.ny, i in 1:config.nx
            if param_mask[i, j]
                push!(x_wrong, eps_inf_bg[i, j])
            end
        end

        misfit = forward_misfit(x_wrong, config, obs_data, src,
                                 eps_inf_bg, deps, tau, sigma,
                                 param_mask, :eps_inf)

        @test misfit > 0.0  # wrong model must have positive misfit
    end

    # ── Category F: FWI round-trip — recover known anomaly ────────────────

    @testset "FWI round-trip: recover anomaly" begin
        Random.seed!(404)
        config, eps_inf_bg, eps_inf_true, deps, tau, sigma,
            param_mask, src, obs_data = setup_small_inversion(nt=80)

        # Run FWI from background model
        result = run_fwi(config, obs_data, src,
                         eps_inf_bg, deps, tau, sigma, param_mask;
                         max_iter=15, param_type=:eps_inf,
                         use_ad=false,  # use FD for reliability in tests
                         verbose=false)

        # Loss should decrease
        @test result.loss_history[end] < result.loss_history[1]  # FWI must reduce misfit

        # Loss reduction should be significant (> 50%)
        reduction = 1.0 - result.loss_history[end] / result.loss_history[1]
        @test reduction > 0.5  # at least 50% misfit reduction

        # The reconstructed ε∞ at the anomaly center should be > background
        cx, cy = config.nx ÷ 2, config.ny ÷ 2
        @test result.eps_inf_est[cx, cy] > eps_inf_bg[cx, cy]  # anomaly detected (εr > 3)
    end

    # ── Category B: Gradient descent direction ────────────────────────────

    @testset "Gradient points in descent direction" begin
        Random.seed!(405)
        config, eps_inf_bg, eps_inf_true, deps, tau, sigma,
            param_mask, src, obs_data = setup_small_inversion(nt=50)

        x0 = Float64[]
        for j in 1:config.ny, i in 1:config.nx
            if param_mask[i, j]
                push!(x0, eps_inf_bg[i, j])
            end
        end

        objective(x) = forward_misfit(x, config, obs_data, src,
                                       eps_inf_bg, deps, tau, sigma,
                                       param_mask, :eps_inf)

        f0 = objective(x0)
        g = fd_gradient(objective, x0)

        # Step in negative gradient direction should decrease the objective
        alpha = 1e-6 / norm(g)  # small step to stay in linear regime
        x_step = x0 .- alpha .* g
        f_step = objective(x_step)

        @test f_step < f0  # steepest descent must decrease cost
    end

    @testset "Projected Armijo search and steepest descent fallback" begin
        terms(value) = (; total=value, data=value, reg_eps=0.0, reg_sigma=0.0)
        # From zero, a unit step decreases the objective by only 5e-5.
        # Its slope is -1, so the Armijo condition requires a decrease of 1e-4.
        c = 1 - 5e-5
        cost(x) = terms(1 - x[1] + c*x[1]^2)
        derivative(x) = [2c*x[1] - 1]
        run = GPRADFWI._projected_lbfgs(cost, derivative, [0.0], [-2.0], [2.0];
                                        max_iter=1, verbose=false)
        @test 0 < only(run.x) < 1
        @test run.line_search_backtracks[end] >= 1
        @test run.loss_history[end] <= 1 - 1e-4 * only(run.x)

        # For this curvature a descent step must have alpha < 2e-8. Without curvature
        # information the first step is f/|g|^2 = 5e-9, accepted at the first trial.
        stiff_cost(x) = terms(5e7 * x[1]^2)
        stiff_gradient(x) = [1e8 * x[1]]
        initial = [1e-8]
        first = GPRADFWI._projected_lbfgs(stiff_cost, stiff_gradient, initial, [-1.0], [1.0];
                                          max_iter=1, verbose=false)
        @test length(first.loss_history) == 2
        @test first.line_search_backtracks[end] == 0
        @test first.step_alpha_history[end] ≈ 5e-9
        @test only(first.x) ≈ 5e-9
        @test first.loss_history[end] == stiff_cost(first.x).total < stiff_cost(initial).total

        # At the ends of the Float64 range the restart along steepest descent stays finite:
        # with a gradient norm below 1/floatmax(Float64) the step 1/|g| would overflow, and
        # with |g| scale^2 beyond floatmax the direction would; both fits still move to x = 1.
        # A first L-BFGS direction that overflows goes straight to the restart (fewer than the
        # 24 trials of a failed search).
        for (c, s) in ((1e-310, 1.0), (1e295, 1e7))
            evaluations = Ref(0)
            tiny = GPRADFWI._projected_lbfgs(x -> (evaluations[] += 1; (total=c * 0.5 * sum(abs2, x .- 1), data=0.0, reg_eps=0.0, reg_sigma=0.0)),
                                             x -> c .* (x .- 1), fill(0.5, 5), fill(-10.0, 5), fill(10.0, 5);
                                             max_iter=5, verbose=false, scale=fill(s, 5))
            @test length(tiny.loss_history) >= 2
            @test evaluations[] < 24
            @test maximum(abs, tiny.x .- 1) < 1e-6
        end
        # A restart direction that underflows to zero (gradient 1e-300 in coordinates scaled by
        # 1e-30) is formed from the normalized gradient and still reaches the minimum.
        let c = 1e-300, s = 1e-30, xs = fill(3e-30, 3)
            under = GPRADFWI._projected_lbfgs(x -> (total=c * 0.5 * sum(abs2, (x .- xs) ./ s), data=0.0, reg_eps=0.0, reg_sigma=0.0),
                                              x -> (c .* ((x .- xs) ./ s)) ./ s, fill(1e-30, 3), fill(-1e-29, 3), fill(1e-29, 3);
                                              max_iter=10, verbose=false, scale=fill(s, 3))
            @test length(under.loss_history) >= 2
            @test maximum(abs, under.x ./ s .- 3) < 1e-6
        end

        # When every trial of the first search fails (here the objective reports an
        # unstable model for those 24 trials), the search restarts along steepest
        # descent from one unit in scaled coordinates and finds a step that satisfies Armijo.
        calls = Ref(0)
        unstable_first(x) = (calls[] += 1; 2 <= calls[] <= 25 ? throw(DomainError(x, "unstable")) : stiff_cost(x))
        retry = GPRADFWI._projected_lbfgs(unstable_first, stiff_gradient, initial, [-1.0], [1.0];
                                          max_iter=1, verbose=false)
        @test length(retry.loss_history) == 2
        @test retry.line_search_backtracks[end] >= 24
        alpha = retry.step_alpha_history[end]
        @test 0 < alpha < 2e-8
        @test only(retry.x) ≈ only(initial) - alpha
        @test retry.loss_history[end] == stiff_cost(retry.x).total < stiff_cost(initial).total

        # An objective that is negative at the start has no zero to aim for: the
        # first step is the unit step, and its quadratic interpolation lands on the
        # minimum at x = 2 after one backtrack.
        shifted = GPRADFWI._projected_lbfgs(x -> terms((x[1] - 2)^2 - 10), x -> [2(x[1] - 2)],
                                            [0.0], [-10.0], [10.0]; max_iter=1, verbose=false)
        @test only(shifted.x) == 2
        @test shifted.line_search_backtracks[end] == 1
    end

    # ── Category D: Single-cell inversion ─────────────────────────────────

    @testset "Single-parameter inversion" begin
        Random.seed!(406)
        nx, ny = 30, 25
        dx = 0.01
        fc = 300e6
        npml = 5
        nt = 60

        config = create_config(
            nx=nx, ny=ny, dx=dx, fc=fc, npml=npml,
            src_ix=15, src_iy=13, rx_iy=npml+2,
            rx_ix_list=[10, 15, 20], nt=nt
        )

        # True model: single cell perturbation
        eps_inf_true = fill(3.0, nx, ny)
        eps_inf_true[15, 13] = 5.0
        deps = zeros(nx, ny)
        tau = zeros(nx, ny)
        sigma = fill(0.001, nx, ny)

        eps_inf_bg = fill(3.0, nx, ny)
        param_mask = falses(nx, ny)
        param_mask[15, 13] = true  # single cell

        src = create_source(config)
        obs_data = run_forward!(config, eps_inf_true, deps, tau, sigma, src)

        result = run_fwi(config, obs_data, src,
                         eps_inf_bg, deps, tau, sigma, param_mask;
                         max_iter=10, param_type=:eps_inf,
                         use_ad=false, verbose=false)

        # The single inverted parameter should move toward true value (5.0)
        @test result.eps_inf_est[15, 13] > 3.5  # moved from 3.0 toward 5.0
    end

    @testset "Initial convergence avoids a no-op line search" begin
        config = small_config(nx=20, ny=20, npml=4, nt=4)
        eps_inf = fill(4.0, config.nx, config.ny)
        deps = zeros(config.nx, config.ny)
        tau = zeros(config.nx, config.ny)
        sigma = zeros(config.nx, config.ny)
        source = zeros(config.nt)
        observed = zeros(config.nt, length(config.rx_ix))
        mask = falses(config.nx, config.ny)
        mask[10, 10] = true

        single = run_fwi(config, observed, source, eps_inf, deps, tau,
                         sigma, mask; max_iter=5, use_ad=false, verbose=false)
        multi = run_fwi_multisource([config], [observed], [source], eps_inf,
                                    deps, tau, sigma, mask; max_iter=5,
                                    use_ad=false, verbose=false)
        @test single.n_iter == 0
        @test multi.n_iter == 0
        @test length(single.loss_history) == 1
        @test length(multi.loss_history) == 1
    end

    @testset "Bounded optimizer contracts and projected stationarity" begin
        @test GPRADFWI._projected_gradient_norm(
            [1.0, 2.0, 3.0], [2.0, -3.0, 4.0],
            [1.0, 0.0, 0.0], [5.0, 2.0, 5.0],
        ) == 4.0

        config = small_config(nx=20, ny=20, npml=4, nt=4)
        eps_inf = fill(4.0, config.nx, config.ny)
        deps = zeros(config.nx, config.ny)
        tau = zeros(config.nx, config.ny)
        sigma = zeros(config.nx, config.ny)
        source = zeros(config.nt)
        observed = zeros(config.nt, length(config.rx_ix))
        mask = falses(config.nx, config.ny)
        mask[10, 10] = true

        args = ([config], [observed], [source], eps_inf, deps, tau, sigma, mask)
        @test_throws ArgumentError run_fwi_multisource(
            args...; use_ad=false, verbose=false, lambda=-1.0,
        )
        @test_throws ArgumentError run_fwi_multisource(
            args...; use_ad=false, verbose=false,
            lower_bound=5.0, upper_bound=4.0,
        )
        @test_throws ArgumentError run_fwi_multisource(
            args...; use_ad=false, verbose=false, lower_bound=0.0,
        )
        @test_throws ArgumentError run_fwi_multisource(
            args...; use_ad=false, verbose=false, lower_bound_sigma=-1e-6,
        )
        @test_throws DomainError run_fwi_multisource(
            args...; use_ad=false, verbose=false,
            lower_bound=5.0, upper_bound=6.0,
        )
        @test_throws ArgumentError run_fwi(
            config, observed, source, eps_inf, deps, tau, sigma,
            falses(config.nx, config.ny); use_ad=false, verbose=false,
        )

        boundary_mask = falses(config.nx, config.ny)
        boundary_mask[1, config.ny ÷ 2] = true
        @test_throws ArgumentError run_fwi(
            config, observed, source, eps_inf, deps, tau, sigma,
            boundary_mask; max_iter=0, use_ad=false, verbose=false,
        )
        @test_throws ArgumentError run_fwi_multisource(
            [config], [observed], [source], eps_inf, deps, tau, sigma,
            boundary_mask; max_iter=0, use_ad=false, verbose=false,
        )

        different_spacing = create_config(
            nx=config.nx, ny=config.ny, dx=1.1 * config.dx,
            fc=config.source.fc, npml=config.cpml.npml,
            src_ix=config.source.ix, src_iy=config.source.iy,
            rx_iy=config.rx_iy[1], rx_ix_list=copy(config.rx_ix), nt=config.nt,
        )
        different_source = zeros(different_spacing.nt)
        different_observed = zeros(different_spacing.nt,
                                     length(different_spacing.rx_ix))
        @test_throws DimensionMismatch run_fwi_multisource(
            [config, different_spacing], [observed, different_observed],
            [source, different_source], eps_inf, deps, tau, sigma, mask;
            max_iter=0, use_ad=false, verbose=false,
        )

        different_y_spacing = FDTDConfig(
            config.nx, config.ny, config.dx, 1.1 * config.dy, config.dt,
            config.nt, config.cpml, config.source, copy(config.rx_ix),
            copy(config.rx_iy),
        )
        @test_throws DimensionMismatch run_fwi_multisource(
            [config, different_y_spacing], [observed, copy(observed)],
            [source, copy(source)], eps_inf, deps, tau, sigma, mask;
            max_iter=0, use_ad=false, verbose=false,
        )

        sigma_at_lower_bound = run_fwi_multisource(
            [config], [observed], [source], eps_inf, deps, tau, sigma, mask;
            max_iter=0, param_type=:sigma, use_ad=false, verbose=false,
            lower_bound_sigma=0.0, upper_bound_sigma=0.1,
        )
        # A central probe would sample negative conductivity and throw. The
        # bounded oracle must instead return the unchanged zero-conductivity model.
        @test sigma_at_lower_bound.n_iter == 0
        @test sigma_at_lower_bound.sigma_est[10, 10] == 0.0
    end
end

@testset "Stability floor of eps_inf with an instantaneous pole" begin
    # For this grid min_eps - deps rounds so that adding deps back falls one ulp
    # below min_eps: the old bound failed the stability check at its own value.
    dx, dy, fac, dep = 0.004779066003558275, 0.0024556388006611997, 0.1664275379987532, 0.009473690243618544
    base = create_config(nx=12, ny=12, dx=dx, fc=600e6, npml=2, nt=30,
                         src_ix=6, src_iy=6, rx_iy=4, rx_ix_list=[4, 8])
    make(dx, dy, fac) = FDTDConfig(12, 12, dx, dy, fac * GPRADFWI._vacuum_cfl(dx, dy), 30,
                                   base.cpml, base.source, base.rx_ix, base.rx_iy)
    cfg = make(dx, dy, fac)
    min_eps = (cfg.dt / GPRADFWI._vacuum_cfl(cfg.dx, cfg.dy))^2
    @test_throws DomainError GPRADFWI._validate_material_cfl(cfg, (min_eps - dep) + dep)
    floor = GPRADFWI._stable_eps_floor([cfg], dep)
    @test GPRADFWI._validate_material_cfl(cfg, floor + dep) === nothing
    @test 0 < floor - (min_eps - dep) <= 4eps(min_eps)
    # Random grids, time steps and pole strengths, one and two shots: every floor passes.
    rng = MersenneTwister(20261209)
    passes = map(1:2000) do _
        a = make(0.001 + 0.01rand(rng), 0.001 + 0.01rand(rng), 0.05 + 0.94rand(rng))
        b = make(0.001 + 0.01rand(rng), 0.001 + 0.01rand(rng), 0.05 + 0.94rand(rng))
        d = rand(rng) < 0.2 ? 0.0 : 0.1rand(rng)
        f = GPRADFWI._stable_eps_floor([a, b], d)
        all(c -> GPRADFWI._validate_material_cfl(c, f + d) === nothing, (a, b))
    end
    @test all(passes)
end

@testset "The termination callback distinguishes all three optimizer exits" begin
    terms(x)=(total=x[1]^2,data=x[1]^2,reg_eps=0.,reg_sigma=0.)
    grad(x)=[2x[1]]
    function stopped(f, x, lower, steps)
        reasons=Symbol[]
        GPRADFWI._projected_lbfgs(f,grad,[x],[lower],[3.];max_iter=steps,
                                 verbose=false,on_stop=reason -> push!(reasons,reason))
        return only(reasons)
    end
    @test stopped(terms,1.,0.,1)==:iteration_limit
    @test stopped(terms,1.,1.,2)==:projected_gradient
    @test stopped(terms,1.,0.,0)==:iteration_limit
    # The descent direction is nonzero, but the loss rounds to one for all trials.
    plateau(x)=merge(terms(x),(total=1.0+x[1]^2,))
    @test stopped(plateau,1e-12,0.,2)==:line_search
end

@testset "Scaling must not hide an initial descent direction" begin
    # At the first collocated sample E = K/eps. With true eps=5 and
    # initial eps=4 the first Polyak displacement is 4*(1-4/5)/2 = 0.4.
    c = create_config(nx=7, ny=6, dx=0.01, fc=500e6, npml=1, nt=1,
                      src_ix=3, src_iy=3, rx_ix_list=[3], rx_iy=3)
    e, z = fill(4.0,7,6), zeros(7,6)
    mask = falses(size(e))
    mask[3,3] = true
    wave = [1e-156]
    obs = run_forward!(c,fill(5.0,size(e)),z,z,z,wave)
    reason = Ref(:unset)
    fit = run_fwi(c,obs,wave,e,z,z,z,mask; eps_scale=1e-30, gradient_backend=:adjoint,
                  max_iter=1, verbose=false, on_stop=r -> (reason[] = r))
    @test first(fit.grad_norm_history) > floatmin(Float64)
    @test reason[] === :iteration_limit
    @test fit.eps_inf_est[3,3] ≈ 4.4 rtol=16eps()  # rounded field, residual and slope

    # A second coordinate can prevent common rescaling. Distinguish a
    # lost gradient from a legitimate stop at an active lower bound.
    cost(x) = (; total=1e-300*x[1], data=1e-300*x[1], reg_eps=0., reg_sigma=0.)
    step(x) = GPRADFWI._projected_lbfgs(cost, x -> [1e-300,0.], x, ones(2), fill(5.,2);
                                        max_iter=1, verbose=false, scale=[1e-30,1.])
    @test_throws DomainError step([2.,1.])
    @test step([1.,1.]).x == [1.,1.]
end

@testset "Inversion accepts the same rounded CFL boundary as propagation" begin
    b = create_config(nx=12, ny=12, dx=0.01, fc=600e6, npml=2, nt=9,
                      src_ix=6, src_iy=6, rx_iy=4, rx_ix_list=[4, 8])
    mask = falses(12, 12)
    mask[6, 6] = true
    wave = [0.1; zeros(8)]
    z = zeros(12, 12)
    # The inverse formula rounds up in the first example. In the second it
    # rounds down, and subtracting the pole strength gives exactly zero.
    for (dt, ei, de) in ((2.0311714639303e-11, 0.7415912116191803, 0.0),
                         (1.2302087100741277e-11, 4.0, 0.27203763880803117))
        c = FDTDConfig(12, 12, b.dx, b.dy, dt, b.nt, b.cpml, b.source, b.rx_ix, b.rx_iy)
        permittivity, strength = fill(ei, 12, 12), fill(de, 12, 12)
        obs = run_forward!(c, permittivity, strength, z, z, wave)
        @test all(isfinite, obs)
        @test run_fwi(c, obs, wave, permittivity, strength, z, z, mask;
                      max_iter=0, verbose=false, gradient_backend=:adjoint).loss_history == [0.0]
        bound = GPRADFWI._stable_eps_floor([c], de)
        @test 0 < bound <= ei
        @test GPRADFWI._validate_material_cfl(c, bound + de) === nothing
        @test_throws DomainError GPRADFWI._validate_material_cfl(c, prevfloat(bound) + de)
    end
end

@testset "Subnormal flushing stays inside the numerical work" begin
    # The helper flushes inside and restores the caller's mode, also after an error.
    @test !get_zero_subnormals()
    @test GPRADFWI._flush_subnormals(get_zero_subnormals)
    @test !get_zero_subnormals()
    @test_throws ErrorException GPRADFWI._flush_subnormals(() -> error("inside"))
    @test !get_zero_subnormals()
    # Public calls leave the mode as they found it. The default lower bound of
    # run_fwi, nextfloat(0.0), is subnormal, so bound checks and callbacks must
    # not run with subnormal inputs read as zero.
    c = create_config(nx=24, ny=20, dx=0.01, fc=600e6, npml=4, nt=80, src_ix=8, src_iy=6,
                      rx_iy=6, rx_ix_list=[6, 12, 18])
    e, d, t, s = fill(4.0, 24, 20), fill(1.2, 24, 20), fill(0.4e-9, 24, 20), fill(0.002, 24, 20)
    w = create_source(c)
    truth = copy(e); truth[11:14, 10:13] .= 6.0
    obs = run_forward!(c, truth, d, t, s, w)
    @test !get_zero_subnormals()
    mask = falses(24, 20); mask[10:15, 9:14] .= true
    modes = Bool[]
    r = run_fwi(c, obs, w, e, d, t, s, mask; max_iter=2, verbose=false, gradient_backend=:adjoint,
                callback=state -> push!(modes, get_zero_subnormals()))
    @test r.n_iter > 0 && !isempty(modes) && !any(modes)
    @test !get_zero_subnormals()
end

@testset "Penalty and damping terms of the joint 2D objective" begin
    nx, ny = 30, 26
    shots = [create_config(; nx, ny, dx=0.01, fc=600e6, npml=4, src_ix=sx, src_iy=7, rx_iy=7, rx_ix_list=[9, 13, 17, 21], nt=60)
             for sx in (10, 19)]
    e = [4.0 + 0.01i - 0.02j for i in 1:nx, j in 1:ny]
    d = fill(1.5, nx, ny); tau = fill(0.3e-9, nx, ny)
    s = [3e-3 + 1e-5 * i + 2e-5 * j for i in 1:nx, j in 1:ny]
    mask = falses(nx, ny); mask[13:16, 12:14] .= true
    truth = copy(e); truth[mask] .+= 0.7
    waves = map(create_source, shots)
    obs = [run_forward!(c, truth, d, tau, s .* 1.5, w) for (c, w) in zip(shots, waves)]
    lam, lam_s, damp, damp_s, sigma_scale = 30.0, 4e7, 11.0, 9e6, 2e-3
    records = Any[]
    fit = run_fwi_multisource(shots, obs, waves, e, d, tau, s, mask; param_type=:both, gradient_backend=:adjoint,
                              lambda=lam, lambda_sigma=lam_s, lambda_damp=damp, lambda_damp_sigma=damp_s,
                              sigma_scale, max_iter=3, verbose=false, callback=r -> push!(records, r))
    @test length(records) == 4
    x0 = records[1].params
    # Independent forms on the 4 x 3 window: column-major cells, permittivity then conductivity in each cell.
    maps(x) = (reshape(x[1:2:end], 4, 3), reshape(x[2:2:end], 4, 3))
    rough(a) = sum(abs2, diff(a; dims=1)) + sum(abs2, diff(a; dims=2))
    function rough_gradient(a)
        g = zero(a)
        dx, dy = diff(a; dims=1), diff(a; dims=2)
        g[1:end-1, :] .-= 2 .* dx; g[2:end, :] .+= 2 .* dx
        g[:, 1:end-1] .-= 2 .* dy; g[:, 2:end] .+= 2 .* dy
        return g
    end
    for r in records
        x = r.params
        xe, xs = maps(x)
        de, ds = maps(x .- x0)
        @test r.loss_reg_eps ≈ lam * rough(xe) + damp * sum(abs2, de) rtol=1e-12
        @test r.loss_reg_sigma ≈ lam_s * rough(xs) + damp_s * sum(abs2, ds) rtol=1e-12
        data = sum(hand_adjoint_gradient(x, c, o, w, e, d, tau, s, mask, :both) for (c, o, w) in zip(shots, obs, waves))
        ge = lam .* rough_gradient(xe) .+ 2damp .* de
        gs = lam_s .* rough_gradient(xs) .+ 2damp_s .* ds
        total = data .+ vec(permutedims(hcat(vec(ge), vec(gs))))
        @test r.grad_norm ≈ norm(total) rtol=1e-11
        # Each term matters to this norm, so a wrong sign or factor in one of them fails the test.
        @test abs(norm(total) - norm(data)) > 1e-6 * norm(total)
    end
    @test norm(records[end].params .- x0) > 0
    # The first step follows the gradient in the scaled coordinates: each unknown moves by the
    # same multiple of its gradient times its squared scale (1 for permittivity).
    r0 = records[1]
    xe, xs = maps(x0)
    data = sum(hand_adjoint_gradient(x0, c, o, w, e, d, tau, s, mask, :both) for (c, o, w) in zip(shots, obs, waves))
    g0 = data .+ vec(permutedims(hcat(vec(lam .* rough_gradient(xe)), vec(lam_s .* rough_gradient(xs)))))
    step = records[2].params .- x0
    scales = repeat([1.0, sigma_scale], 12)
    ratio = step ./ (g0 .* scales .^ 2)
    @test fit.line_search_backtracks[2] >= 0
    @test all(isapprox.(ratio, ratio[1]; rtol=1e-8))
    @test ratio[1] < 0
end

# Data and waveform in other units, a power of two apart, describe the same problem:
# the misfit and its gradient scale by the square of the factor, and the iterates must
# not change. The first steps of the optimizer are therefore scale-free.
@testset "Iterates do not depend on the scale of the data" begin
    nx, ny = 40, 32
    cfg = create_config(nx=nx, ny=ny, dx=0.01, fc=750e6, npml=5, nt=150,
                        src_ix=10, src_iy=9, rx_iy=9, rx_ix_list=[10, 14, 18, 22])
    bg = fill(4.0, nx, ny); truth = copy(bg); truth[14:17, 11:14] .= 5.0
    deps, tau, sigma = fill(1.8, nx, ny), fill(0.2e-9, nx, ny), fill(0.006, nx, ny)
    wave = create_source(cfg)
    obs = run_forward!(cfg, truth, deps, tau, sigma, wave)
    mask = falses(nx, ny); mask[12:19, 10:16] .= true
    fit(s) = run_fwi(cfg, s .* obs, s .* wave, bg, deps, tau, sigma, mask; gradient_backend=:adjoint,
                     max_iter=4, verbose=false)
    reference = fit(1.0)
    for s in (2.0^-12, 2.0^30)
        scaled = fit(s)
        @test scaled.eps_inf_est == reference.eps_inf_est
        @test scaled.loss_history == reference.loss_history .* s^2
    end
    # 3D: at the amplitude of a 1e-6 A m pulse the first step of the former rule was capped.
    grid = YeeGrid3D(16, 14, 12; spacing=0.01, npml=3)
    model = DebyeModel3D(4.0, 0.005; strengths=1.5, relaxation_times=0.3e-9)
    window = falses(size(grid)); window[7:10, 6:9, 5:8] .= true
    e3 = fill(4.0, size(grid)); e3[window] .+= 0.6
    source = YeePoint3D(5, 7, 6, :Ey)
    rx = [YeePoint3D(i, 8, 6, :Ey) for i in 5:3:12]
    t = collect(0:39); pulse = 1e-6 .* exp.(-((t .- 8) ./ 3) .^ 2) .* cos.(0.45 .* (t .- 8))
    data = forward3d(grid, DebyeModel3D(e3, 0.005; strengths=1.5, relaxation_times=0.3e-9), source, rx, pulse)
    fit3(s) = run_fwi3d(grid, model, [source], [rx], [s .* pulse], [s .* data], window; max_iter=2, verbose=false)
    reference3 = fit3(1.0)
    scaled3 = fit3(2.0^20)
    @test scaled3.x == reference3.x
    @test scaled3.loss_history == reference3.loss_history .* 2.0^40
end

@testset "Monolithic gradient norm and first step at a tiny amplitude" begin
    c = create_config(nx=7,ny=7,npml=2,dx=.01,fc=500e6,nt=1,src_ix=3,src_iy=3,
                      rx_iy=3,rx_ix_list=[3])
    e, d, t, s = map(v -> fill(v,7,7), (4., .7, 3c.dt, .005))
    mask = falses(size(e))
    mask[3,3] = true
    # At the collocated receiver, E is inversely proportional to D. The
    # first displacement for the half-square loss is L / |g| = D / (2eps0).
    h = big(c.dt)
    D = big(eps0)*(4 + big(d[1])*h/(big(t[1])+h/2)) + big(s[1])*h/2
    a = 0x1p-280
    E = h*a/(big(c.dx)*big(c.dy)*D)
    expected = Float64(E^2 * eps0 / D)
    r = run_fwi(c,zeros(1,1),[a],e,d,t,s,mask; max_iter=1,
                gradient_backend=:enzyme,verbose=false)
    # The norm fits in Float64 but its square is subnormal. Allow rounding
    # in the forward field, the reverse sweep and the first trial.
    @test first(r.grad_norm_history) ≈ expected rtol=2e-14
    @test r.n_iter == 1
    @test only(r.eps_inf_est[mask]) ≈ Float64(4 + D/(2eps0)) rtol=2e-14
end

@testset "L-BFGS curvature with a subnormal squared gradient difference" begin
    # Two independent one-step shots have E_i = 4a_i/x_i. Construct the
    # dense inverse BFGS update in ordinary units, without the two-loop code.
    function shot(i)
        b = create_config(nx=7,ny=7,dx=1.,fc=1e6,npml=0,nt=1,
                          src_ix=i,src_iy=3,rx_iy=3,rx_ix_list=[i])
        FDTDConfig(7,7,1.,1.,4eps0,1,b.cpml,b.source,b.rx_ix,b.rx_iy)
    end
    c = [shot(3),shot(4)]
    e = fill(4.,7,7)
    z = zero(e)
    mask = falses(size(e))
    mask[3:4,3] .= true
    a = [1.,0.625]
    x = e[mask]
    g = .-a.^2 ./ 4
    step = -(dot(a,a)/2/dot(g,g)) .* g
    next_g = -16 .* a.^2 ./ (x .+ step).^3
    y = next_g - g
    sy = dot(step,y)
    V = I - step*y'/sy
    H = (sy/dot(y,y)) * V*V' + step*step'/sy
    expected = x + step - H*next_g

    # Scaling each pulse by 2^-267 scales y'y by 2^-1068. Both
    # displacements are unchanged. Allow rounding of the two updates.
    for scale in (1.,0x1p-267,0x1p-270)
        fit = run_fwi_multisource(c,[zeros(1,1),zeros(1,1)],[[v*scale] for v in a],
                                  e,z,z,z,mask; gradient_backend=:enzyme,max_iter=2,verbose=false)
        @test fit.n_iter == 2
        @test fit.eps_inf_est[mask] ≈ expected rtol=2e-14
    end
end

@testset "Uniform coordinate units cannot erase a representable descent step" begin
    # The sole sample is proportional to 1/eps_inf. The target is 6 and
    # the linear prediction of zero loss moves 4 to 4 + 2/3.
    c = create_config(nx=7, ny=7, nt=1, dx=.01, npml=1, fc=500e6, src_ix=3,
                      src_iy=3, rx_ix_list=[3], rx_iy=3)
    m = falses(7,7)
    m[3,3] = true
    e = fill(4.,7,7)
    z = zero(e)
    w = [.001]
    data = run_forward!(c,1.5e,z,z,z,w)
    solve(s) = run_fwi(c,data,w,e,z,z,z,m;gradient_backend=:adjoint,
                       max_iter=6,verbose=false,lower_bound=1.,upper_bound=25.,eps_scale=s)
    control = solve(1.)
    @test control.n_iter == 6
    for s in (1e-175,1e175)
        trial = solve(s)
        @test trial.loss_history == control.loss_history
        @test trial.eps_inf_est == control.eps_inf_est
    end
end

include("test_regularizer_range.jl")
