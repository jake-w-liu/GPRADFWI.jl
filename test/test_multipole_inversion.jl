using Test, GPRADFWI, LinearAlgebra, Enzyme

@testset "Multi-pole inversion and response limits" begin
    @testset "Long-relaxation response" begin
        # A zero-frequency field polarizes by exactly the static strength.
        @test discrete_debye_susceptibility([2.5], [1e5], 0.0, 1e-12) == 2.5
        # Near DC the time-discrete recurrence can also be evaluated without
        # cancellation in 256-bit arithmetic as an independent reference.
        omega, dt, tau = 3e-6, 1e-12, 1e5
        expected = setprecision(256) do
            z = cis(big(omega)*big(dt))
            c1 = (2big(tau)-big(dt)) / (2big(tau)+big(dt))
            c2 = 2big(2.5)*big(dt) / (2big(tau)+big(dt))
            ComplexF64(c2*z/(z-c1))
        end
        @test discrete_debye_susceptibility([2.5], [tau], omega, dt) ≈ expected rtol=1e-14
    end
    cfgs = [create_config(nx=22, ny=18, dx=0.01, npml=3, fc=500e6,
                          src_ix=i, src_iy=8, rx_iy=8, rx_ix_list=[7, 10, 14, 16],
                          nt=190) for i in (8,15)]
    sources = create_source.(cfgs)
    initial = fill(4.0, 22, 18)
    mask = falses(22, 18)
    mask[11:12, 9] .= true
    initial[12, 9] = 4.2
    truth = copy(initial)
    truth[11:12, 9] .= (5.5, 5.8)
    medium = MultiPoleDebyeMedium(cat(fill(1.3,22,18), fill(0.9,22,18); dims=3),
                                  cat(fill(0.12e-9,22,18), fill(0.9e-9,22,18); dims=3))
    sigma = fill(0.002, 22, 18)
    data = [run_forward_multipole!(c, truth, medium, sigma, w) for (c,w) in zip(cfgs,sources)]
    snapshots = NamedTuple[]
    lambda = 0.01
    fit = run_fwi_multipole(cfgs, data, sources, initial, medium, sigma, mask;
                            lambda, max_iter=8, callback=s -> push!(snapshots,s), verbose=false)
    function objective(x)
        eg = copy(initial)
        eg[mask] = x
        return lambda*(x[1]-x[2])^2 +
               sum(0.5 * sum(abs2, run_forward_multipole!(c, eg, medium, sigma, w) .- d)
                   for (c,w,d) in zip(cfgs,sources,data))
    end
    # Recompute the two physical components independently from forward data,
    # including both source contributions and the single edge penalty.
    x0 = initial[mask]
    reference = fd_gradient(objective, x0; h=1e-5)
    @test first(fit.grad_norm_history) ≈ norm(reference) rtol=1e-7
    @test first(fit.loss_history) ≈ objective(x0) rtol=1e-13
    @test last(fit.loss_history) ≈ objective(fit.x) rtol=1e-12
    @test fit.loss_history[end] < 0.01 * fit.loss_history[1]
    @test norm(fit.x .- truth[mask]) < 0.1 * norm(x0 .- truth[mask])
    @test all(diff(fit.loss_history) .< 0)
    @test length(snapshots) == fit.n_iter + 1
    @test snapshots[1].params == [4.0,4.2]
    @test fit.eps_inf_est[.!mask] == initial[.!mask]
    @test initial[mask] == [4.0, 4.2]
    @test_throws DimensionMismatch run_fwi_multipole(cfgs, data[1:1], sources, initial,
                                                    medium, sigma, mask)
    bad = copy.(data)
    bad[2][end] = NaN
    @test_throws ArgumentError run_fwi_multipole(cfgs, bad, sources, initial, medium, sigma, mask)
    @test_throws DomainError run_fwi_multipole(cfgs, data, sources, initial, medium, sigma,
                                               mask; lower_bound=4.1)
end

@testset "Restart all Debye poles and CPML memories" begin
    c = create_config(nx=17, ny=16, dx=.01, npml=4, fc=500e6, nt=49,
                      src_ix=4, src_iy=5, rx_iy=5, rx_ix_list=[3,4,7,9,4])
    w = zeros(c.nt)
    w[1:3] .= (0.75, 1.0, -0.4)
    eps_bg = fill(3.8, c.nx, c.ny)
    sig_bg = fill(0.004, c.nx, c.ny)
    medium = MultiPoleDebyeMedium(cat(fill(2.0,c.nx,c.ny), fill(0.8,c.nx,c.ny),
                                      fill(0.3,c.nx,c.ny); dims=3),
                                  cat(fill(.1e-9,c.nx,c.ny), fill(.7e-9,c.nx,c.ny),
                                      fill(2e-9,c.nx,c.ny); dims=3))
    mask = falses(c.nx,c.ny)
    mask[3,5] = mask[4,5] = true
    truth_e, truth_s = copy(eps_bg), copy(sig_bg)
    truth_e[mask] .+= 0.9
    truth_s[mask] .*= 1.25
    d = run_forward_multipole!(c, truth_e, medium, truth_s, w)
    for (kind,x) in ((:eps_inf,eps_bg[mask]), (:sigma,sig_bg[mask]),
                     (:both,[3.8,0.004,3.8,0.004]))
        loss(z) = forward_misfit(z,c,d,w,eps_bg,medium,sig_bg,mask,kind)
        gfd = fd_gradient(loss, x; h=2e-6)
        direct = zeros(length(x))
        Enzyme.autodiff(Enzyme.Reverse, forward_misfit, Enzyme.Active,
                        Enzyme.Duplicated(x,direct), Enzyme.Const(c), Enzyme.Const(d),
                        Enzyme.Const(w), Enzyme.Const(eps_bg), Enzyme.Const(medium),
                        Enzyme.Const(sig_bg), Enzyme.Const(mask), Enzyme.Const(kind))
        @test all(isapprox.(direct, gfd; rtol=3e-6))
        for steps in (1,11,c.nt)
            res = checkpointed_gradient(x,c,d,w,eps_bg,medium,sig_bg,mask,kind; block_size=steps)
            @test res.misfit ≈ loss(x) rtol=5e-14
            @test all(isapprox.(res.gradient, gfd; rtol=3e-6))
            @test res.gradient ≈ direct rtol=1e-11
            bytes = 8 * ((3 + 3) * c.nx * c.ny + 4c.cpml.npml * (c.nx+c.ny))
            @test res.stats.checkpoint_bytes == bytes * fld(c.nt-1,steps)
            @test res.stats.replayed_steps == steps * fld(c.nt-1,steps)
        end
    end
end

import GPRADFWI: TraceFit
@testset "A clipped trace direction can lose all its descent" begin
    # With x1 nearly at zero, projecting the unconstrained direction
    # (-2,1) leaves an ascent in x2. At x1 = 0 the second column gives
    # x2 = dot(A[:,2],b) / dot(A[:,2],A[:,2]) by ordinary least squares.
    A = [1. 1.; 0. .1]
    b = [-1.,.1]
    x,h = TraceFit.fit_traces(z -> A*z, b, [1e-8,0.], ones(2), [0.,-5.], [1.,5.])
    expected = [0.,-.99/1.01]
    @test x ≈ expected rtol=1e-7
    @test last(h) ≈ .5sum(abs2,A*expected-b) rtol=1e-12
    @test all(diff(h) .< 0)
end

@testset "Trace Jacobian and bounded amplitude fit" begin
    # Includes a one-sided conductivity derivative at zero. Compare with an
    # analytic nonlinear trace map rather than the fitted objective gradient.
    predict(x) = [x[1]^2 + 6x[2], x[1] * x[2], 5x[1] - 4x[2]]
    x = [3.0, 0.0]
    scales = [2., 0.005]
    lower, upper = [1.,0.], [8.,0.1]
    value, J = TraceFit.trace_jacobian(predict, x, scales, lower, upper)
    expected = [6.0 6.0; 0.0 3.0; 5.0 -4.0] * Diagonal(scales)
    @test J ≈ expected rtol=1e-10
    # A prediction passed by the caller replaces the evaluation at x and nothing else.
    calls = Ref(0)
    counting(z) = (calls[] += 1; predict(z))
    @test TraceFit.trace_jacobian(counting, x, scales, lower, upper; prediction=predict(x)) == (value, J)
    probes = calls[]
    TraceFit.trace_jacobian(counting, x, scales, lower, upper)
    @test calls[] == 2probes + 1
    target = [3.2, 0.032]
    # The fit passes the residuals of the start and of every accepted trial to the
    # Jacobian, so that no point is evaluated twice.
    evaluated = Vector{Float64}[]
    estimate, history = TraceFit.fit_traces(z -> (push!(evaluated, copy(z)); predict(z)), predict(target), x,
                                            scales, lower, upper)
    @test allunique(evaluated)
    @test estimate ≈ target rtol=1e-7
    @test last(history) < 1e-15
    @test all(diff(history) .< 0)
    @test_throws DimensionMismatch TraceFit.fit_traces(predict, [0.0], x, scales, lower, upper; max_iter=0)
    @test_throws ArgumentError TraceFit.fit_traces(predict, predict(x), x, [-1., 1.], lower, upper; max_iter=0)
end

@testset "Reusable trace buffers, finite probe spacing and trace units" begin
    buffer=zeros(2)
    function response(x)
        buffer[1],buffer[2]=x[1],2x[1]
        return buffer
    end
    for z in (0.,1.,2.)
        value,J=TraceFit.trace_jacobian(response,[z],[1.],[0.],[2.])
        @test value==[z,2z]
        @test J[:,1] ≈ [1.,2.] rtol=2e-12
    end
    integer_fit,_=TraceFit.fit_traces(response,response([1.5]),[1],[1.],[0.],[2.])
    @test only(integer_fit) ≈ 1.5 rtol=1e-12
    _,narrow=TraceFit.trace_jacobian(x->[x[1]-1],[1.],[1.],[1.],[nextfloat(1.)])
    @test only(narrow)==1.0
    for a in (1e-162,1.0,1e154)
        x,h=TraceFit.fit_traces(p->[a*p[1]],[1.5*a],[1.],[1.],[0.],[2.])
        @test only(x) ≈ 1.5 rtol=5e-12
        @test all(isfinite,h)
        @test first(h) ≈ Float64(big(1.5a-a)^2/2) rtol=5eps()
    end
end

@testset "A fixed physical parameter has no feasible trace derivative" begin
    calls = Ref(0)
    function predict(x)
        @assert x[1] == 2.0
        calls[] += 1
        return [x[1] + 3x[2], x[1] - x[2]]
    end
    x, lower, upper = [2.,1.], [2.,0.], [2.,4.]
    base, J = TraceFit.trace_jacobian(predict,x,ones(2),lower,upper)
    @test calls[] == 3
    @test base == [5.,1.]
    @test J ≈ [0. 3.; 0. -1.] rtol=2e-12
    fit, history = TraceFit.fit_traces(predict,[11.,-1.],x,ones(2),lower,upper)
    @test fit ≈ [2.,3.] rtol=1e-11
    @test last(history) < 1e-19
    calls[] = 0
    fixed, loss = TraceFit.fit_traces(predict,zeros(2),x,ones(2),x,x)
    @test fixed == x && calls[] == 1
    @test loss ≈ [13.] rtol=2eps()
    @test_throws ArgumentError TraceFit.trace_jacobian(predict,x,ones(2),[3.,0.],upper)
end

@testset "Trace fits preserve one-count residuals" begin
    for (a,b) in ((2.0^54,Int64(2)^54+1), (2.0^64,typemax(UInt64)))
        _, history = TraceFit.fit_traces(x->[a],[b],[1.],[1.],[0.],[2.];max_iter=0)
        @test history == [.5]
    end
end

@testset "Bounded trace fits reuse the probe and factorization storage" begin
    # Disjoint channels give an identity Gram matrix up to a common factor.
    # Every call to the predictor returns the same storage.
    sample = zeros(16384)
    function predict(x)
        for j in eachindex(x)
            sample[j:4:end] .= x[j]
        end
        return sample
    end
    data = copy(predict([-1.,2.,-3.,4.]))
    fit() = TraceFit.fit_traces(predict, data, zeros(4), ones(4), [0.,-5.,0.,-5.],
                               fill(5.,4); max_iter=1, ridge=0.01)
    x, loss = fit()
    @test x ≈ [0.,2.,0.,4.] ./ (1 + 0.01^2) rtol=1e-10  # finite-difference Jacobian
    # Each channel has one residual repeated equally often. Sum four squares
    # in high precision so the reference is independent of the BLAS reduction.
    repeats = length(sample) ÷ length(x)
    reference_loss = repeats * sum(abs2, BigFloat.(x) .- data[1:length(x)]) / 2
    # Allow Float64 rounding along a full-length sum and the final norm square.
    @test last(loss) ≈ reference_loss rtol=(length(sample) + 4)*eps()
    # Four Jacobian columns, the trace snapshots, and room for LAPACK work.
    # A full residual for each of the eight probes alone exceeds the spare room.
    @test (@allocated fit()) < 10sizeof(sample)
end
