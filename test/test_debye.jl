@testset verbose = true "Debye Coefficients" begin

    init_debye = GPRADFWI.init_debye_coeffs

    # ── Category A: Hand-computed coefficients ────────────────────────────

    @testset "Single dispersive cell — hand computation" begin
        # Setup: one cell, known parameters
        ei = 4.0      # ε∞
        de = 4.0      # Δε
        ta = 0.3e-9   # τ = 0.3 ns
        sg = 0.005    # σ = 5 mS/m
        dt = 11.68e-12 # dt ≈ 11.68 ps

        eps_inf = fill(ei, 1, 1)
        deps = fill(de, 1, 1)
        tau = fill(ta, 1, 1)
        sigma = fill(sg, 1, 1)

        dc = init_debye(eps_inf, deps, tau, sigma, dt, 1, 1)

        # Hand calculation:
        # denom_p = 2τ + dt = 2×0.3e-9 + 11.68e-12 = 6.1168e-10
        denom_p = 2.0 * ta + dt
        c1_expected = (2.0 * ta - dt) / denom_p
        c2_expected = 2.0 * GPRADFWI.eps0 * de * dt / denom_p

        # atol=1e-15: direct Float64 arithmetic, no iteration
        @test isapprox(dc.c1[1, 1], c1_expected; atol=1e-15)
        @test isapprox(dc.c2[1, 1], c2_expected; atol=1e-15)

        # Combined E-field coefficients:
        # D = ε₀·ε∞ + c2 + σ·dt/2
        D = GPRADFWI.eps0 * ei + c2_expected + sg * dt / 2.0
        ca_expected = (GPRADFWI.eps0 * ei - sg * dt / 2.0) / D
        cb_expected = dt / D
        cp_expected = (1.0 - c1_expected) / D

        @test isapprox(dc.ca[1, 1], ca_expected; atol=1e-15)
        @test isapprox(dc.cb[1, 1], cb_expected; atol=1e-15)
        @test isapprox(dc.cp[1, 1], cp_expected; atol=1e-15)
    end

    @testset "Non-dispersive cell — hand computation" begin
        # When Δε=0 and τ=0, should recover standard lossy dielectric update
        ei = 4.0
        sg = 0.005
        dt = 11.68e-12

        eps_inf = fill(ei, 1, 1)
        deps = fill(0.0, 1, 1)
        tau = fill(0.0, 1, 1)
        sigma = fill(sg, 1, 1)

        dc = init_debye(eps_inf, deps, tau, sigma, dt, 1, 1)

        # Non-dispersive: c1=0, c2=0, cp=0
        @test dc.c1[1, 1] == 0.0  # exact zero for non-dispersive
        @test dc.c2[1, 1] == 0.0
        @test dc.cp[1, 1] == 0.0

        # ca = (ε₀ε∞ - σdt/2) / (ε₀ε∞ + σdt/2)
        D = GPRADFWI.eps0 * ei + sg * dt / 2.0
        ca_expected = (GPRADFWI.eps0 * ei - sg * dt / 2.0) / D
        cb_expected = dt / D

        @test isapprox(dc.ca[1, 1], ca_expected; atol=1e-15)
        @test isapprox(dc.cb[1, 1], cb_expected; atol=1e-15)
    end

    # ── Category B: Mathematical properties ───────────────────────────────

    @testset "Coefficient bounds — physical constraints" begin
        Random.seed!(201)
        dt = 11.68e-12

        for _ in 1:10
            # Random physically plausible Debye parameters
            ei = 1.0 + rand() * 20.0          # ε∞ ∈ [1, 21]
            de = rand() * 15.0                 # Δε ∈ [0, 15]
            ta = (0.01 + rand() * 10.0) * 1e-9 # τ ∈ [0.01, 10.01] ns
            sg = rand() * 0.1                  # σ ∈ [0, 0.1] S/m

            eps_inf = fill(ei, 1, 1)
            deps = fill(de, 1, 1)
            tau = fill(ta, 1, 1)
            sigma = fill(sg, 1, 1)

            dc = init_debye(eps_inf, deps, tau, sigma, dt, 1, 1)

            # c1 ∈ (-1, 1): exponential decay factor for polarization
            # c1 = (2τ-dt)/(2τ+dt). Since τ > 0 and dt > 0: -1 < c1 < 1
            @test -1.0 < dc.c1[1, 1] < 1.0  # stability bound for ADE

            # c2 ≥ 0: coupling from E to P (non-negative for physical media)
            @test dc.c2[1, 1] >= 0.0  # Δε ≥ 0 ensures non-negative coupling

            # ca ∈ (0, 1]: dissipation means ca < 1, but ca > 0 for stable update
            @test 0.0 < dc.ca[1, 1] <= 1.0  # must be positive and ≤ 1

            # cb > 0: time step contribution must be positive
            @test dc.cb[1, 1] > 0.0

            # cp ≥ 0: polarization feedback
            @test dc.cp[1, 1] >= 0.0  # (1-c1) ≥ 0 since c1 < 1
        end
    end

    @testset "Lossless non-dispersive reduces to vacuum update" begin
        # ε∞=1, σ=0, Δε=0 → ca=1, cb=dt/(ε₀), cp=0
        dt = 1e-11
        eps_inf = fill(1.0, 1, 1)
        deps = fill(0.0, 1, 1)
        tau = fill(0.0, 1, 1)
        sigma = fill(0.0, 1, 1)

        dc = init_debye(eps_inf, deps, tau, sigma, dt, 1, 1)

        @test isapprox(dc.ca[1, 1], 1.0; atol=1e-15)  # no loss → ca = 1 exactly
        @test isapprox(dc.cb[1, 1], dt / GPRADFWI.eps0; rtol=1e-14)  # cb = dt/ε₀
        @test dc.cp[1, 1] == 0.0  # no dispersion
    end

    # ── Category D: Edge cases ────────────────────────────────────────────

    @testset "Very large permittivity" begin
        # ε∞ = 80 (water): should not overflow or produce NaN
        dt = 1e-11
        eps_inf = fill(80.0, 1, 1)
        deps = fill(5.0, 1, 1)
        tau = fill(8.0e-12, 1, 1)
        sigma = fill(0.01, 1, 1)

        dc = init_debye(eps_inf, deps, tau, sigma, dt, 1, 1)

        @test isfinite(dc.ca[1, 1])  # must not overflow
        @test isfinite(dc.cb[1, 1])
        @test isfinite(dc.cp[1, 1])
        @test isfinite(dc.c1[1, 1])
        @test isfinite(dc.c2[1, 1])
    end

    # ── Category E: Error handling ────────────────────────────────────────

    @testset "Input validation" begin
        dt = 1e-11
        @test_throws DimensionMismatch init_debye(
            fill(1.0, 3, 3), fill(0.0, 2, 3), fill(0.0, 3, 3), fill(0.0, 3, 3),
            dt, 3, 3
        )
        @test_throws ArgumentError init_debye(
            fill(1.0, 2, 2), fill(0.0, 2, 2), fill(0.0, 2, 2), fill(0.0, 2, 2),
            -1e-11, 2, 2
        )
        @test_throws ArgumentError init_debye(
            fill(1.0, 2, 2), fill(0.0, 2, 2), fill(0.0, 2, 2), fill(0.0, 2, 2),
            Inf, 2, 2
        )
    end

    # ── Category C: Static permittivity limit ─────────────────────────────

    @testset "DC limit: Δε contributes to static permittivity" begin
        # At ω→0: ε(0) = ε∞ + Δε = εs
        # The Debye ADE at DC (steady state, ∂P/∂t=0): P = ε₀·Δε·E
        # So total D = ε₀·ε∞·E + P = ε₀·(ε∞+Δε)·E = ε₀·εs·E
        # After many time steps with constant E, P should converge to ε₀·Δε·E
        ei = 4.0
        de = 4.0  # εs = 8
        ta = 0.3e-9
        dt = 11.68e-12

        dc = GPRADFWI.init_debye_coeffs(fill(ei, 1, 1), fill(de, 1, 1),
                                          fill(ta, 1, 1), fill(0.0, 1, 1), dt, 1, 1)

        # Iterate ADE with constant E=1.0 until P converges
        P = 0.0
        E = 1.0
        for _ in 1:100_000  # many iterations >> τ/dt ≈ 26
            P = dc.c1[1, 1] * P + dc.c2[1, 1] * E
        end
        P_expected = GPRADFWI.eps0 * de * E  # steady-state: P = ε₀·Δε·E

        # rtol=1e-6: iterative convergence, limited by (c1)^N residual
        # c1 ≈ 0.981, after 100k iters residual ≈ c1^100000 ≈ 10^{-830} → effectively exact
        @test isapprox(P, P_expected; rtol=1e-12)
    end
end

@testset "Instantaneous Debye limit and invalid material values" begin
    dt = 1e-12
    eps_inf = fill(4.0, 1, 1)
    deps = fill(2.0, 1, 1)
    tau = zeros(1, 1)
    sigma = zeros(1, 1)
    coeffs = GPRADFWI.init_debye_coeffs(eps_inf, deps, tau, sigma, dt, 1, 1)
    @test coeffs.c1[1, 1] == 0.0
    @test coeffs.c2[1, 1] == 0.0
    @test coeffs.ca[1, 1] ≈ 1.0
    @test coeffs.cb[1, 1] ≈ dt / (GPRADFWI.eps0 * 6.0)

    slow = GPRADFWI.init_debye_coeffs(eps_inf,deps,fill(1e5,1,1),sigma,dt,1,1)
    # Evaluate the implicit constitutive coefficient before rounding to Float64.
    expected = setprecision(128) do
        d, t, e = BigFloat(dt), BigFloat(1e5), BigFloat(eps0)
        r = d / (t+d/2)
        Float64(r / (4e + 2e*r))
    end
    @test slow.cp[1] ≈ expected rtol=3eps(Float64)

    @test_throws DomainError GPRADFWI.init_debye_coeffs(
        eps_inf, deps, fill(-1e-9, 1, 1), sigma, dt, 1, 1)
    @test_throws DomainError GPRADFWI.init_debye_coeffs(
        eps_inf, deps, tau, fill(-1e-3, 1, 1), dt, 1, 1)
    @test_throws DomainError GPRADFWI.init_debye_coeffs(
        eps_inf, fill(-1.0, 1, 1), tau, sigma, dt, 1, 1)
end

@testset "Resolved Debye poles across Float64 scales" begin
    # Evaluate the trapezoidal ADE and Ampere balance before rounding each
    # returned coefficient. The one-pole formulations represent the same cell.
    for (h, t, d) in ((1e-10, 1e-10, 1e-305),  # tiny drive numerator
                      (1e20, 1e20, 1e305),     # overflowing drive numerator
                      (1e-30, 1e300, 1e300),   # relaxation below Float64 range
                      (nextfloat(0.0), nextfloat(0.0), 1.0),
                      (floatmax(), floatmax(), floatmax())) # overflowing time sum
        expected = setprecision(256) do
            H, T, D, F = BigFloat.((h, t, d, eps0))
            rate = 2H/(2T+H)
            drive = F * D * rate
            total = 4F + drive
            Float64.(((2T-H)/(2T+H), drive, 4F/total, H/total, rate/total))
        end
        e, de, ta, s = fill(4.0,1,1), fill(d,1,1), fill(t,1,1), zeros(1,1)
        medium = MultiPoleDebyeMedium(reshape(de,1,1,1),reshape(ta,1,1,1))
        for dc in (GPRADFWI.init_debye_coeffs(e,de,ta,s,h,1,1),
                   init_multipole_coeffs(e,medium,s,h,1,1))
            for (k, reference) in zip((:c1,:c2,:ca,:cb,:cp), expected)
                # A few rounded products or divisions, or one subnormal ULP.
                @test only(getproperty(dc,k)) ≈ reference rtol=4eps() atol=nextfloat(0.0)
            end
        end
    end

    # The drive is subnormal, but its derivative with respect to the strength
    # is a normal number. Differentiate the same constructor as the shot.
    dt = 1e-10
    c2(x) = only(GPRADFWI.init_debye_coeffs(ones(1,1),reshape(x,1,1),fill(dt,1,1),
                                            zeros(1,1),dt,1,1).c2)
    @test only(ad_gradient(c2,[1e-305])) ≈ 2eps0/3 rtol=4eps()

    for (h,t) in ((1e-20,1.0), (1e-10,1e5), (1e-12,1e-4))
        c1(x) = only(GPRADFWI.init_debye_coeffs(ones(1,1),ones(1,1),reshape(x,1,1),
                                                zeros(1,1),h,1,1).c1)
        expected = Float64(BigFloat(h)/(BigFloat(t)+BigFloat(h)/2)^2)
        @test only(ad_gradient(c1,[t])) ≈ expected rtol=4eps()
    end
end

@testset "Electric coefficients with a wide or subnormal material balance" begin
    for (h, ei, sg, strengths, times) in (
            (2.0, 4.0, floatmax(), [0.0], [0.0]),
            (4.0, 4.0, floatmax(), [2.0], [4.0]),
            (4.0, 4.0, floatmax(), [2.0, 0.0, 0.0], [1.0, 0.0, 0.1]),
            (1e-303, 3e-310, 1e-17, [1e-290], [2e-277]),
            (1e-303, 3e-310, 1e-17, [1e-290, 4e-311], [2e-277, 1e-303]),
            (1e-11, floatmax(), 0.0, [floatmax()], [0.0]))
        expected = setprecision(256) do
            H, E, S, F = BigFloat.((h, ei, sg, eps0))
            D, T = BigFloat.(strengths), BigFloat.(times)
            function rate(d,t)
                (iszero(d) || iszero(t)) && return zero(H)
                H <= t && return 2H/(2t+H)
                left, keep = H, one(H)
                while left > 0
                    step = min(left,t)
                    keep *= (2t-step)/(2t+step)
                    left -= step
                end
                return 1-keep
            end
            rates = map(rate,D,T)
            dielectric = F * (E + sum((iszero(t) ? d : zero(H)) for (d,t) in zip(D,T)))
            loss = S*H/2
            total = dielectric + F*sum(D .* rates) + loss
            Float64((dielectric-loss)/total), Float64(H/total), Float64.(rates ./ total)
        end
        e, s = fill(ei,1,1), fill(sg,1,1)
        sets = if length(strengths) == 1
            (GPRADFWI.init_debye_coeffs(e,fill(only(strengths),1,1),fill(only(times),1,1),s,h,1,1),)
        else
            ()
        end
        if all(p -> iszero(strengths[p]) || times[p] > 0, eachindex(times))
            medium = MultiPoleDebyeMedium(reshape(strengths,1,1,:),reshape(times,1,1,:))
            sets = (sets..., init_multipole_coeffs(e,medium,s,h,1,1))
        end
        for dc in sets
            @test only(dc.ca) ≈ expected[1] rtol=5eps()
            @test only(dc.cb) ≈ expected[2] rtol=5eps() atol=nextfloat(0.0)
            for (cp, ref) in zip(dc.cp, expected[3])
                @test cp ≈ ref rtol=5eps() atol=nextfloat(0.0)
            end
        end
    end
    @test_throws ArgumentError MultiPoleDebyeMedium(fill(1.0,1,1,1),zeros(1,1,1))
    invalid = MultiPoleDebyeMedium(ones(1,1,1),ones(1,1,1))
    invalid.tau[1] = 0.0
    @test_throws DomainError init_multipole_coeffs(ones(1,1),invalid,fill(floatmax(),1,1),4.0,1,1)

    # Differentiate ca at a cell whose two dimensional terms are subnormal.
    h, e, s = 1e-303, 3e-310, 1e-17
    ca(x) = only(GPRADFWI.init_debye_coeffs(fill(e,1,1),zeros(1,1),zeros(1,1),
                                            reshape(x,1,1),h,1,1).ca)
    expected = setprecision(256) do
        dielectric = BigFloat(eps0) * BigFloat(e)
        H = BigFloat(h)
        Float64(-H * dielectric/(dielectric + BigFloat(s)*H/2)^2)
    end
    @test only(ad_gradient(ca,[s])) ≈ expected rtol=5eps()
end

@testset "Debye time derivatives at extreme absolute time scales" begin
    d = 2.0
    for (h,t) in ((1e-320,1e-310), (1e-200,1e-190), (1e-160,1e-160),
                  (1e180,1e180), (2.7e-200,1e-200), (2.7e200,1e200))
        expected = setprecision(256) do
            H,T = BigFloat.((h,t))
            if H <= T
                slope = H/(T+H/2)^2
            else
                # Inside a fixed substep-count interval only the trapezoidal
                # remainder depends on the ratio h/t.
                full = floor(Int,H/T)
                fraction = H/T-full
                slope = (one(T)/3)^full * 4H/((2+fraction)*T)^2
            end
            Float64(slope), Float64(-BigFloat(eps0)*d*slope)
        end
        e, s = ones(1,1), zeros(1,1)
        single(x) = GPRADFWI.init_debye_coeffs(e,fill(d,1,1),reshape(x,1,1),s,h,1,1)
        multi(x) = init_multipole_coeffs(e,MultiPoleDebyeMedium(fill(d,1,1,1),reshape(x,1,1,1)),s,h,1,1)
        for init in (single,multi), (key,slope) in zip((:c1,:c2),expected)
            g = ad_gradient(x -> only(getproperty(init(x),key)),[t])
            @test only(g) ≈ slope rtol=8eps()
        end
    end
end
