using Test
using GPRADFWI
using Enzyme
using LinearAlgebra

const MP = GPRADFWI

@testset verbose = true "Multi-pole Debye FDTD" begin
    function multipole_test_config(; nx=30, ny=24, nt=100)
        return create_config(
            nx=nx, ny=ny, dx=0.01, fc=300e6, npml=4,
            src_ix=nx ÷ 2, src_iy=ny ÷ 2,
            rx_iy=ny ÷ 2,
            rx_ix_list=[nx ÷ 2 - 5, nx ÷ 2 + 5],
            nt=nt,
        )
    end

    @testset "one-pole trace equivalence" begin
        config = multipole_test_config(nt=300)
        nx, ny = config.nx, config.ny
        eps_inf = fill(4.0, nx, ny)
        deps = fill(4.0, nx, ny)
        tau = fill(0.3e-9, nx, ny)
        sigma = fill(0.005, nx, ny)
        source = create_source(config)

        reference = run_forward!(config, eps_inf, deps, tau, sigma, source)
        medium = MP.MultiPoleDebyeMedium(reshape(copy(deps), nx, ny, 1),
                                         reshape(copy(tau), nx, ny, 1))
        candidate = MP.run_forward_multipole!(config, eps_inf, medium, sigma, source)

        @test isapprox(candidate, reference; rtol=1e-12, atol=1e-12)
    end

    @testset "zero-strength second pole equivalence" begin
        config = multipole_test_config(nt=300)
        nx, ny = config.nx, config.ny
        eps_inf = fill(4.0, nx, ny)
        sigma = fill(0.005, nx, ny)
        source = create_source(config)

        deps_one = fill(4.0, nx, ny, 1)
        tau_one = fill(0.3e-9, nx, ny, 1)
        one_pole = MP.MultiPoleDebyeMedium(deps_one, tau_one)

        deps_two = cat(deps_one, zeros(nx, ny, 1); dims=3)
        tau_two = cat(tau_one, fill(1.2e-9, nx, ny, 1); dims=3)
        two_pole = MP.MultiPoleDebyeMedium(deps_two, tau_two)

        trace_one = MP.run_forward_multipole!(config, eps_inf, one_pole, sigma, source)
        trace_two = MP.run_forward_multipole!(config, eps_inf, two_pole, sigma, source)
        @test trace_two == trace_one
    end

    @testset "Susceptibility uses the unrounded phase of the supplied samples" begin
        # The Float32 pair is just below Nyquist. The Int8 product wraps to -128.
        for (omega,dt) in ((Float32(296376664064),Float32(1.06e-11)), (Int8(64),Int8(2)))
            tau = 3.2 * Float64(dt)
            a = (big(tau) - big(dt)/2) / (big(tau) + big(dt)/2)
            z = cis(BigFloat(omega)*BigFloat(dt))
            expected = ComplexF64(2 * (1-a) * z / (z-a))
            actual = discrete_debye_susceptibility([2.0], [tau], omega, dt)
            @test actual ≈ expected rtol=8eps() # complex arithmetic and rounded coefficients
            @test imag(actual) < 0
        end
    end

    @testset "Exact phases retain the side of Nyquist and whole radians" begin
        # The rational product lies just below pi. The large integer product
        # changes by several radians if rounded before argument reduction.
        for (omega,dt) in ((10_000_000_000,122925461//391283895000000000),
                           (2^53+1,3), (2^53+1,3.), (3.,2^53+1))
            tau = 2.0 * Float64(dt)
            h = BigFloat(dt)
            a = (big(tau)-h/2)/(big(tau)+h/2)
            z = cis(BigFloat(omega)*h)
            expected = ComplexF64(2*(1-a)*z/(z-a))
            actual = discrete_debye_susceptibility([2.], [tau], omega, dt)
            @test actual ≈ expected rtol=8eps() # rounded ADE coefficients and complex division
            @test imag(actual) < 0
        end
    end

    @testset "Wide phase products before argument reduction" begin
        for (omega,dt) in ((big(2)^320+1,3), (2.0^53+2.,3.1), (2.0^53+2.,3.), (1e250,4e100))
            tau = 2 * Float64(dt)
            expected = setprecision(BigFloat, 2048) do
                h = BigFloat(dt)
                a = (big(tau)-h/2)/(big(tau)+h/2)
                z = cis(BigFloat(omega)*h)
                ComplexF64(2*(1-a)*z/(z-a))
            end
            actual = setprecision(BigFloat, 32) do
                discrete_debye_susceptibility([2.], [tau], omega, dt)
            end
            @test actual ≈ expected rtol=8eps() # rounding in the recurrence and division
        end
    end

    @testset "A wide step can outlast even the largest Float64 pole" begin
        # After more than 679 full substeps the Float64 retention is zero,
        # so the response is the static increment at every frequency.
        for omega in (0.,1.)
            @test discrete_debye_susceptibility([2.0],[1e308],omega,big"1e500") == 2
        end
    end

    @testset "Susceptibility with extreme relaxation and phase scales" begin
        for (d,t,w,h) in ((1e300,1e300,1.0,1e-30), (2.0,1e100,1e-100,1e-250),
                          (1.0,floatmax(),1e-300,floatmax()), (1e300,6e-251,1e-100,1e-250))
            expected = setprecision(512) do
                D,T,W,H = BigFloat.((d,t,w,h))
                if H <= T
                    rate = 2H/(2T+H)
                else
                    left, keep = H, one(H)
                    while left > 0
                        step = min(left,T)
                        keep *= (2T-step)/(2T+step)
                        left -= step
                    end
                    rate = 1-keep
                end
                ComplexF64(D*rate/(rate-(1-rate)*expm1(-im*W*H)))
            end
            actual = discrete_debye_susceptibility([d],[t],w,h)
            @test real(actual) ≈ real(expected) rtol=5eps()
            @test imag(actual) ≈ imag(expected) rtol=5eps()
        end
    end

    @testset "Small phase and retention preserve the loss component" begin
        # The exact product of the retention and the phase is below binary64
        # range. Multiplication by the pole strength restores a normal loss.
        for (d,w,h) in ((1e300,1e-252,200), (1e250,1e-260,160))
            a = (BigFloat(1)/3)^h
            z = cis(BigFloat(w)*h)
            expected = ComplexF64(d*(1-a)/(1-a*conj(z)))
            actual = discrete_debye_susceptibility([d],[1.0],w,Float64(h))
            @test imag(expected) < -floatmin(Float64)
            # Raising a rounded 1/3 to power h can accumulate h roundoff errors.
            @test imag(actual) ≈ imag(expected) rtol=(h+8)*eps()
        end
    end

    @testset "two-pole constitutive frequency oracle" begin
        deps = [2.5, 1.5]
        tau = [0.15e-9, 1.2e-9]
        dt = 0.1e-12
        frequencies = [50e6, 100e6, 250e6, 500e6, 1e9, 2e9]

        for frequency in frequencies
            omega = 2.0 * pi * frequency
            analytic = sum(deps[p] / (1.0 + im * omega * tau[p]) for p in eachindex(deps))
            discrete = MP.discrete_debye_susceptibility(deps, tau, omega, dt)
            relative_error = abs(discrete - analytic) / abs(analytic)
            @test relative_error < 2e-3
        end
    end

    @testset "Multiple pole drives need only the returned coefficient maps" begin
        nx, ny = 64, 52
        d = zeros(nx,ny,3)
        d[:,:,1] .= 1.2
        d[2:2:end,:,3] .= 0.7
        m = MultiPoleDebyeMedium(d,fill(3e-10,size(d)))
        e, s = fill(4.0,nx,ny), fill(0.005,nx,ny)
        coeffs() = init_multipole_coeffs(e,m,s,1e-11,nx,ny)
        dc = coeffs()
        for i in (1,2)
            b = sum(d[i,1,:]) * eps0 / 30.5
            expected = (4eps0-2.5e-14)/(4eps0+b+2.5e-14)
            @test dc.ca[i,1] ≈ expected rtol=4eps()  # rounded pole sum
        end
        # Calibrate the five result allocations on this allocator. Leave
        # room for headers and bookkeeping, less than half another map.
        allocate() = map(similar, (dc.ca,dc.cb,dc.c1,dc.c2,dc.cp))
        allocate()
        @test (@allocated coeffs()) < (@allocated allocate()) + sizeof(e)÷2
    end

    @testset "two-pole full FDTD remains finite" begin
        config = multipole_test_config(nt=300)
        nx, ny = config.nx, config.ny
        eps_inf = fill(4.0, nx, ny)
        sigma = fill(0.005, nx, ny)
        deps = Array{Float64,3}(undef, nx, ny, 2)
        tau = Array{Float64,3}(undef, nx, ny, 2)
        deps[:, :, 1] .= 2.5
        deps[:, :, 2] .= 1.5
        tau[:, :, 1] .= 0.15e-9
        tau[:, :, 2] .= 1.2e-9
        medium = MP.MultiPoleDebyeMedium(deps, tau)

        trace = MP.run_forward_multipole!(config, eps_inf, medium, sigma, create_source(config))
        @test all(isfinite, trace)
        @test maximum(abs, trace) > 0.0
    end

    @testset "multipole input contracts fail closed" begin
        config = multipole_test_config(nx=20, ny=18, nt=4)
        nx, ny = config.nx, config.ny
        eps_inf = fill(4.0, nx, ny)
        sigma = zeros(nx, ny)
        medium = MP.MultiPoleDebyeMedium(fill(1.0, nx, ny, 1),
                                          fill(1e-9, nx, ny, 1))
        source = zeros(config.nt)
        observed = zeros(config.nt, length(config.rx_ix))
        mask = falses(nx, ny)
        mask[nx ÷ 2, ny ÷ 2] = true

        @test_throws DimensionMismatch MP.multipole_forward_misfit_eps(
            [4.0, 5.0], config, observed, source, eps_inf, medium, sigma, mask)
        @test_throws DimensionMismatch MP.multipole_forward_misfit_eps(
            [4.0], config, observed[1:end-1, :], source,
            eps_inf, medium, sigma, mask)
        @test_throws DimensionMismatch MP.multipole_forward_misfit_eps(
            [4.0], config, observed, source, eps_inf, medium, sigma,
            falses(nx - 1, ny))

        boundary_mask = falses(nx, ny)
        boundary_mask[1, ny ÷ 2] = true
        @test_throws ArgumentError MP.multipole_forward_misfit_eps(
            [4.0], config, observed, source, eps_inf, medium, sigma,
            boundary_mask)

        interior_cpml_mask = falses(nx, ny)
        interior_cpml_mask[2, 2] = true
        # The outermost E boundary is inert, but the adjacent CPML node is
        # updated and therefore remains a valid parameter location.
        @test MP.multipole_forward_misfit_eps(
            [4.0], config, observed, source, eps_inf, medium, sigma,
            interior_cpml_mask) == 0.0
        @test_throws DimensionMismatch MP.run_forward_multipole!(
            config, eps_inf, medium, sigma, zeros(config.nt + 1))

        invalid_eps = copy(eps_inf)
        invalid_eps[1, 1] = NaN
        @test_throws DomainError MP.run_forward_multipole!(
            config, invalid_eps, medium, sigma, source)
        invalid_sigma = copy(sigma)
        invalid_sigma[1, 1] = -1.0
        @test_throws DomainError MP.run_forward_multipole!(
            config, eps_inf, medium, invalid_sigma, source)

        medium.tau[1, 1, 1] = 0.0
        @test_throws DomainError MP.run_forward_multipole!(
            config, eps_inf, medium, sigma, source)
        @test_throws ArgumentError MP.discrete_debye_susceptibility(
            [0.0], [NaN], 1.0, 1e-12)

        stable_medium = MP.MultiPoleDebyeMedium(fill(1.0, nx, ny, 1),
                                                 fill(1e-9, nx, ny, 1))
        # Multi-pole propagation also uses eps_inf for its high-frequency CFL;
        # eps_inf=0.25 requires half the configured vacuum-CFL time step.
        @test_throws DomainError MP.run_forward_multipole!(
            config, fill(0.25, nx, ny), stable_medium, sigma, source)
    end

    @testset "Enzyme directional derivative matches central FD" begin
        config = multipole_test_config(nx=24, ny=20, nt=240)
        nx, ny = config.nx, config.ny
        eps_bg = fill(4.0, nx, ny)
        eps_true = copy(eps_bg)
        sigma = fill(0.005, nx, ny)
        deps = Array{Float64,3}(undef, nx, ny, 2)
        tau = Array{Float64,3}(undef, nx, ny, 2)
        deps[:, :, 1] .= 2.5
        deps[:, :, 2] .= 1.5
        tau[:, :, 1] .= 0.15e-9
        tau[:, :, 2] .= 1.2e-9
        medium = MP.MultiPoleDebyeMedium(deps, tau)

        cx, cy = nx ÷ 2, ny ÷ 2
        mask = falses(nx, ny)
        for j in cy-1:cy+1, i in cx-1:cx+1
            mask[i, j] = true
            eps_true[i, j] = 5.0
        end

        source = create_source(config)
        observed = MP.run_forward_multipole!(config, eps_true, medium, sigma, source)
        x0 = fill(4.0, count(mask))
        direction = [isodd(k) ? 1.0 : -1.0 for k in eachindex(x0)]

        gradient = zeros(length(x0))
        Enzyme.autodiff(
            Enzyme.Reverse,
            MP.multipole_forward_misfit_eps,
            Enzyme.Active,
            Enzyme.Duplicated(x0, gradient),
            Enzyme.Const(config),
            Enzyme.Const(observed),
            Enzyme.Const(source),
            Enzyme.Const(eps_bg),
            Enzyme.Const(medium),
            Enzyme.Const(sigma),
            Enzyme.Const(mask),
        )

        h = 3e-5
        f_plus = MP.multipole_forward_misfit_eps(
            x0 .+ h .* direction, config, observed, source, eps_bg, medium, sigma, mask)
        f_minus = MP.multipole_forward_misfit_eps(
            x0 .- h .* direction, config, observed, source, eps_bg, medium, sigma, mask)
        fd_directional = (f_plus - f_minus) / (2.0 * h)
        ad_directional = dot(gradient, direction)
        relative_error = abs(ad_directional - fd_directional) /
                         max(abs(ad_directional), abs(fd_directional), 1e-20)
        @test relative_error < 2e-4
    end
end

@testset "Multipole forward reports an invalid eps_inf as such" begin
    c = create_config(nx=12, ny=10, dx=0.01, fc=300e6, npml=2, src_ix=6, src_iy=5,
                      rx_iy=5, rx_ix_list=[4], nt=20)
    medium = GPRADFWI.MultiPoleDebyeMedium(fill(1.0, 12, 10, 2), fill(0.5e-9, 12, 10, 2))
    sigma = fill(0.001, 12, 10)
    w = create_source(c)
    for bad in (NaN, -2.0, 0.0)
        eps_inf = fill(4.0, 12, 10)
        eps_inf[6, 5] = bad
        err = try
            GPRADFWI.run_forward_multipole!(c, eps_inf, medium, sigma, w)
            nothing
        catch e
            e
        end
        @test err isa DomainError && occursin("eps_inf must be finite and positive", err.msg)
    end
end
