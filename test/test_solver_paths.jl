@testset "Multi-shot objective and physical optimizer coordinates" begin
    c = create_config(nx=17,ny=15,dx=0.01,fc=800e6,npml=3,src_ix=6,src_iy=7,
                      rx_iy=7,rx_ix_list=[6,9,12],nt=68)
    c2 = create_config(nx=17,ny=15,dx=0.01,fc=600e6,npml=3,src_ix=10,src_iy=6,
                       rx_iy=6,rx_ix_list=[5,8,13],nt=79)
    configs = [c,c2]
    w = create_source.(configs)
    e = fill(4.,c.nx,c.ny)
    s,d,t = fill(.004,size(e)), fill(1.2,size(e)), fill(.35e-9,size(e))
    mask = falses(size(e))
    mask[6,7] = mask[9,7] = true
    truth = copy(e)
    truth[mask] .= [4.8,5.4]
    obs = [run_forward!(cfg,truth,d,t,s,wave) for (cfg,wave) in zip(configs,w)]
    args = (configs,obs,w,e,d,t,s,mask)
    objective(x) = sum(forward_misfit(x,cfg,data,wave,e,d,t,s,mask,:eps_inf)
                       for (cfg,data,wave) in zip(configs,obs,w))
    ref_g = fd_gradient(objective,e[mask])
    for method in (:finite_difference,:enzyme,:checkpointed,:adjoint)
        fit = run_fwi_multisource(args...; max_iter=2,gradient_backend=method,verbose=false)
        @test fit.n_iter == 2
        @test first(fit.grad_norm_history) ≈ norm(ref_g) rtol=1e-8
        @test last(fit.loss_history) ≈ objective(fit.eps_inf_est[mask]) rtol=1e-12
        @test all(diff(fit.loss_history) .< 0)
    end
    @test_throws ArgumentError run_fwi_multisource(args...;gradient_backend=:unknown)
    @test_throws ArgumentError run_fwi_multisource(args...;gradient_backend=:adjoint,block_size=1)
    @test_throws ArgumentError run_fwi_multisource(args...;eps_scale=0.)

    # Scaling the measured electric field scales the loss quadratically.
    # Even when the raw gradient is below one ULP at the starting model,
    # the same permittivity is identifiable from these noiseless traces.
    weak_wave = 1e-12 .* first(w)
    weak_mask = falses(size(e))
    weak_mask[6,7] = true
    weak_truth = copy(e)
    weak_truth[weak_mask] .= 5.2
    weak_obs = run_forward!(c,weak_truth,d,t,s,weak_wave)
    weak = run_fwi_multisource([c],[weak_obs],[weak_wave],e,d,t,s,weak_mask;
                               max_iter=12,gradient_backend=:adjoint,verbose=false)
    @test only(weak.eps_inf_est[weak_mask]) ≈ 5.2 atol=1e-8
    @test last(weak.loss_history) < 1e-16 * first(weak.loss_history)

    # The unconstrained minimizer lies above the upper bound of the first coordinate.
    f(x) = (x[1]-3)^2 + (1000x[2]-2)^2
    terms(x) = (total=f(x),data=f(x),reg_eps=0.,reg_sigma=0.)
    g(x) = [2(x[1]-3),2000(1000x[2]-2)]
    history = NamedTuple[]
    result = GPRADFWI._projected_lbfgs(terms,g,[1.,.001],[0.,0.],[2.,.01];
        max_iter=10,verbose=false,scale=[1.,.001],callback=r->push!(history,r))
    @test result.x ≈ [2.,.002] rtol=5e-12
    @test last(history).params == result.x
    @test last(history).loss_total == 1.0
    pg = GPRADFWI._projected_gradient_norm
    @test pg([0.,0.,0.],[3e200,4e200,1e300],[-1.,-1.,0.],[1.,1.,1.]) ≈ 5e200
    @test pg([0.],[1e-200],[-1.],[1.]) == 1e-200

    # A convex quadratic restricted to the active upper bound x1=0 is
    # exactly 1.5*x2^2. Its large normal derivative cannot affect that fit.
    for coupling in (1e3,1e15), lo in (-2.,0.)
        loss(z) = .5*(coupling*z[1]+z[2])^2 + z[2]^2 - 100coupling*z[1]
        bounded(z) = (total=loss(z),data=loss(z),reg_eps=0.,reg_sigma=0.)
        raw(z) = [coupling*(coupling*z[1]+z[2])-100coupling,coupling*z[1]+3z[2]]
        fit = GPRADFWI._projected_lbfgs(bounded,raw,[0.,1.],[lo,-2.],[0.,2.];max_iter=5,verbose=false)
        @test fit.x ≈ zeros(2) atol=1e-13
        @test length(fit.loss_history)-1 <= 3
        @test last(fit.grad_norm_history) ≈ 100coupling
    end
    # Initially blocked, the first coordinate becomes free after x2 moves.
    release(z) = .5*(z[1]-2)^2 + .5*(z[2]-z[1])^2
    relaxed(z) = (total=release(z),data=release(z),reg_eps=0.,reg_sigma=0.)
    free_gradient(z) = [2z[1]-z[2]-2,z[2]-z[1]]
    freed = GPRADFWI._projected_lbfgs(relaxed,free_gradient,[0.,-3.],[0.,-4.],[3.,4.];
                                      max_iter=15,verbose=false)
    @test freed.x ≈ [2.,2.] atol=1e-8
end

@testset "Ordinary Enzyme shots retain the direct call's allocation count" begin
    c = create_config(nx=7,ny=7,npml=1,dx=.01,fc=500e6,nt=2,
                      src_ix=3,src_iy=3,rx_iy=3,rx_ix_list=[3,4])
    e,d,t,s = map(v -> fill(v,7,7), (4.,.7,3c.dt,.005))
    medium = MultiPoleDebyeMedium(cat(d,.4d;dims=3),cat(t,2t;dims=3))
    mask = falses(size(e))
    mask[3:4,3] .= true
    x, obs, w = e[mask], zeros(2,2), [.001,.002]
    function check_shot(f::F, args) where F
        g, ref = zeros(2), zeros(2)
        shot() = GPRADFWI._add_enzyme_shot!(g,f,x,c,obs,w,args...)
        direct() = Enzyme.autodiff(Enzyme.Reverse,f,Enzyme.Active,
            Enzyme.Duplicated(x,ref),Enzyme.Const(c),Enzyme.Const(obs),Enzyme.Const(w),
            map(Enzyme.Const,args)...)
        shot()
        direct()
        @test g == ref
        # Calibrate against the same differentiated solver and Julia allocator.
        @test (@allocations shot()) <= (@allocations direct())
        @test g == ref
    end
    check_shot(forward_misfit,(e,d,t,s,mask,:eps_inf))
    check_shot(multipole_forward_misfit_eps,(e,medium,s,mask))
end

@testset "2D material derivatives at tiny line current density" begin
    # At the first arrival, dE/dcb = I/(dx*dy). This coefficient
    # derivative can vanish even when E, dE/deps and dE/dsigma are normal.
    e, z = fill(4.,5,5), zeros(5,5)
    mask = falses(5,5)
    mask[3,3] = true
    medium = MultiPoleDebyeMedium(zeros(5,5,2),zeros(5,5,2))
    opts = (; max_iter=0, verbose=false, gradient_backend=:enzyme)
    for (dx,I,nt) in ((1e155,1e-60,2), (1e155,-1e-150,2), (1e125,1e-120,1))
        c = create_config(; nx=5,ny=5,dx,fc=1e7,npml=0,src_ix=3,src_iy=3,
                          rx_ix_list=[3],rx_iy=3,nt)
        w = zeros(nt)
        w[1] = I
        obs = run_forward!(c,e,z,z,z,w)
        obs[1] = 1.
        E = big(c.dt)*I/(4big(eps0)*big(dx)^2)
        expected = Float64.(((1-E)*E/4) .* [1,big(c.dt)/(2big(eps0))])
        @test all(x -> floatmin() < abs(x) < floatmax(), expected)
        # Only the first datum has a nonzero residual. A few rounded
        # factors enter both the source increment and material pullback.
        for poles in ((z,z),(medium,))
            args = ([4.,0.], c, obs, w, e, poles..., z, mask, :both)
            cp = checkpointed_gradient(args...; block_size=1)
            @test all(isapprox.(cp.gradient,expected;rtol=24eps()))
            fit = length(poles) == 2 ?
                run_fwi(c,obs,w,e,z,z,z,mask; param_type=:both, opts...) :
                run_fwi_multipole([c],[obs],[w],e,medium,z,mask; opts...)
            reference = length(poles) == 2 ? hypot(expected...) : abs(expected[1])
            @test only(fit.grad_norm_history) ≈ reference rtol=24eps()
        end
    end
end

@testset "A delayed 2D pulse can need the remaining reverse seed range" begin
    z, e = zeros(5,5), fill(4.,5,5)
    mask = falses(5,5)
    mask[3,3] = true
    obs = reshape([0.,1.],2,1)
    for (dx,I) in ((1e155,-1e-150), (1e175,1e-125))
        c = create_config(; nx=5,ny=5,dx,fc=1e7,npml=0,src_ix=3,src_iy=3,
                          rx_ix_list=[3],rx_iy=3,nt=2)
        w = [0.,I]
        args = (c,obs,w,e,z,z,z,mask)
        cp() = checkpointed_gradient([4.,0.],args...,:both;block_size=1).gradient
        direct() = only(run_fwi(args...; param_type=:both, gradient_backend=:enzyme,
                                max_iter=0,verbose=false).grad_norm_history)
        E = big(c.dt)*I/(4big(eps0)*big(dx)^2)
        expected = Float64.(((1-E)*E/4) .* [1,big(c.dt)/(2big(eps0))])
        @test all(x -> floatmin() < abs(x) < floatmax(), expected)
        if dx == 1e155
            # The common scale must keep cb times the adjoint finite.
            # The resulting coefficient derivative has about 42 bits.
            @test all(isapprox.(cp(),expected;rtol=0x1p-40))
            @test direct() ≈ hypot(expected...) rtol=0x1p-40
        else
            # Even the largest safe scale cannot retain the cotangent.
            @test_throws DomainError cp()
            @test_throws DomainError direct()
        end
    end
end

@testset "Monolithic 2D Enzyme gradients at extreme amplitudes" begin
    c = create_config(nx=7, ny=7, npml=2, dx=.01, fc=500e6, nt=1, src_ix=3, src_iy=3,
                      rx_ix_list=[3], rx_iy=3)
    e, d, t, s = map(v -> fill(v,7,7), (4., .7, 3c.dt, .005))
    m = MultiPoleDebyeMedium(cat(d,.4d; dims=3), cat(t,2t; dims=3))
    mask = falses(size(e))
    mask[3,3] = true
    x = [4., .005]
    opts = (; max_iter=0, verbose=false, gradient_backend=:enzyme)
    two = create_config(nx=7, ny=7, npml=2, dx=.01, fc=500e6, nt=2, src_ix=3, src_iy=3,
                        rx_ix_list=[3], rx_iy=3)
    for poles in ((d,t), (m,))
        # On step one only the current drives E. Differentiate the
        # constitutive balance before rounding the two physical derivatives.
        h = big(c.dt)
        b = big(d[1])*h/(big(t[1])+h/2)
        length(poles) == 1 && (b += big(m.deps[1,1,2])*h/(big(m.tau[1,1,2])+h/2))
        D = big(eps0)*(4+b) + big(s[1])*h/2
        for (a, datum) in ((1e-157,0.), (1e-162,-2e-159), (1e146,1e149), (1e-157,1.5e154))
            w, obs = [a], fill(datum,1,1)
            E = h*big(a)/(big(c.dx)*big(c.dy)*D)
            expected = Float64.(((big(datum)-E)*E/D) .* [big(eps0),h/2])
            loss(z) = forward_misfit(z,c,obs,w,e,poles...,s,mask,:both)
            # Allow rounding in the field update and one subnormal ULP.
            tol = (; rtol=2e-14, atol=nextfloat(0.0))
            shift = a < 1 ? 128 : -128
            @test all(isapprox.(ad_gradient(loss,x; seed_exponent=shift), expected; tol...))
            fit = length(poles) == 2 ?
                run_fwi(c,obs,w,e,d,t,s,mask; param_type=:both, opts...) :
                run_fwi_multipole([c],[obs],[w],e,m,s,mask; opts...)
            expected_norm = length(poles) == 2 ? hypot(expected...) : abs(expected[1])
            @test isapprox(only(fit.grad_norm_history), expected_norm; tol...)
            @test only(fit.loss_history) == loss(x)
            @test w == [a] && only(obs) == datum
        end
        fw = length(poles) == 2 ? run_forward! : run_forward_multipole!
        for matched in (false,true)
            w = [1e-150,1e146]
            data = zeros(2,1)
            matched && (data[2] = last(fw(two,e,poles...,s,w)))
            # With a matched final datum only the first sample contributes.
            # Otherwise the first sample is negligible to Float64 precision.
            pulse = matched ? first(w) : last(w)
            E = h*big(pulse)/(big(c.dx)*big(c.dy)*D)
            r = length(poles) == 2 ? run_fwi(two,data,w,e,d,t,s,mask; opts...) :
                run_fwi_multipole([two],[data],[w],e,m,s,mask; opts...)
            @test only(r.grad_norm_history) ≈ Float64(E^2 * eps0 / D) rtol=2e-14
        end

        # A finite loss can have an unrepresentable physical derivative.
        large = [1e161]
        near = fw(c,e,poles...,s,large) .* (1 + 1e-14)
        @test isfinite(forward_misfit(x,c,near,large,e,poles...,s,mask,:both))
        if length(poles) == 2
            @test_throws DomainError run_fwi(c,near,large,e,d,t,s,mask; opts...)
        else
            @test_throws DomainError run_fwi_multipole([c],[near],[large],e,m,s,mask; opts...)
        end
    end

    # The ordinary first shot and the tiny second drive give comparable
    # derivatives of opposite signs. Only the second shot needs a scale.
    obs, waves = [zeros(1,1),fill(1e154,1,1)], [[0x1p-11],[1e-157]]
    reference = sum(hand_adjoint_gradient([4.],c,o,w,e,d,t,s,mask,:eps_inf)
                    for (o,w) in zip(obs,waves))
    fit = run_fwi_multisource([c,c],obs,waves,e,d,t,s,mask; opts...)
    @test only(fit.grad_norm_history) ≈ abs(only(reference)) rtol=2e-14
end
