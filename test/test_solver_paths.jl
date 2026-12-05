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
