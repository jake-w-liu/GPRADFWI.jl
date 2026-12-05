using Test, LinearAlgebra, GPRADFWI

@testset "3D checkpointed Enzyme gradients" begin
    grid = YeeGrid3D(13,11,10; spacing=(0.012,0.009,0.010),npml=(2,2,1))
    dims = size(grid)
    model = DebyeModel3D(3.7,0.004;strengths=(2.1,0.5),relaxation_times=(0.25e-9,0.3grid.dt))
    mask = falses(dims)
    mask[3,4,5] = mask[6,5,5] = mask[7,6,4] = true
    source = YeePoint3D(3,4,5,:Ey)
    rx = [source,YeePoint3D(5,5,5,:Ex),YeePoint3D(6,5,6,:Ez),
          YeePoint3D(5,4,4,:Hx),YeePoint3D(4,5,6,:Hz),source]
    t = collect(0:36)
    wave = 1e-6 .* exp.(-((t.-6)./3).^2) .* cos.(0.5 .* (t.-6))
    ei = fill(3.7,dims)
    ei[mask] .+= [0.35,-0.2,0.16]
    truth = DebyeModel3D(ei,0.006;strengths=model.strengths,relaxation_times=model.relaxation_times)
    obs = forward3d(grid,truth,source,rx,wave)
    expected_loss = 0.5*sum(abs2,forward3d(grid,model,source,rx,wave)-obs)
    @test expected_loss > 0
    r = ad_gradient3d(grid,model,source,rx,wave,obs;mask,block_size=8,pole_gradients=true)
    ref = gradient3d(grid,model,source,rx,wave,obs;mask,pole_gradients=true)
    @test r.misfit ≈ expected_loss rtol=5e-13
    @test r.stats.checkpoints == 4
    @test r.stats.replayed_steps == 32
    # Six fields, three polarizations per pole and four memory strips per
    # spatial direction, each containing the two opposite CPML faces.
    full = prod(dims)
    strips = sum(2grid.npml[i]*(full÷dims[i]) for i in 1:3)
    @test r.stats.checkpoint_bytes == 4 * sizeof(Float64)*(12full + 4strips)
    check(a,b) = (@test norm(a-b) <= 3e-11*norm(b))
    check(r.gradient.eps_inf,ref.gradient.eps_inf)
    check(r.gradient.sigma,ref.gradient.sigma)
    foreach(check,r.gradient.strengths,ref.gradient.strengths)
    foreach(check,r.gradient.relaxation_times,ref.gradient.relaxation_times)

    base = (model.eps_inf, model.sigma, model.strengths..., model.relaxation_times...)
    direction = ([0.4,-0.3,0.1], [0.001,0.003,-0.001], [0.2,-0.1,0.05],
                 [-0.08,0.1,0.01], [0.05e-9,-0.02e-9,0.03e-9],
                 [0.08grid.dt,-0.03grid.dt,0.04grid.dt])
    function loss(step)
        maps = map(base,direction) do v,d
            a = fill(v,dims)
            a[mask] .+= step .* d
            a
        end
        m = DebyeModel3D(maps[1],maps[2];strengths=maps[3:4],relaxation_times=maps[5:6])
        return 0.5*sum(abs2,forward3d(grid,m,source,rx,wave)-obs)
    end
    bars = (r.gradient.eps_inf,r.gradient.sigma,r.gradient.strengths...,r.gradient.relaxation_times...)
    central = (loss(2e-4)-loss(-2e-4))/4e-4
    @test sum(map(dot,bars,direction)) ≈ central rtol=5e-7

    entire = ad_gradient3d(grid,model,source,rx,wave,obs;mask,block_size=length(wave))
    @test entire.stats.checkpoint_bytes == entire.stats.replayed_steps == 0
    check(entire.gradient.eps_inf,r.gradient.eps_inf)
    @test isempty(entire.gradient.strengths)
    @test_throws ArgumentError ad_gradient3d(grid,model,source,rx,wave,obs;mask,block_size=0)
    @test_throws DomainError ad_gradient3d(grid,model,source,[source],[1e-6],fill(1e200,1,1);mask)

    # The optimizer must receive the same physical gradient through either backend.
    for kind in (:adjoint,:enzyme)
        fit = run_fwi3d(grid,model,[source],rx,[wave],[obs],mask;param_type=:both,
                        gradient_backend=kind,max_iter=1,verbose=false)
        @test fit.n_iter == 1
        @test first(fit.loss_history) ≈ expected_loss rtol=5e-13
        @test first(fit.grad_norm_history) ≈ hypot(norm(ref.gradient.eps_inf),norm(ref.gradient.sigma)) rtol=3e-11
        @test last(fit.loss_history) < expected_loss
        fitted_obs = forward3d(grid,fit.model,source,rx,wave)
        @test last(fit.loss_history) ≈ 0.5sum(abs2,fitted_obs-obs) rtol=5e-13
    end

    # One time step yields an analytic current-to-field derivative, including
    # the nondispersive empty tuple and the instantaneous pole limit.
    for m in (DebyeModel3D(3.7,.004),DebyeModel3D(3.,.004;strengths=.7,relaxation_times=0.))
        local_mask = falses(dims)
        local_mask[3,4,5] = true
        impulse = [1e-6]
        a = 3.7eps0 + grid.dt*.004/2
        e1 = -grid.dt*impulse[1]/(a*prod(grid.spacing))
        observed = fill(0.1,1,1)
        r1 = ad_gradient3d(grid,m,source,[source],impulse,observed;mask=local_mask,
                           pole_gradients=isempty(m.strengths))
        @test only(r1.gradient.eps_inf) ≈ -(e1-.1)*e1*eps0/a rtol=2e-13
        @test only(r1.gradient.sigma) ≈ -(e1-.1)*e1*grid.dt/(2a) rtol=2e-13
        @test isempty(r1.gradient.relaxation_times)
    end
    # As tau approaches zero from above, the new-field weight is
    # strength*(1-tau/dt). Its right derivative is finite at any positive tau.
    for tau in (1e-230,nextfloat(0.0))
        m = DebyeModel3D(3.7,.004;strengths=.7,relaxation_times=tau)
        local_mask = falses(dims)
        local_mask[3,4,5] = true
        w = [1e-6]
        data = fill(.1,1,1)
        denominator = 3.7 + .7 + .004*grid.dt/(2eps0)
        e1 = -(grid.dt/eps0)*w[1]/(denominator*prod(grid.spacing))
        analytic = (e1-.1)*e1*.7/(grid.dt*denominator)
        for f in (gradient3d,ad_gradient3d)
            result = f(grid,m,source,[source],w,data;mask=local_mask,pole_gradients=true)
            @test only(only(result.gradient.relaxation_times)) ≈ analytic rtol=2e-13
        end
    end
end
