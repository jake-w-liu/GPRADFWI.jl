using Test, GPRADFWI

@testset "Source coefficients follow the inversion window" begin
    # The source enters the electric update even when the acquisition lies
    # outside the inversion window. Its fixed coefficients have zero cotangent.
    cfg = create_config(nx=9,ny=8,dx=.01,fc=400e6,npml=1,nt=5,src_ix=3,src_iy=3,
                        rx_ix_list=[3,4],rx_iy=3)
    wave = [1e-5,0.,0.,0.,0.]
    obs = zeros(5,2)
    ei,de,tau,sg = fill(4.,9,8),fill(.7,9,8),fill(3cfg.dt,9,8),fill(.002,9,8)
    medium = MultiPoleDebyeMedium(cat(de,.4de;dims=3),cat(tau,2tau;dims=3))
    mask = falses(9,8)
    mask[4,3] = true
    scratch = Any[]
    function off_window_zero(bars, mask)
        all(a -> all(k -> mask[mod1(k,length(mask))] || iszero(a[k]),eachindex(a)), bars)
    end
    for source_inside in (false,true)
        mask[3,3] = source_inside
        ad = checkpointed_gradient(ei[mask],cfg,obs,wave,ei,de,tau,sg,mask;block_size=2,scratch)
        hand = hand_adjoint_gradient(ei[mask],cfg,obs,wave,ei,de,tau,sg,mask)
        @test ad.gradient ≈ hand rtol=1e-12
        @test off_window_zero(scratch[2],mask)
        @test !iszero(scratch[2].cb[3,3]) == source_inside
        full = debye_gradient(cfg,obs,wave,ei,de,tau,sg,mask;block_size=2,scratch)
        @test full.gradient.eps_inf ≈ hand rtol=1e-12
        @test off_window_zero(scratch[2],mask)
        poles = checkpointed_gradient(ei[mask],cfg,obs,wave,ei,medium,sg,mask;block_size=2,scratch)
        fd = fd_gradient(x -> forward_misfit(x,cfg,obs,wave,ei,medium,sg,mask,:eps_inf),ei[mask])
        @test poles.gradient ≈ fd rtol=2e-7
        @test off_window_zero(scratch[2],mask)
    end

    grid = YeeGrid3D(7,7,7;spacing=.01,npml=1)
    model = DebyeModel3D(4.,.002;strengths=.7,relaxation_times=3grid.dt)
    ctx = GPRADFWI._yee3_prepare(grid,model,nothing,Float64)
    workspace = GPRADFWI._ad3_workspace(ctx,1;pole_gradients=true)
    # On the lower x face only the normal electric edge can be driven.
    for point in (YeePoint3D(3,3,3,:Ez),YeePoint3D(1,3,3,:Ex)), source_inside in (false,true)
        rx = [point,YeePoint3D(point.ix+1,3,3,point.component)]
        mask3 = falses(size(grid))
        mask3[point.ix+1,3,3] = true
        mask3[point.ix,3,3] = source_inside
        ad = GPRADFWI._ad3_gradient(grid,model,point,rx,wave,obs,mask3,true,2,nothing,1.,0.;
                                    workspace,prepared=ctx)
        hand = gradient3d(grid,model,point,rx,wave,obs;mask=mask3,pole_gradients=true)
        @test ad.gradient.eps_inf ≈ hand.gradient.eps_inf rtol=1e-12
        @test ad.gradient.sigma ≈ hand.gradient.sigma rtol=1e-12
        @test only(ad.gradient.strengths) ≈ only(hand.gradient.strengths) rtol=1e-12
        @test only(ad.gradient.relaxation_times) ≈ only(hand.gradient.relaxation_times) rtol=1e-12
        @test off_window_zero(workspace.amp_bar,mask3)
        @test off_window_zero(workspace.pol_bar,mask3)
        @test !iszero(workspace.amp_bar.cb[point.ix,3,3]) == source_inside
    end
    sources = [YeePoint3D(i,3,3,:Ez) for i in (4,3,4,3)]
    mask3 = falses(size(grid)); mask3[4,3,3] = true
    receivers = [sources[1],sources[2]]
    fit(kind) = run_fwi3d(grid,model,sources,receivers,fill(wave,4),fill(obs,4),mask3;
                          gradient_backend=kind,max_iter=1,verbose=false)
    enzyme,hand = fit(:enzyme),fit(:adjoint)
    @test enzyme.grad_norm_history ≈ hand.grad_norm_history rtol=1e-12
    @test enzyme.x ≈ hand.x rtol=1e-13
end
