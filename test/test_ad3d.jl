using Test, LinearAlgebra, GPRADFWI
import Enzyme

include("test_ad_schedule_doc.jl")

@testset "Curvature of collocated 3D half-squares" begin
    for (sample,residual) in ((-1.,[2.,-1.25,-.5]), (-1.,zeros(3)),
                              (-1.,[0x1p50,0x1p-10,-0x1p50]), (0.,fill(0x1p-530,3)),
                              (0.,[0x1p509,0x1p454,-0x1p509]),
                              (0.,[0x1p50,0x1p-10,0x1p-80,-0x1p50,-0x1p-10]))
        data=reshape(sample .- residual,1,:)
        channels=collect(eachindex(residual))
        objective(x)=GPRADFWI._receiver_loss(GPRADFWI._ad3_group_objective(
            x[1],data,1,channels,1,length(channels)))
        loss,seed=setprecision(BigFloat,256) do
            r=big.(residual)
            Float64(sum(abs2,r)/2),Float64(sum(r))
        end
        @test objective([sample])==loss
        # The observations and channel indices are constant in the field derivative.
        fixed=Enzyme.Const(objective)
        @test only(first(Enzyme.gradient(Enzyme.Reverse,fixed,[sample])))==seed
        @test only(Enzyme.hvp(fixed,[sample],[1.]))==length(channels)
    end
end

@testset "Ambient precision does not change receiver differences" begin
    n = 2^54 + 4
    samples = (n+1, BigFloat(n+1), (big(n)+1)//1)
    for p in (32, 256)
        setprecision(BigFloat, p) do
            for y in samples
                @test GPRADFWI._receiver_residual(Float64(n), y) == -1.
                @test GPRADFWI._receiver_residual(y, Float64(n)) == 1.
            end
            @test GPRADFWI._receiver_residual(0., big(1)//3) == -1/3
            @test GPRADFWI._receiver_residual(2.0^320, big(2)^320+1) == -1.
            @test precision(BigFloat) == p
        end
    end
end

@testset "3D Enzyme batch memory" begin
    estimate = GPRADFWI._ad3_batch_bytes
    # A dense survey with a single active cell, and a block longer than the shot.
    @test estimate(800,900,nothing,100,72,400,2646,1,0) ==
          2*100 + 400 + 800*72 + 800*2646*8 + 2*8
    # Two levels, four blocks in two segments, with a partial final block: the
    # start of the second segment and the working state, which is the start of
    # the second block of its segment, plus the shadow of the working state.
    @test estimate(11,3,6,100,120,400,7,5,2) ==
          3*100 + 400 + 3*120 + 3*7*8 + 5*6*8
    @test_throws OverflowError estimate(2,2,nothing,100,72,400,typemax(Int),1,0)
end

@testset "3D Enzyme shot memory equals the arrays of its workspace" begin
    G = GPRADFWI
    grid = YeeGrid3D(13,11,10; spacing=(0.012,0.009,0.010),npml=(2,2,1))
    model = DebyeModel3D(3.7,0.004;strengths=(2.1,0.5),relaxation_times=(0.25e-9,0.3grid.dt))
    mask = falses(size(grid))
    mask[5:8,4:7,4:6] .= true
    src = YeePoint3D(3,4,5,:Ey)
    rx = [YeePoint3D(9,5,5,:Ex),YeePoint3D(6,8,6,:Ez)]
    t = collect(0:36)
    wave = 1e-6 .* exp.(-((t.-6)./3).^2) .* cos.(0.5 .* (t.-6))
    obs = 1.01 .* forward3d(grid,model,src,rx,wave)
    cells = findall(vec(mask))
    window = G._ad3_window(grid,cells)
    nt, np = length(wave), length(model.strengths)
    # Every array that the shot holds: states, shadows, coefficient rows and the record.
    held_bytes(ws) = sum(sizeof,Iterators.flatten((
        Iterators.flatten(values(ws.state)),Iterators.flatten(Iterators.flatten(values(b)) for b in ws.boundaries),
        Iterators.flatten(values(ws.state_bar)),values(ws.amp_bar),isnothing(ws.pol_bar) ? () : values(ws.pol_bar),
        values(ws.rows),values(ws.rows_bar),(ws.fixed.ca,ws.fixed.cb,ws.fixed.cp),
        isnothing(ws.fixed.pol) ? () : values(ws.fixed.pol),values(ws.record))))
    # One block, two blocks, one level of nine blocks, and two levels.
    for poles in (false,true), (block,segment) in ((nt,nothing),(30,nothing),(5,nothing),(7,21),(3,9))
        ws = G._ad3_workspace(G._yee3_prepare(grid,model,nothing,Float64),np;pole_gradients=poles)
        r = G._ad3_gradient(grid,model,src,rx,wave,obs,mask,poles,block,nothing,1.0,0.0;
                            segment_size=segment,workspace=ws,cells,window)
        shadow = G._ad3_shadow_bytes(grid,np,poles)
        steps = G._ad3_record_step_bytes(window,np,poles)
        @test G._ad3_shot_bytes(r.stats,shadow) == held_bytes(ws)
        @test G._ad3_shot_bytes(nt,block,segment,r.stats.state_bytes,steps,shadow) == held_bytes(ws)
    end
end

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

    # A second level changes which states are held, not what is differentiated:
    # the gradient equals that of the same blocks bit for bit. The 37 steps form
    # 13 blocks of 3; segments of 4 blocks leave a last segment of one block.
    same(a,b) = (@test a.misfit == b.misfit;
                 @test all(map(isequal,(a.gradient.eps_inf,a.gradient.sigma,a.gradient.strengths...,a.gradient.relaxation_times...),
                               (b.gradient.eps_inf,b.gradient.sigma,b.gradient.strengths...,b.gradient.relaxation_times...))))
    one = ad_gradient3d(grid,model,source,rx,wave,obs;mask,block_size=3,pole_gradients=true)
    two = ad_gradient3d(grid,model,source,rx,wave,obs;mask,block_size=3,segment_size=12,pole_gradients=true)
    wide = ad_gradient3d(grid,model,source,rx,wave,obs;mask,block_size=Int128(3),
                         segment_size=UInt64(12),pole_gradients=true)
    @test isequal(wide,two)
    same(two,one)
    foreach(check,two.gradient.strengths,ref.gradient.strengths)
    foreach(check,two.gradient.relaxation_times,ref.gradient.relaxation_times)
    @test (one.stats.nblocks,one.stats.nsegments,one.stats.checkpoints,one.stats.replayed_steps) == (13,1,12,36)
    @test (two.stats.nblocks,two.stats.nsegments,two.stats.segment_size,two.stats.checkpoints) == (13,4,12,6)
    # The outer pass computes three segments, and each segment its blocks but the last.
    @test two.stats.replayed_steps == 3*12 + (13-4)*3
    @test two.stats.checkpoint_bytes == 6*two.stats.state_bytes
    # Segments of two blocks with a last block of two steps, one block per
    # segment, a last segment of a single step, and one segment for all blocks.
    for (block,segment,nsegments,held) in ((5,10,4,4),(8,8,5,4),(2,36,2,18),(8,64,1,4))
        plain = ad_gradient3d(grid,model,source,rx,wave,obs;mask,block_size=block)
        nested = ad_gradient3d(grid,model,source,rx,wave,obs;mask,block_size=block,segment_size=segment)
        same(nested,plain)
        check(nested.gradient.eps_inf,ref.gradient.eps_inf)
        check(nested.gradient.sigma,ref.gradient.sigma)
        @test (nested.stats.nsegments,nested.stats.checkpoints) == (nsegments,held)
        # The memory bound of a shot before it runs equals the bound from its statistics.
        for r in (plain,nested)
            R = r.stats.record_bytes ÷ r.stats.block_size
            K = GPRADFWI._ad3_shadow_bytes(grid,length(model.strengths),true)
            @test GPRADFWI._ad3_shot_bytes(r.stats,K) ==
                  GPRADFWI._ad3_shot_bytes(length(wave),block,r === plain ? nothing : segment,r.stats.state_bytes,R,K)
        end
        # A mask of another size or element type is rejected before any voxel is read.
        @test_throws DimensionMismatch ad_gradient3d(grid,model,source,rx,wave,obs;mask=falses(3,3,3))
        @test_throws ArgumentError ad_gradient3d(grid,model,source,rx,wave,obs;mask=Int.(mask))
    end
    @test_throws ArgumentError ad_gradient3d(grid,model,source,rx,wave,obs;mask,block_size=3,segment_size=0)
    @test_throws ArgumentError ad_gradient3d(grid,model,source,rx,wave,obs;mask,block_size=3,segment_size=7)
    # Without a block length the record of the 37 steps fits, so they form one block.
    automatic = ad_gradient3d(grid,model,source,rx,wave,obs;mask)
    same(automatic,ad_gradient3d(grid,model,source,rx,wave,obs;mask,block_size=37))
    @test (automatic.stats.block_size,automatic.stats.nblocks,automatic.stats.replayed_steps) == (37,1,0)
    # A record within 256 MiB is one block; over it, blocks of round(sqrt(nt*S/R)) steps with one level.
    S, R = 10^8, 10^6
    @test GPRADFWI._ad3_schedule(560,nothing,nothing,S,10^5) == (560,nothing)
    @test GPRADFWI._ad3_schedule(560,nothing,nothing,S,R) == (round(Int,sqrt(560*100)),nothing)
    @test GPRADFWI._ad3_schedule(1312,nothing,nothing,S,R) == (round(Int,sqrt(1312*100)),nothing)
    @test GPRADFWI._ad3_schedule(1,nothing,nothing,S,R) == (1,nothing)
    @test GPRADFWI._ad3_schedule(560,24,nothing,S,R) == (24,nothing)
    @test GPRADFWI._ad3_schedule(35,UInt16(4),Int128(8),S,R) === (4,8)
    @test_throws ArgumentError GPRADFWI._ad3_schedule(35,1,big(typemax(Int))+1,S,R)
    @test_throws ArgumentError GPRADFWI._ad3_schedule(35,typemax(UInt),nothing,S,R)
    @test GPRADFWI._ad3_schedule(560,nothing,nothing,S,0) == (560,nothing)
    # The state bytes before the state exists.
    np = length(model.strengths)
    ctx = GPRADFWI._yee3_prepare(grid,model,nothing,Float64)
    @test GPRADFWI._ad3_state_bytes(grid,np) == sum(group -> sum(sizeof,group),GPRADFWI._yee3_state(ctx.backend,ctx.g,np,Float64))
    @test_throws ArgumentError ad_gradient3d(grid,model,source,rx,wave,obs;mask,segment_size=6)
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

    # Both schedules lead the optimizer to the same model.
    schedules = map((nothing,12)) do segment_size
        run_fwi3d(grid,model,[source],rx,[wave],[obs],mask;param_type=:both,gradient_backend=:enzyme,
                  block_size=3,segment_size,max_iter=2,verbose=false)
    end
    @test schedules[1].x == schedules[2].x
    @test schedules[1].n_iter == 2
    # The line search and Enzyme must both use the inputs captured at entry.
    wcopy, ocopy = copy(wave), copy(obs)
    function reuse_inputs(_)
        fill!(wcopy, NaN)
        fill!(ocopy, NaN)
        return nothing
    end
    captured = run_fwi3d(grid,model,[source],rx,[wcopy],[ocopy],mask;param_type=:both,
                         gradient_backend=:enzyme,block_size=3,max_iter=2,verbose=false,callback=reuse_inputs)
    @test all(isnan,ocopy)
    @test captured.x == schedules[1].x
    @test captured.grad_norm_history == schedules[1].grad_norm_history
    @test_throws ArgumentError run_fwi3d(grid,model,[source],rx,[wave],[obs],mask;gradient_backend=:enzyme,
                                         segment_size=12,max_iter=1,verbose=false)
    @test_throws ArgumentError run_fwi3d(grid,model,[source],rx,[wave],[obs],mask;gradient_backend=:enzyme,
                                         block_size=3,segment_size=8,max_iter=1,verbose=false)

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
# This uses a zero source to give analytically zero material gradients while
# retaining large or tiny nonzero data residuals in a finite physical loss.
@testset "Weak 3D shots retain all material derivatives" begin
    p = YeePoint3D(2,2,2,:Ez)
    mask = falses(4,4,4)
    mask[2,2,2] = true
    for (h,w) in ((10.,4e-153),(.01,1e-161))
        grid = YeeGrid3D(4,4,4;spacing=h)
        tau = 2e-8*h
        model = DebyeModel3D(4.,0.;strengths=.7,relaxation_times=tau)
        # At the first step the curl and pole history vanish. Differentiate
        # E²/2 directly through the local Ampere denominator.
        loss,ref = setprecision(256) do
            dt = big(grid.dt)
            r = dt/tau
            a = exp(-r)
            phi = (1-a)/r
            den = 4 + .7*(1-phi)
            E = -dt*w/(big(eps0)*prod(big.(grid.spacing))*den)
            bars = (-E^2/den) .* [1,dt/(2big(eps0)),1-phi,-.7*(phi-a)/tau]
            Float64(E^2/2),Float64.(bars)
        end
        for method in (gradient3d,ad_gradient3d)
            result = method(grid,model,p,[p],[w],zeros(1,1);mask,pole_gradients=true)
            g = result.gradient
            @test result.misfit ≈ loss rtol=32eps() atol=nextfloat(0.)
            for (v,b) in zip((g.eps_inf,g.sigma,g.strengths[1],g.relaxation_times[1]),ref)
                @test only(v) ≈ b rtol=64eps() atol=nextfloat(0.)
            end
        end
    end

    # A small source density need not give a small field.
    grid = YeeGrid3D(4,4,4;spacing=.01,dt=2e-146)
    model = DebyeModel3D(1e-268,0.)
    for w in (2e-133, 2e-126)
        E = only(forward3d(grid,model,p,[p],[w]))
        for method in (gradient3d,ad_gradient3d)
            g = method(grid,model,p,[p],[w],zeros(1,1);mask).gradient
            ge = -E^2/1e-268
            @test only(g.eps_inf) ≈ ge rtol=32eps()
            @test only(g.sigma) ≈ ge*(grid.dt/(2eps0)) rtol=32eps()
        end
    end
end

@testset "Constitutive pullback at extreme permittivities" begin
    for (e,dt,w) in ((1e-268,2e-146,2e-133),(1e200,2e-11,1e151),
                     (1e-308,2e-168,1e-161))
        # One collocated first step. The cotangent of cb is -E times
        # the current density. Differentiate the physical loss directly.
        model = DebyeModel3D(e,0.)
        density = w/.01^3
        E = -(dt/eps0/e)*density
        bars = (ca=[0.],cb=[-E*density],cp=zeros(1,0))
        g = GPRADFWI._ad3_material_gradient(model,bars,[1],dt,Val(false))
        ge = -E^2/e
        @test only(g.eps_inf) ≈ ge rtol=32eps()
        @test only(g.sigma) ≈ ge*(dt/(2eps0)) rtol=32eps()
    end
end

@testset "3D half-squared residual across Float64 scales" begin
    g=YeeGrid3D(4,4,4;spacing=.01)
    p=YeePoint3D(2,2,2,:Ey)
    m=DebyeModel3D(2.5,0.)
    mask=falses(size(g)); mask[2,2,2]=true
    # A single squared datum can round to the least subnormal before
    # halving, even though the half-square itself should round up.
    for (datum,nt) in ((1.5e154,1),(1e-162,101),(1.2*0x1p-537,1),(1.2*0x1p-537,9))
        data=fill(datum,nt,1); wave=zeros(nt)
        expected=Float64(big(nt)*big(datum)^2/2)
        @test expected>0 && isfinite(expected)
        ref=gradient3d(g,m,p,[p],wave,data;mask)
        @test ref.misfit ≈ expected rtol=3eps() atol=0
        @test iszero(only(ref.gradient.eps_inf)) && iszero(only(ref.gradient.sigma))
        for span in unique((1,7,nt))
            r=ad_gradient3d(g,m,p,[p],wave,data;mask,block_size=span)
            @test r.misfit ≈ expected rtol=3eps() atol=0
            @test r.gradient==ref.gradient
        end
    end
end

@testset "3D residuals retain differences below the observation rounding error" begin
    g = YeeGrid3D(5,5,5; spacing=1.,dt=4eps0)
    p = YeePoint3D(3,3,3,:Ex)
    m = DebyeModel3D(4.,0.)
    mask = falses(size(g))
    mask[3,3,3] = true
    # At this step and volume the first field is -wave[1]. Its derivatives
    # are -E/4 and -E/2 with respect to permittivity and conductivity.
    # A rational may have more significant bits than the current BigFloat precision.
    q = big(2)^288
    for (field,datum,r) in ((2.0^54,2^54+1,-1.), (1.,big(1.)-big(2.)^(-60),2.0^-60),
                            (1.,(q+1)//q,-0x1p-288))
        data = fill(datum,1,1)
        args = (g,m,p,[p],[-field],data)
        for T in (Float32,Float64), backend in (nothing,GPRADFWI.KA.CPU())
            shot = gradient3d(args...;mask,backend,precision=T)
            @test shot.misfit == r^2/2
            @test only(shot.gradient.eps_inf) == -r*field/4
            @test only(shot.gradient.sigma) == -r*field/2
        end
        ad = ad_gradient3d(args...;mask)
        @test ad.misfit == r^2/2
        @test only(ad.gradient.eps_inf) == -r*field/4
        @test only(ad.gradient.sigma) ≈ -r*field/2 rtol=4eps()
    end
    # Unit and nonunit weights use different receiver seeds in the AD sweep.
    w = [-2.0^54]
    obs = [fill(2^54+1,1,1),fill(2^54-1,1,1)]
    for gradient_backend in (:adjoint,:enzyme)
        fit = run_fwi3d(g,m,[p,p],[p],[w,w],obs,mask;gradient_backend,
                         shot_weights=[1.,4.],param_type=:material,max_iter=0,verbose=false)
        @test only(fit.loss_history) == 2.5
        @test fit.gradient ≈ [-3*2.0^52,-3*2.0^53] rtol=4eps()
    end
end

@testset "3D receiver samples round once after subtraction" begin
    # -1 - (2^53+1) is representable, but ((-1 - 2^53) - 1) rounds twice.
    # The rational differs from a midpoint by less than one binary64 low part.
    n = Int64(2)^53 + 1
    q = big(1) << 320
    values = Real[Int64(n), UInt64(n), Int128(n), UInt128(n), big(n), BigFloat(n),
                  (big(n)*q+1)//q, -n, -Int128(n), -big(n), -BigFloat(n), -(big(n)*q+1)//q]
    for datum in values
        polarity = signbit(datum) ? -1. : 1.
        a = GPRADFWI._r3_observations(fill(datum,1,1),false)
        for field in (-polarity,0.,polarity)
            expected = setprecision(1024) do
                Float64(BigFloat(field)-BigFloat(datum))
            end
            @test GPRADFWI._r3_residual(field,only(a)) == expected
        end
    end

    # With unit voxel volume and dt=4eps0 the collocated field is -wave
    # and its two derivatives are -E/4 and -E/2. The duplicate has zero residual.
    g = YeeGrid3D(5,5,5;spacing=1.,dt=4eps0)
    p = YeePoint3D(3,3,3,:Ex)
    m = DebyeModel3D(4.,0.)
    mask = falses(size(g))
    mask[3,3,3] = true
    data = Real[n -1.]
    r = -(2.0^53+2)
    args = (g,m,p,[p,p],[1.],data)
    @test compute_misfit(fill(-1.,1,2),data) == r^2/2
    for T in (Float32,Float64), backend in (nothing,GPRADFWI.KA.CPU())
        shot = gradient3d(args...;mask,backend,precision=T)
        @test shot.misfit == r^2/2
        @test only(shot.gradient.eps_inf) == Float64(T(r/4))
        @test only(shot.gradient.sigma) == Float64(T(r/2))
    end
    ad = ad_gradient3d(args...;mask)
    @test ad.misfit == r^2/2
    @test only(ad.gradient.eps_inf) == r/4
    @test only(ad.gradient.sigma) == r/2
    for (gradient_backend,T) in ((:adjoint,Float32),(:adjoint,Float64),(:enzyme,Float64))
        fit = run_fwi3d(g,m,[p,p],[p,p],[[1.],[-1.]],[data,-data],mask;
                         gradient_backend,precision=T,shot_weights=[1.,4.],
                         param_type=:material,max_iter=0,verbose=false)
        @test only(fit.loss_history) ≈ 5*(r^2/2) rtol=4eps()
        @test fit.gradient == 5*Float64.(T.([r/4,r/2]))
    end
end
