using Test, LinearAlgebra, GPRADFWI
import KernelAbstractions as KA

@testset "3D stability bounds leave other voxels free" begin
    h = .01
    grid = YeeGrid3D(5,5,5;spacing=h,dt=2sqrt(eps0*mu0)/hypot(1/h,1/h,1/h))
    points = [YeePoint3D(i,3,3,:Ey) for i in (2,3)]
    rx = [[p] for p in points]
    waves = fill([1e-6],2)
    mask = falses(size(grid)); mask[2:3,3,3] .= true
    for instant in (0.,1.)
        model = iszero(instant) ? DebyeModel3D(4.,0.) :
                DebyeModel3D(4. - instant,0.;strengths=instant,relaxation_times=0.)
        obs = forward3d_survey(grid,model,points,rx,waves)
        obs[1] .*= 1.2
        obs[2] .*= 0.8
        # Each first sample is proportional to 1/(eps_inf + instant).
        # CFL clips 4/1.2 to 4. The other voxel is free to reach 4/0.8.
        fit = run_fwi3d(grid,model,points,rx,waves,obs,mask;max_iter=10,verbose=false)
        @test fit.x[1] ≈ 4-instant rtol=8eps(Float64)
        @test fit.x[2] ≈ 5-instant rtol=1e-8  # Iterative minimization of two scalar residuals.
        @test last(fit.loss_history) ≈ first(fit.loss_history)/2 rtol=1e-12
    end
end

@testset "A very slow pole retains its field and material derivatives" for
        (dt,e,d,t,amplitude) in ((1e-28,1e-32,1e308,1e308,1e-12),
                                 (1e-11,2.,1e175,1e165,1e-9))
    g = YeeGrid3D(4,4,4;spacing=.01,dt)
    p = YeePoint3D(2,2,2,:Ez)
    mask = falses(size(g))
    mask[2,2,2] = true
    m = DebyeModel3D(e,0.;strengths=d,relaxation_times=t)
    # Integrate the linear drive on the first interval. In the first case
    # more than 1100 bits cancel twice. Differentiate the collocated sample
    # before rounding, including the derivative d(wnew)/dtau = -wold/tau.
    function expected(wave)
        setprecision(2304) do
            h = big(g.dt)
            r = h/t
            a = exp(-r)
            phi = (1-a)/r
            old, new = phi-a, 1-phi
            den = e+d*new
            field = -h*wave/(big(eps0)*den*prod(big.(g.spacing)))
            grad = (-field^2/den) .* [1,h/(2big(eps0)),new,-d*old/t]
            return Float64(field),Float64.(grad),Float64((1-a)/den)
        end
    end
    # Only a few products and quotients remain in this first-step balance.
    large,_,cp = expected(1e-5)
    @test only(forward3d(g,m,p,[p],[1e-5])) ≈ large rtol=16eps()
    @test GPRADFWI._yee3_coefficients(g,m).cp[1] ≈ cp rtol=16eps()
    wave = [amplitude]
    field,grad,_ = expected(only(wave))
    @test all(x -> abs(x) > floatmin(),grad)
    function check(result,tol)
        q = result.gradient
        @test result.misfit ≈ field^2/2 rtol=tol
        found = only.([q.eps_inf,q.sigma,q.strengths[1],q.relaxation_times[1]])
        @test all(isapprox.(found,grad;rtol=tol))
    end
    args = (g,m,p,[p],wave,zeros(1,1))
    for backend in (nothing,KA.CPU()), precision in (Float64,Float32)
        result = gradient3d(args...;mask,backend,precision,pole_gradients=true)
        check(result,32eps(precision))
    end
    check(ad_gradient3d(args...;mask,pole_gradients=true),32eps())
    # The second case is inside the inversion bounds. Its host transpose
    # writes to reusable views, both with and without a retained trajectory.
    if e >= 1
        for keep_forward_bytes in (0,100_000)
            fit = run_fwi3d(g,m,[p],[p],[wave],[zeros(1,1)],mask;
                            param_type=:material,max_iter=0,verbose=false,keep_forward_bytes)
            @test all(isapprox.(fit.gradient,grad;rtol=32eps()))
        end
    end
end

function inverse3d_fixture()
    grid=YeeGrid3D(11,10,9;spacing=(.013,.016,.011),npml=(3,2,2),alpha_max=.004)
    n=size(grid)
    e=fill(3.4,n); e[4:end,:,:].+=.2
    sigma=fill(.004,n)
    de=(fill(1.3,n),fill(.55,n))
    tau=(fill(.37grid.dt,n),fill(6.8grid.dt,n))
    model=DebyeModel3D(e,sigma;strengths=de,relaxation_times=tau)
    mask=falses(n)
    mask[3,3,3]=mask[4,3,3]=mask[3,4,3]=mask[3,3,4]=true
    target=map(copy,(e,sigma,de...,tau...))
    for (field,multiplier) in zip(target,(1.17,1.3,1.15,.92,1.22,.83))
        field[mask].*=multiplier
    end
    truth=DebyeModel3D(target[1],target[2];strengths=target[3:4],relaxation_times=target[5:6])
    p=YeePoint3D
    rx=[p(3,3,3,:Ex),p(3,3,3,:Ex),p(4,3,3,:Ey),p(3,4,3,:Ez),
        p(3,3,3,:Hx),p(3,4,3,:Hy),p(3,3,4,:Hz),p(3,1,3,:Ex)]
    w=zeros(48); w[1:5].=1e-5 .* (1.,.35,-.75,-.15,.07)
    return (;grid,model,truth,mask,rx,w,source=p(3,3,3,:Ex))
end

function inverse3d_fd(model,field,voxel,loss)
    original=(model.eps_inf,model.sigma,model.strengths...,model.relaxation_times...)
    h=2e-5*original[field][voxel]
    function shifted(sign)
        x=copy(original[field])
        x[voxel]+=sign*h
        p=Base.setindex(original,x,field)
        return DebyeModel3D(p[1],p[2];strengths=p[3:4],relaxation_times=p[5:6])
    end
    return (loss(shifted(1))-loss(shifted(-1)))/(2h)
end

@testset "Independent times in a collocated 3D receiver group" begin
    # A single lost tail in the middle of a trace requires exact recovery.
    # Neither the other times nor a distinct component share its correction.
    p,q=(3,3,3,2),(3,3,3,6)
    _,groups=GPRADFWI._r3_receiver_layout([p,q,p,p,p,p])
    a=zeros(33,6)
    for n in axes(a,1)
        a[n,:].=(0x1p50,n,0x1p-10,n==17 ? 0x1p-80 : n*0x1p-22,-0x1p50,-0x1p-10)
    end
    GPRADFWI._r3_combine_seeds!(a,groups)
    @test a[:,1]==[n==17 ? 0x1p-80 : n*0x1p-22 for n in axes(a,1)]
    @test a[:,2]==collect(1:33)
    @test all(iszero,a[:,3:end])
end

function test_collocated3d(backend,precision,gradient_backend=:adjoint)
    precision === Float32 && test_float32_seed_range3d(backend)
    @testset "Collocated receiver sums $backend, $precision, $gradient_backend" begin
        g=YeeGrid3D(5,5,5;spacing=1.,dt=4eps0)
        p=YeePoint3D(3,3,3,:Ey)
        q=YeePoint3D(3,3,3,:Hz)
        m=DebyeModel3D(4.,0.)
        mask=falses(size(g))
        mask[3,3,3]=true
        # E=-1 exactly. Its derivatives with respect to permittivity and
        # conductivity are 1/4 and 1/2. In every order the residuals sum to
        # 2^-10, although ordinary addition can lose the entire gradient.
        function shot(rx,data)
            args=(g,m,p,rx,[1.],reshape(data,1,:))
            return gradient_backend===:enzyme ? ad_gradient3d(args...;mask) :
                   gradient3d(args...;mask,backend,precision)
        end
        data=-1. .- [0x1p50,0x1p-10,-0x1p50]
        for ix in ([1,2,3],[2,1,3],[1,3,2],[2,3,1],[3,1,2],[3,2,1])
            r=shot([p,p,p],data[ix])
            @test r.misfit ≈ 0x1p100 rtol=4eps()
            @test only(r.gradient.eps_inf)==0x1p-12
            @test only(r.gradient.sigma)==0x1p-11
        end
        # Even two terms need to be summed before rounding to Float32.
        pair=shot([p,p],-1. .- [0x1p30+0x1p-10,-0x1p30])
        @test only(pair.gradient.eps_inf)==0x1p-12
        # Two cancelling pairs can also swallow the low part of a
        # compensated sum. Form all five observations without rounding.
        nested=setprecision(BigFloat,160) do
            big(-1.) .- [0x1p50,0x1p-10,0x1p-80,-0x1p50,-0x1p-10]
        end
        r=shot(fill(p,5),nested)
        @test r.misfit ≈ 0x1p100 rtol=4eps()
        @test only(r.gradient.eps_inf)==0x1p-82
        @test only(r.gradient.sigma)==0x1p-81
        # A different component at the same node has zero derivative here.
        # Reverse both field and residual in the second, weighted shot.
        obs=reshape([data[1],-1.,data[2],data[3]],1,4)
        for keep_forward_bytes in (0,100000)
            fit=run_fwi3d(g,m,[p,p],[p,q,p,p],[[1.],[-1.]],[obs,-obs],mask;
                           gradient_backend,backend,precision,keep_forward_bytes,shot_weights=[1.,4.],
                           param_type=:material,max_iter=0,verbose=false)
            @test only(fit.loss_history) ≈ 5*0x1p100 rtol=4eps()
            @test fit.gradient==5 .* [0x1p-12,0x1p-11]
        end
    end
end

function test_float32_seed_range3d(backend)
    @testset "Weak and strong 3D channels in a Float32 shot on $backend" begin
        g=YeeGrid3D(5,5,5;spacing=1.,dt=4eps0)
        p=YeePoint3D(3,3,3,:Ey)
        q=YeePoint3D(3,3,3,:Hz)
        m=DebyeModel3D(4.,0.)
        mask=falses(size(g))
        mask[3,3,3]=true
        # At the source, E1=-a and E2=(1-z)E1 from the four curl terms.
        # Each field is finite even when their sum would overflow Float32.
        peak32 = Float64(floatmax(Float32))
        large = gradient3d(g,m,p,[p],[peak32],zeros(1,1);mask,backend,precision=Float32)
        @test only(large.gradient.eps_inf) ≈ -peak32^2/4 rtol=4eps(Float32)
        @test only(large.gradient.sigma) ≈ -peak32^2/2 rtol=4eps(Float32)
        a, z = .75peak32, 16eps0/mu0
        pair = gradient3d(g,m,p,[p],[a,0.],zeros(2,1);mask,backend,precision=Float32)
        # Differentiate both time steps, including the conductivity in ca.
        de = -a^2/4*(1+(1-z)*(1-2z))
        ds = -a^2/2*(1+(1-z)*(3-2z))
        @test only(pair.gradient.eps_inf) ≈ de rtol=16eps(Float32)
        @test only(pair.gradient.sigma) ≈ ds rtol=16eps(Float32)

        # H is independent of the first impressed current. E=-a gives
        # two normal gradients, even with a much larger magnetic residual.
        a=0x1p-50
        # The normalized permittivity product crosses floatmin just
        # above 2^24. At 2^75 it rounds to zero before rescaling.
        for peak in (0x1p24,0x1p25,0x1p75,0x1p120)
            shot=gradient3d(g,m,p,[p,q],[a],[0. peak];mask,backend,precision=Float32)
            @test shot.misfit == peak^2/2
            @test only(shot.gradient.eps_inf) == -a^2/4
            @test only(shot.gradient.sigma) == -a^2/2
        end

        # An active high-cb neighbor cannot influence the first source
        # sample. At the source cb=2^-64 and the drive gives E1=-1.
        gsmall = YeeGrid3D(5,5,5;spacing=1.,dt=4eps0*0x1p-64)
        epsmap = fill(4.,size(gsmall))
        epsmap[2,2,2] = 0x1p-104
        contrast = gradient3d(gsmall,DebyeModel3D(epsmap,0.),p,[p],[0x1p64],
                              zeros(1,1);mask,backend,precision=Float32)
        @test only(contrast.gradient.eps_inf) == -.25
        @test only(contrast.gradient.sigma) == -0x1p-65

        # Only the first drive reaches the neighbor by step two. The
        # larger second drive contributes solely to the source residual.
        neighbor = YeePoint3D(4,3,3,:Ey)
        chosen = falses(size(g))
        chosen[4,3,3] = true
        dispersed = gradient3d(g,m,p,[p,neighbor],[0x1p-105,0x1p125],zeros(2,2);
                               mask=chosen,backend,precision=Float32)
        # One magnetic and one electric update before the material product.
        arrival = 0x1p-105*(4eps0/mu0)
        @test only(dispersed.gradient.eps_inf) ≈ -arrival^2/4 rtol=8eps(Float32)
        @test only(dispersed.gradient.sigma) ≈ -arrival^2/2 rtol=8eps(Float32)

        # The first sample in the same trace precedes the weak arrival.
        later=gradient3d(g,m,p,[p],[0.,a],reshape([0x1p75,0.],2,1);mask,backend,precision=Float32)
        @test only(later.gradient.eps_inf) == -a^2/4
        @test only(later.gradient.sigma) == -a^2/2
        # A matched second drive at floatmax must leave the first seed
        # alone. The first field is normal before any history rescaling.
        tiny = Float64(floatmin(Float32))
        pulse = [tiny,Float64(floatmax(Float32))]
        tail = Float64.(forward3d(g,m,p,[p],pulse;backend,precision=Float32))
        tail[1] = 1.
        first_only = gradient3d(g,m,p,[p],pulse,tail;mask,backend,precision=Float32)
        @test only(first_only.gradient.eps_inf) == -tiny/4
        @test only(first_only.gradient.sigma) == -tiny/2

        # The padded corner has no active edge. Its large cb must not
        # set a scale that erases normal derivatives at the source.
        for cb in (1.,0x1p-64)
            local_grid = YeeGrid3D(5,5,5;spacing=1.,dt=4eps0*cb)
            material = fill(4.,size(local_grid))
            material[end,end,end] = 0x1p-120*cb
            shot = gradient3d(local_grid,DebyeModel3D(material,0.),p,[p],[inv(cb)],
                              zeros(1,1);mask,backend,precision=Float32)
            @test only(shot.gradient.eps_inf) == -.25
            @test only(shot.gradient.sigma) == -cb/2
        end

        # A later, exactly matched unit drive carries no cotangent.
        matched=Float64.(forward3d(g,m,p,[p,q],[a,1.];backend,precision=Float32))
        matched[1,:] .= (0.,0x1p70)
        early=gradient3d(g,m,p,[p,q],[a,1.],matched;mask,backend,precision=Float32)
        @test only(early.gradient.eps_inf) == -a^2/4
        @test only(early.gradient.sigma) == -a^2/2

        # A strong source residual at n=1 has zero derivative ten cells
        # away. The first arrival at that voxel takes ten +x steps.
        h, distance = .01, 10
        grid = YeeGrid3D(5+distance,5,5;spacing=h,dt=eps0)
        far = YeePoint3D(3+distance,3,3,:Ey)
        region = falses(size(grid))
        region[3+distance,3,3] = true
        pulse = [-4h^3;zeros(distance)]
        traces = Float64.(forward3d(grid,m,p,[p,far],pulse;backend,precision=Float32))
        traces[1,1] -= 0x1p40
        traces[end,2] = 0.
        # The drive gives unit Ey and each step contributes dt²/(4ε₀μ₀h²).
        # Roundoff enters ten field updates and the local material product.
        field = (eps0/(4mu0*h^2))^distance
        expected = -field^2 .* [.25,.125]
        mixed = gradient3d(grid,m,p,[p,far],pulse,traces;mask=region,backend,precision=Float32)
        @test only(mixed.gradient.eps_inf) ≈ expected[1] rtol=32eps(Float32)
        @test only(mixed.gradient.sigma) ≈ expected[2] rtol=32eps(Float32)
        for bytes in (0,10000)
            f = run_fwi3d(grid,m,[p],[p,far],[pulse],[traces],region;param_type=:material,
                          keep_forward_bytes=bytes,max_iter=0,verbose=false,shot_weights=[4.],
                          backend,precision=Float32)
            @test f.gradient ≈ 4expected rtol=32eps(Float32)
        end

        # A seed scale chosen for the first sample must not overflow
        # the conductivity product at the later, unit-amplitude sample.
        wide = YeeGrid3D(5,5,5;spacing=1e12)
        drive = [0x1p-105,1.] .* (4eps0*prod(wide.spacing)/wide.dt)
        result = gradient3d(wide,m,p,[p],drive,zeros(2,1);mask,backend,precision=Float32)
        # The first sample affects the second by less than one Float32 ULP.
        @test only(result.gradient.eps_inf) ≈ -.25 rtol=8eps(Float32)
        @test only(result.gradient.sigma) ≈ -wide.dt/(8eps0) rtol=8eps(Float32)

        # A fixed tangential edge and the first H sample contribute zero
        # to the gradient. The pole history must survive both transposes.
        model=DebyeModel3D(4.,0.;strengths=1.,relaxation_times=2g.dt)
        rx=[p,q,YeePoint3D(1,3,3,:Ey)]
        wave=[1.,0.,0.,0.]
        data=zeros(4,3)
        fit(bytes) = run_fwi3d(g,model,[p],rx,[wave],[data],mask;param_type=:material,
                              keep_forward_bytes=bytes,max_iter=0,verbose=false,
                              shot_weights=[4.],backend,precision=Float32)
        reference=fit(0).gradient
        @test all(!iszero,reference)
        data[1,2:3] .= (0x1p300,0x1p140)
        for bytes in (0,10000)
            @test fit(bytes).gradient == reference
        end
    end
end

function test_inverse3d_backend(backend;precision=GPRADFWI._field_precision(backend))
    test_collocated3d(backend,precision)
    if isnothing(backend) && precision===Float64
        test_collocated3d(nothing,Float32)
        test_collocated3d(nothing,Float64,:enzyme)
    end
    @testset "3D discrete transpose $backend, $precision" begin
        (;grid,model,truth,mask,rx,w,source)=inverse3d_fixture()
        obs=forward3d(grid,truth,source,rx,w)
        loss(m)=.5sum(abs2,forward3d(grid,m,source,rx,w)-obs)
        r=gradient3d(grid,model,source,rx,w,obs;mask,pole_gradients=true,backend,precision)
        tol=precision===Float64 ? 2e-6 : 3e-4
        @test r.misfit ≈ loss(model) rtol=tol
        rows=(r.gradient.eps_inf,r.gradient.sigma,r.gradient.strengths...,r.gradient.relaxation_times...)
        cells=findall(mask)
        # A survey replay at its generating model has exactly zero residual,
        # including on Float32 devices. Exercise scalar, tabulated and dense
        # material storage. Equal coefficients at two voxels still have
        # independent physical derivatives (checked below).
        heterogeneous=reshape(collect(range(2.8,3.6;length=prod(size(grid)))),size(grid))
        continuous=DebyeModel3D(heterogeneous,.004;strengths=model.strengths,relaxation_times=model.relaxation_times)
        for m in (DebyeModel3D(3.1,.004),model,continuous)
            expected=forward3d(grid,m,source,rx,w;backend,precision)
            same=gradient3d(grid,m,source,rx,w,expected;mask,backend,precision)
            @test iszero(same.misfit)
            @test all(iszero,same.gradient.eps_inf) && all(iszero,same.gradient.sigma)
        end
        for (field,adjoint) in pairs(rows)
            fd=[inverse3d_fd(model,field,I,loss) for I in cells]
            @test norm(fd)>0
            @test norm(adjoint-fd)/norm(fd)<tol
            @test all(isapprox.(adjoint,fd;rtol=tol,atol=tol*1e-4*norm(fd)))
        end
        bytes=3*count(mask)*(length(w)+1)*sizeof(precision)
        @test r.stats.electric_tape_bytes==bytes
        @test r.stats.polarization_tape_bytes==2bytes
        fixed=gradient3d(grid,model,source,rx,w,obs;mask,backend,precision)
        @test fixed.gradient.eps_inf ≈ r.gradient.eps_inf rtol=tol
        @test fixed.gradient.sigma ≈ r.gradient.sigma rtol=tol
        @test isempty(fixed.gradient.strengths) && isempty(fixed.gradient.relaxation_times)
        @test fixed.stats.polarization_tape_bytes==0
        # Isolate the magnetic residual from electric channels with much larger units.
        magnetic=vcat(rx[5:7],rx[5:5])
        for c in (:Ex,:Ey,:Ez)
            s=YeePoint3D(3,3,3,c)
            observed=forward3d(grid,truth,s,magnetic,w)
            objective(m)=.5sum(abs2,forward3d(grid,m,s,magnetic,w)-observed)
            q=gradient3d(grid,model,s,magnetic,w,observed;mask,backend,precision)
            f=map(I->inverse3d_fd(model,1,I,objective),cells)
            @test norm(f)>0
            @test norm(q.gradient.eps_inf-f)/norm(f)<tol
        end
        # Ragged two-shot joint inversion, with an independent training-loss evaluation.
        s2=YeePoint3D(4,3,3,:Ey)
        receivers=[rx,[rx[3],rx[1],rx[6],rx[3]]]
        sources=[source,s2]
        waves=[w,w[1:end-7]]
        target_eps=copy(model.eps_inf); target_eps[mask].+=.45
        target_sigma=copy(model.sigma); target_sigma[mask].+=.0015
        target=DebyeModel3D(target_eps,target_sigma;strengths=model.strengths,relaxation_times=model.relaxation_times)
        data=forward3d_survey(grid,target,sources,receivers,waves)
        weights=[.7,1.2]
        fwi=run_fwi3d(grid,model,sources,receivers,waves,data,mask;param_type=:both,backend,precision,
                      eps_scale=1.,sigma_scale=.006,shot_weights=weights,max_iter=7,verbose=false)
        @test fwi.n_iter>0
        @test last(fwi.loss_history)<.1first(fwi.loss_history)
        @test all(diff(fwi.loss_history).<0)
        predicted=forward3d_survey(grid,fwi.model,sources,receivers,waves)
        independent=sum(weights[k]*sum(abs2,predicted[k]-data[k])/2 for k in eachindex(data))
        @test last(fwi.loss_data_history) ≈ independent rtol=(precision===Float64 ? 1e-10 : .003)
        @test fwi.eps_inf_est[.!mask]==model.eps_inf[.!mask]
        @test fwi.sigma_est[.!mask]==model.sigma[.!mask]
        @test fwi.model.strengths==model.strengths
        @test length(fwi.x)==2count(mask)
        # The longer active shot has fewer receivers. The larger, zero-weight
        # gather is excluded from both the objective and the shared workspace.
        mixed_sources=[source,s2,source]
        mixed_rx=[rx[1:2],rx,rx]
        mixed_w=[w[1:13],w[1:7],w]
        mixed_data=forward3d_survey(grid,truth,mixed_sources,mixed_rx,mixed_w;backend,precision)
        baseline=forward3d_survey(grid,model,mixed_sources,mixed_rx,mixed_w;backend,precision)
        weights3=[.7,1.2,0.]
        expected=sum(weights3[k]*sum(abs2,Float64.(baseline[k])-mixed_data[k])/2 for k in 1:2)
        fit3=run_fwi3d(grid,model,mixed_sources,mixed_rx,mixed_w,mixed_data,mask;
                       backend,precision,shot_weights=weights3,max_iter=0,verbose=false)
        @test expected>0 && isapprox(only(fit3.loss_data_history),expected;rtol=2e-13)
        # A face-normal source at index 1 is an updated edge. Tangential
        # receivers on that face are prescribed zero, even with a nonzero residual.
        face=YeePoint3D(1,3,3,:Ex)
        face_rx=[face,YeePoint3D(1,3,3,:Ey),YeePoint3D(1,4,3,:Hz)]
        region=falses(size(grid)); region[1,3,3]=true
        nd=DebyeModel3D(5.1,.005)
        inst=DebyeModel3D(3.1,.005;strengths=2.,relaxation_times=0.)
        d=forward3d(grid,nd,face,face_rx,w); d[:,2].=1
        nd_adj=gradient3d(grid,nd,face,face_rx,w,.91d;mask=region,backend,precision)
        inst_adj=gradient3d(grid,inst,face,face_rx,w,.91d;mask=region,backend,precision)
        @test nd_adj.gradient.eps_inf ≈ inst_adj.gradient.eps_inf rtol=tol
        @test nd_adj.gradient.sigma ≈ inst_adj.gradient.sigma rtol=tol
        clean=copy(d); clean[:,2].=0
        known=gradient3d(grid,nd,face,face_rx,w,.91clean;mask=region,backend,precision)
        @test nd_adj.gradient.eps_inf ≈ known.gradient.eps_inf rtol=tol
        @test nd_adj.misfit-known.misfit ≈ .5length(w)*.91^2 rtol=tol
    end
end

function test_inverse3d_controls()
    @testset "3D source balance, instantaneous material and regularization" begin
        # At the initially quiescent source edge, the first field and derivatives
        # follow directly from the integrated local Ampere balance, including J.
        g=YeeGrid3D(7,6,5;spacing=(.02,.014,.015),npml=0)
        s=YeePoint3D(3,3,3,:Ez)
        rx=[s,s]
        m=DebyeModel3D(3.5,.007;strengths=(2.,),relaxation_times=(0.,))
        w=[1.6e-6]
        d=reshape([.04,-.02],1,2)
        mask=falses(size(g)); mask[3,3,3]=true
        r=gradient3d(g,m,s,rx,w,d;mask)
        A=eps0*(3.5+2.)+g.dt*.007/2
        field=-(g.dt/A)*w[1]/prod(g.spacing)
        residual=sum(field.-d)
        @test r.misfit ≈ .5sum(abs2,field.-d) rtol=1e-13
        @test only(r.gradient.eps_inf) ≈ -eps0/A*field*residual rtol=1e-13
        @test only(r.gradient.sigma) ≈ -.5g.dt/A*field*residual rtol=1e-13
        @test_throws DomainError gradient3d(g,m,s,rx,w,d;mask,pole_gradients=true)
        @test_throws ArgumentError gradient3d(g,m,s,rx,w,d;mask=falses(size(g)))
        @test_throws DimensionMismatch gradient3d(g,m,s,rx,w,zeros(1,3);mask)
        @test_throws ArgumentError gradient3d(g,m,s,rx,w,fill(NaN,1,2);mask)
        @test_throws ArgumentError gradient3d(g,m,YeePoint3D(3,3,3,:Hy),rx,w,d;mask)
        # A residual beyond the Float32 range is scaled by a power of two before the
        # Float32 transpose; the gradient agrees with the Float64 one to Float32 accuracy.
        far32 = gradient3d(g,m,s,rx,w,fill(1e100,1,2);mask,precision=Float32)
        far64 = gradient3d(g,m,s,rx,w,fill(1e100,1,2);mask)
        @test only(far32.gradient.eps_inf) ≈ only(far64.gradient.eps_inf) rtol=1e-5
        @test only(far32.gradient.sigma) ≈ only(far64.gradient.sigma) rtol=1e-5
        # The weights of the pole gradients multiply the stored fields. Those of the relaxation
        # time are of the order of strength/tau and overflowed Float32 for fields of 1e29 V/m
        # and more; those of a slow pole are of the order of dt/tau and fell into the subnormal
        # range for small fields, which the native loops flush to zero. Each gradient entry
        # carries its own power of two, restored in Float64, so both ends agree with Float64.
        lg=YeeGrid3D(10,9,8;spacing=(.012,.010,.011),npml=(2,1,2))
        lsrc=YeePoint3D(5,5,4,:Ey)
        lrx=[YeePoint3D(3,4,5,:Ex),YeePoint3D(7,6,5,:Hy),YeePoint3D(5,2,3,:Ez)]
        la=(pi*.06/lg.dt.*(((1:40).-.5).*lg.dt.-16lg.dt)).^2
        lmodel=DebyeModel3D(3.,.004;strengths=(fill(1.2,size(lg)),fill(.8,size(lg))),
                            relaxation_times=(fill(3lg.dt,size(lg)),fill(3000lg.dt,size(lg))))
        ltruth=DebyeModel3D(3.4,.003;strengths=(1.,1.),relaxation_times=(4lg.dt,2500lg.dt))
        lmask=falses(size(lg)); lmask[3:8,3:7,3:6].=true
        for scale in (1e-35,1.,1e24,1e28), backend in (nothing,KA.CPU())
            lw=scale.*(1 .-2 .*la).*exp.(-la)
            lobs=forward3d(lg,ltruth,lsrc,lrx,lw)
            wide=gradient3d(lg,lmodel,lsrc,lrx,lw,lobs;mask=lmask,pole_gradients=true,backend,precision=Float64)
            narrow=gradient3d(lg,lmodel,lsrc,lrx,lw,lobs;mask=lmask,pole_gradients=true,backend,precision=Float32)
            for pole in 1:2
                @test narrow.gradient.relaxation_times[pole] ≈ wide.gradient.relaxation_times[pole] rtol=1e-4
                @test narrow.gradient.strengths[pole] ≈ wide.gradient.strengths[pole] rtol=1e-4
            end
        end
        @test_throws ArgumentError run_fwi3d(g,m,[s],rx,[w],[d],mask;max_iter=0,shot_weights=[0.])
        @test_throws ArgumentError run_fwi3d(g,m,[s],rx,[w],[d],mask;gradient_backend=:enzyme,precision=Float32)
        @test_throws DomainError run_fwi3d(g,m,[s],rx,[w],[d],mask;lower_bound=4.)
        # A face-neighbor gradient integral weights each axis by voxel volume / h^2.
        q=inverse3d_fixture()
        data=forward3d(q.grid,q.truth,q.source,q.rx,q.w)
        e=copy(q.model.eps_inf); t=copy(q.model.sigma)
        for (i,I) in pairs(findall(q.mask))
            e[I]+=i/7; t[I]+=.0007i
        end
        start=DebyeModel3D(e,t;strengths=q.model.strengths,relaxation_times=q.model.relaxation_times)
        le,ls=1.3,4e4
        solution=run_fwi3d(q.grid,start,[q.source],q.rx,[q.w],[data],q.mask;param_type=:both,
                           lambda=le,lambda_sigma=ls,max_iter=0,verbose=false)
        x=solution.x
        function objective(z)
            re,rs=copy(e),copy(t); re[q.mask]=z[1:2:end]; rs[q.mask]=z[2:2:end]
            state=DebyeModel3D(re,rs;strengths=q.model.strengths,relaxation_times=q.model.relaxation_times)
            val=.5sum(abs2,forward3d(q.grid,state,q.source,q.rx,q.w)-data)
            c=CartesianIndex(3,3,3)
            for (axis,a) in enumerate((CartesianIndex(1,0,0),CartesianIndex(0,1,0),CartesianIndex(0,0,1)))
                val+=prod(q.grid.spacing)/q.grid.spacing[axis]^2*(le*(re[c]-re[c+a])^2+ls*(rs[c]-rs[c+a])^2)
            end
            val
        end
        @test only(solution.loss_history) ≈ objective(x) rtol=1e-12
        fd=fd_gradient(objective,x;h=2e-5,scales=repeat([3.,.005],count(q.mask)))
        @test only(solution.grad_norm_history) ≈ norm(fd) rtol=2e-6
        for kind in (:eps_inf,:sigma)
            sol=run_fwi3d(g,m,[s],rx,[w],[d],mask;param_type=kind,max_iter=1,verbose=false)
            @test length(sol.x)==1 && all(isfinite,sol.loss_history)
        end
    end
end

@testset "Regularization edges use only selected voxels" begin
    grid = YeeGrid3D(32,26,23;spacing=(.010,.011,.012))
    mask = falses(size(grid))
    mask[7:26,7:20,6:17] .= true
    mask[9:3:25,9:13,7:2:12] .= false
    # Adjacent linear indices across a row or plane boundary are not neighbors.
    mask[end,1,1] = mask[1,2,1] = mask[1,end,2] = mask[1,1,3] = true
    sites = findall(mask)
    index = Dict(I => k for (k,I) in enumerate(sites))
    expected = Tuple{Int,Int,Float64}[]
    for (a,I) in enumerate(sites), (j,v) in enumerate((CartesianIndex(1,0,0),
            CartesianIndex(0,1,0),CartesianIndex(0,0,1)))
        b = get(index,I+v,0)
        b > 0 && push!(expected,(a,b,prod(grid.spacing)/grid.spacing[j]^2))
    end
    cells = GPRADFWI._r3_mask_cells(grid,mask)
    edges() = GPRADFWI._r3_edges(grid,mask,cells)
    @test edges() == expected
    # Allow four tuples per cell for three forward edges and allocator rounding.
    @test (@allocated edges()) < 4length(cells)*sizeof(eltype(expected))
end

function test_device_inputs3d(backend)
    @testset "3D device-resident survey inputs $backend" begin
        g=YeeGrid3D(7,8,9;spacing=.012,npml=1)
        m=DebyeModel3D(3.,.007)
        s=YeePoint3D(3,4,4,:Ez)
        rx=[s,YeePoint3D(4,5,5,:Hx)]
        w=Float32[1e-6,-2e-6,1e-6,0,0,0]
        mask=falses(size(g))
        mask[3,4,4]=true
        on_device(x)=copyto!(KA.allocate(backend,eltype(x),size(x)),Array(x))
        dw=on_device(w)
        @test_throws DomainError forward3d(YeeGrid3D(7,7,7;spacing=.01),DebyeModel3D(1.,0.),
                                           s,[s],[3e32];backend,precision=Float32)
        host=forward3d(g,m,s,rx,w;backend,precision=Float32)
        @test forward3d(g,m,s,rx,dw;backend,precision=Float32) == host
        data=host .+ .01f0
        dm,dd=on_device(mask),on_device(data)
        for (f,kw) in ((gradient3d,(;backend,precision=Float32)),(ad_gradient3d,(;)))
            reference=f(g,m,s,rx,w,data;mask,kw...)
            got=f(g,m,s,rx,dw,dd;mask=dm,kw...)
            @test got.misfit == reference.misfit
            @test got.gradient == reference.gradient
        end
        fit=run_fwi3d(g,m,[s],rx,[dw],[dd],dm;param_type=:both,backend,precision=Float32,
                      max_iter=0,verbose=false)
        @test only(fit.loss_history) ≈ 0.5sum(abs2,Float64.(host)-data) rtol=1e-7
    end
end

if abspath(PROGRAM_FILE)==@__FILE__
    test_inverse3d_backend(nothing)
    test_inverse3d_controls()
end

@testset "3D adjoint surveys accumulate the shared shot gradient before reuse" begin
    grid = YeeGrid3D(14,12,10;spacing=.01,npml=2)
    mask = trues(size(grid))
    model = DebyeModel3D(4.,.006;strengths=(.7,1.2),relaxation_times=(1.3e-10,2.1e-10))
    source = YeePoint3D(2,3,4,:Ez)
    rx = [source,YeePoint3D(3,3,4,:Hy)]
    wave = [1e-6,-3e-7,0.,0.]
    obs = fill(.002,4,2)
    weights = [1.,.25,2.,.5,1.]
    solve(n,budget) = run_fwi3d(grid,model,fill(source,n),rx,fill(wave,n),fill(obs,n),mask;
        shot_weights=weights[1:n],param_type=:material,keep_forward_bytes=budget,max_iter=0,verbose=false)
    one = solve(1,0)
    many = solve(5,0)
    # Binary weights give the same rescaled derivatives up to summation roundoff.
    @test !iszero(one.gradient)
    @test many.gradient ≈ sum(weights)*one.gradient rtol=8eps(Float64)
    @test many.gradient == solve(5,typemax(Int)).gradient
    # With one reusable tape, four extra short shots need only their plans
    # and bookkeeping. Allow one six-channel gradient for those allocations.
    bytes(n) = @allocated solve(n,0)
    bytes(1)
    bytes(5)
    @test bytes(5)-bytes(1) < sizeof(one.gradient)
end

@testset "Float32 material surveys reuse the converted shot gradient" begin
    grid = YeeGrid3D(14,12,10;spacing=.01,npml=2)
    mask = trues(size(grid))
    model = DebyeModel3D(4.,.006;strengths=(.7,1.2),relaxation_times=(1.3e-10,2.1e-10))
    p = YeePoint3D(2,3,4,:Ez)
    rx = [p,YeePoint3D(3,3,4,:Hy)]
    w = [1e-6,-3e-7,0.]
    y = fill(.002,3,2)
    weights = [.5,2.,0.,.25,1.,.125]
    solve(n,budget) = run_fwi3d(grid,model,fill(p,n),rx,fill(w,n),fill(y,n),mask;
        shot_weights=weights[1:n],param_type=:material,precision=Float32,
        keep_forward_bytes=budget,max_iter=0,verbose=false)
    single, many = solve(1,0), solve(6,0)
    # Exact binary weights. Check every parameter separately since tau
    # derivatives have a much larger numerical scale.
    for j in 1:6
        ref = single.gradient[j:6:end]
        @test !iszero(ref)
        @test many.gradient[j:6:end] ≈ (sum(weights)/weights[1])*ref rtol=8eps(Float64)
    end
    @test many.gradient == solve(6,typemax(Int)).gradient
    # Four extra active shots with one tape require no new gradient payload.
    bytes(n) = @allocated solve(n,0)
    bytes(1)
    bytes(6)
    @test bytes(6)-bytes(1) < 2sizeof(single.gradient)
end

@testset "A later magnetic residual cannot erase an earlier 3D source derivative" begin
    grid = YeeGrid3D(5,5,5;spacing=1.,dt=4eps0)
    model = DebyeModel3D(4.,0.)
    p = YeePoint3D(3,3,3,:Ey)
    q = YeePoint3D(2,2,2,:Hx)
    mask = falses(size(grid))
    mask[3,3,3] = true
    # No field reaches q in two steps. E1 = -4a/(eps_inf + 2sigma).
    # Its residual rounds to -1/a. The large second pulse is fitted.
    mode = get_zero_subnormals()
    for (a,b) in ((0x1p-120,0x1p125),(0x1p-126,0x1p127))
        wave = [a,b]
        @test forward3d(grid,model,p,[p,q],wave;precision=Float32) == [-a 0.; -b 0.]
        for remote in (0.,1.)
            data = [inv(a) 0.; -b remote]
            shot = gradient3d(grid,model,p,[p,q],wave,data;mask,precision=Float32)
            @test only(shot.gradient.eps_inf) == -.25
            @test only(shot.gradient.sigma) == -.5
            for budget in (0,1<<20)
                fit = run_fwi3d(grid,model,[p],[p,q],[wave],[data],mask;param_type=:material,
                              max_iter=0,precision=Float32,keep_forward_bytes=budget,verbose=false)
                @test fit.gradient == [-.25,-.5]
            end
            @test get_zero_subnormals() == mode
        end
    end
end

@testset "Native hand sweeps share the electric CPML strips" begin
    for width in ((0,0,0),(0,2,1),(4,3,5)), T in (Float32,Float64)
        g = YeeGrid3D(9,7,11;spacing=(.01,.013,.018),npml=width)
        dims = size(g)
        buf = GPRADFWI._r3_shared_workspace(g,GPRADFWI.KA.CPU(),1,T,2,1,Val(true))
        # One extra plane at the inner edge of each active electric layer.
        area(a) = prod(dims) ÷ dims[a]
        bytes(extra) = sizeof(T)*sum(4*(width[a]+extra*(width[a]>0))*area(a) for a in 1:3)
        @test sum(sizeof,buf.state.psiE) == bytes(1)
        @test sum(sizeof,buf.state.psiH) == bytes(0)
        @test !hasproperty(buf.transpose,:te)
        # A driven edge in the layers and unequal shot lengths expose stale memories.
        p = YeePoint3D(2,2,2,:Ey)
        m = DebyeModel3D(4.,.005;strengths=1.,relaxation_times=3g.dt)
        mask = falses(dims)
        mask[2:3,2,2] .= true
        w = [1e-6,0.,-1e-6,zeros(6)...]
        data = [zeros(9,1),zeros(4,1)]
        args = (g,m,[p,p],[p],[w,w[1:4]],data,mask)
        fit(n) = run_fwi3d(args...;param_type=:material,precision=T,keep_forward_bytes=n,
                           max_iter=0,verbose=false)
        kept, replayed = fit(typemax(Int)), fit(0)
        @test kept.gradient == replayed.gradient
        @test kept.loss_history == replayed.loss_history
        @test all(isfinite,kept.gradient) && !iszero(kept.gradient)
    end
end
