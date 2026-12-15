using GPRADFWI, Test, LinearAlgebra
import KernelAbstractions

@testset "Inclusion Jacobian resolves a field much smaller than the host field" begin
    cfg = create_config(nx=7,ny=7,npml=0,nt=1,dx=.01,fc=5e8,src_ix=4,src_iy=4,
                        rx_ix_list=[4],rx_iy=4)
    mask = falses(7,7); mask[4,4] = true
    e = fill(2.,7,7); z = zero(e)
    pulse = [1e-4]
    for (target,scale) in ((2e7,4.),(1e15,1e15),(2e18,2e18))
        image = copy(e); image[mask] .= target
        y = run_forward!(cfg,image,z,z,z,pulse)
        scales = (scale,4.,.3e-9,.005)
        fit = fit_dispersive_inclusion([cfg],[y],[pulse],e,z,z,z,mask,image;
            fixed_support=mask,fit_poles=false,scales,iterations=1,refinement_steps=0,sigma_profile=(.01,),
            bounds=((1.,3e18),(.05,30.),(.05e-9,2e-9),(0.,.08)))
        # The sole singular value is the norm of the two scaled derivatives
        # of the first electric sample, proportional to 1/(ε + σ dt/(2 ε₀)).
        expected = abs(only(y))*hypot(scales[1],cfg.dt*scales[4]/(2eps0))/target
        @test fit.material_rank == 1
        @test only(fit.eps_inf_est[mask]) == fit.material[1]
        @test only(fit.sigma_est[mask]) == fit.material[4]
        # Truncation and rounding of the two nearly equal field samples.
        step = 2e-4*scale/target
        @test only(fit.singular_values) ≈ expected rtol=2step^2+8eps(Float64)/step
    end
end

@testset "Nonempty contrast classes seed the inclusion" begin
    host = fill(4.,11,11)
    mask = falses(size(host))
    mask[3:8,3:8] .= true
    cells = findall(mask)
    image = fill(12.,size(host))
    image[4,4:5] .= nextfloat(12.)
    # There is only one partition into two nonempty contrast classes.
    shape, material = GPRADFWI._inclusion_seed(image,host,cells,1.)
    @test shape[1:3] == [4.,4.5,sqrt(2/pi)]
    @test material == nextfloat(12.)

    # Equally populated contrasts 2, 3 and 4 give equal between-class
    # variance at both splits. The first threshold selects the top two levels.
    image[3:4,:] .= 6.
    image[5:6,:] .= 7.
    image[7:8,:] .= 8.
    shape, material = GPRADFWI._inclusion_seed(image,host,cells,1.)
    @test shape[1:3] == [6.5,5.5,sqrt(24/pi)]
    @test material == 7.5

    contrast = [abs(sin(i)) for i in 1:4096]
    GPRADFWI._inclusion_threshold(contrast)
    bytes = @allocated GPRADFWI._inclusion_threshold(contrast)
    @test bytes < 2sizeof(contrast)  # one reusable partition plus allocation overhead
end

@testset "Inclusion material and profile probes respect all shot CFL bounds" begin
    c = create_config(nx=9,ny=9,dx=.01,fc=5e8,npml=1,nt=1,
                      src_ix=4,src_iy=4,rx_iy=4,rx_ix_list=[4])
    slow = FDTDConfig(c.nx,c.ny,c.dx,c.dy,c.dt/2,c.nt,c.cpml,c.source,c.rx_ix,c.rx_iy)
    shots = [slow,c]
    waves = [[1e-4] for _ in shots]
    e = fill(4.,9,9)
    d,t,s = zero(e),zero(e),zero(e)
    mask = falses(size(e)); mask[4:5,4:5] .= true
    support = falses(size(e)); support[4,4] = true
    # After one current impulse the curls and old fields vanish. The local
    # constitutive denominator alone determines the receiver amplitude.
    signal(eps,strength,sigma) = [fill(only(w)*g.dt / (g.dx*g.dy) /
        (eps0*(eps+strength) + sigma*g.dt/2),1,1) for (g,w) in zip(shots,waves)]
    function fit(obs,low,high;fit_poles=false,profile=())
        return fit_dispersive_inclusion(shots,obs,waves,e,d,t,s,mask,e;
            fixed_support=support,fit_poles,sigma_profile=profile,iterations=1,
            bounds=((low,high),(.05,30.),(.05e-9,2e-9),(0.,.08)))
    end
    # The first unconstrained GN step would overshoot from 4 to below the
    # stability limit even though the true relative permittivity equals one.
    result = fit(signal(1.,0.,.004),.3,25.)
    @test result.material[1] ≈ 1. rtol=1e-7
    @test result.material[4] ≈ .004 rtol=1e-6
    @test last(result.history).loss < 1e-13*first(result.history).loss

    # Only the target cell has instantaneous polarization. Other search cells
    # would need a larger permittivity, but have zero occupancy in this fit.
    e[support] .= .4; d[support] .= .75
    obs = signal(.52,.75,.013)
    result = fit(obs,.25,.8;profile=(.013,))
    @test result.material[1] ≈ .52 rtol=1e-7
    @test result.material[4] ≈ .013 rtol=1e-6
    @test only(result.profile).loss < 1e-16
    @test result.eps_inf_est[mask .& .!support] == e[mask .& .!support]
    # A newly fitted positive-time pole loses that instantaneous contribution.
    @test_throws DomainError fit(obs,.25,.8;fit_poles=true)

    # Locate the discrete boundary via the forward inequality, independently
    # of the inversion's bisection. Only the longer time step imposes it.
    vacuum_dt = inv(c0*hypot(1/c.dx,1/c.dy))
    floor = (c.dt/vacuum_dt)^2
    while sqrt(prevfloat(floor))*vacuum_dt >= c.dt
        floor = prevfloat(floor)
    end
    while sqrt(floor)*vacuum_dt < c.dt
        floor = nextfloat(floor)
    end
    e[support] .= floor; d[support] .= 0.
    result = fit(signal(floor,0.,.011),.3,floor;profile=(.011,))
    @test result.material[1] == floor
    @test result.material[4] ≈ .011 rtol=1e-7
    @test result.material_rank == 1 && isinf(result.condition)
    @test only(result.profile).loss < 1e-16
    @test_throws DomainError fit(signal(floor,0.,0.),.3,prevfloat(floor))
end

@testset "Smooth inclusion in an instantaneous host" begin
    c = create_config(nx=13,ny=13,dx=.01,fc=5e8,npml=1,nt=1,
                      src_ix=5,src_iy=5,rx_iy=5,rx_ix_list=[5])
    e = fill(.7,13,13); d = ones(size(e)); t,s = zero(e),zero(e)
    mask = falses(size(e)); mask[4:9,4:9] .= true
    image = copy(e); image[5:7,5:7] .= 1.8
    wave = [1e-4]
    current_step = only(wave)*c.dt/(c.dx*c.dy)
    host_field = current_step/(eps0*1.7)
    fit = fit_dispersive_inclusion([c],[fill(host_field,1,1)],[wave],e,d,t,s,
        mask,image;iterations=1,widths=(1.,),refinement_steps=0)

    # The nine high-contrast cells center the initial circle at (6,6).
    # A fractional mixture keeps the instantaneous host's static response
    # and has just the target pole, with its strength scaled by occupancy.
    q = (1+tanh(sqrt(9/pi)-sqrt(2.)))/2
    mixed_eps = (1-q)*1.7 + q*1.8
    pole_drive = eps0*q*c.dt/(.05e-9+c.dt/2)
    mixed_field = current_step/(eps0*mixed_eps+pole_drive)
    @test first(fit.history).stage == :smooth
    @test first(fit.history).loss ≈ .5*(mixed_field-host_field)^2 rtol=2e-13
    @test fit.eps_inf_est[.!fit.support] == e[.!fit.support]
    @test fit.deps_est[.!fit.support] == d[.!fit.support]
    @test fit.tau_est[.!fit.support] == t[.!fit.support]
end

@testset "Stable subsets of a free inclusion search" begin
    c = create_config(nx=15,ny=15,dx=.01,fc=5e8,npml=1,nt=1,
                      src_ix=7,src_iy=7,rx_iy=7,rx_ix_list=[7])
    e = fill(4.,15,15); d = zero(e); t,s = zero(e),zero(e)
    d[5:9,5:9] .= 1.
    mask = falses(size(e)); mask[3:11,3:11] .= true
    image = copy(e); image[6:8,6:8] .= .6
    # A spurious stronger image feature lies outside the only region where
    # the requested inclusion permittivity can satisfy the shot CFL limit.
    image[10:11,10:11] .= 15.
    wave = [1e-4]; field = only(wave)*c.dt/(c.dx*c.dy*eps0*1.6)
    fit = fit_dispersive_inclusion([c],[fill(field,1,1)],[wave],e,d,t,s,mask,image;
        fit_poles=false,widths=(.5,),iterations=1,refinement_steps=0,
        bounds=((.4,.85),(.05,30.),(.05e-9,2e-9),(0.,.08)))
    @test fit.initial_geometry[1:2] == [7.,7.]
    @test fit.support[7,7] && all(.!fit.support .| (d .> 0))
    @test last(fit.history).loss < 1e-18
end

@testset "Four physical Debye gradients through checkpointed ADE" begin
    c = create_config(nx=19,ny=17,dx=.01,fc=400e6,npml=4,nt=75,src_ix=4,src_iy=6,
                      rx_iy=6,rx_ix_list=[3,4,8,4,13])
    w = zeros(c.nt)
    w[1:4] .= (1.,0.45,-0.6,-0.25)
    m = (fill(4.1,c.nx,c.ny),fill(2.3,c.nx,c.ny),fill(0.24e-9,c.nx,c.ny),
         fill(.003,c.nx,c.ny))
    mask = falses(c.nx,c.ny)
    mask[3:5,6] .= true
    truth = map(copy,m)
    for (mtrue, factor) in zip(truth,(1.3,1.4,1.25,0.75))
        mtrue[mask] .*= factor
    end
    d = run_forward!(c,truth...,w)
    function value(z)
        compute_misfit(run_forward!(c,z...,w),d)
    end
    b = debye_gradient(c,d,w,m...,mask; block_size=13)
    @test b.misfit ≈ value(m) rtol=1e-13
    for (field,(grad,base)) in enumerate(zip(values(b.gradient),m))
        for (j,I) in enumerate(findall(mask))
            plus,minus=map(copy,m),map(copy,m)
            h=1e-4*base[I]
            plus[field][I]+=h
            minus[field][I]-=h
            fd=(value(plus)-value(minus))/(2h)
            @test isapprox(grad[j],fd; rtol=2e-5)
        end
    end
    zeros_in_mask=copy(m[2])
    zeros_in_mask[mask].=0.0
    @test_throws DomainError debye_gradient(c,d,w,m[1],zeros_in_mask,m[3],m[4],mask)
    for ratio in (.39,.71,1.23)
        short = map(copy,m)
        short[3][mask] .= ratio*c.dt
        g = debye_gradient(c,d,w,short...,mask; block_size=12).gradient.tau
        for (k,I) in pairs(findall(mask))
            plus,minus=map(copy,short),map(copy,short)
            h=2e-5*short[3][I]
            plus[3][I]+=h
            minus[3][I]-=h
            @test g[k] ≈ (value(plus)-value(minus))/(2h) rtol=2e-6
        end
    end
    # A relaxation time whose square underflows is still positive. The scheme then treats
    # the pole as instantaneous, and the derivative with respect to that time is zero and
    # not 0*Inf. The other three gradients are those of the same model.
    for tiny in (1e-200,5e-324)
        fast = map(copy,m)
        fast[3][mask] .= tiny
        g = debye_gradient(c,d,w,fast...,mask; block_size=12).gradient
        @test all(iszero,g.tau)
        @test all(a -> all(isfinite,a),(g.eps_inf,g.deps,g.sigma))
        @test g.eps_inf ≈ checkpointed_gradient(fast[1][mask],c,d,w,fast...,mask; block_size=12).gradient rtol=1e-12
    end
end

@testset "Inclusion residual fitting avoids full zero targets" begin
    # The signal sets the stopping scale. The response already holds residuals.
    signal = ones(2048)
    buffer = fill(eps(),length(signal))
    fit() = GPRADFWI._fit_subset(_ -> buffer,signal,[1.],[1],[1.],[0.],[2.],1,1e-4,2e-4)
    p, history = fit()
    @test p == [1.]
    @test only(history) ≈ length(signal)*eps()^2/2
    # Allow the residual and fixed overhead below one trace.
    @test (@allocated fit()) < 2sizeof(signal)
    @test all(isone,signal) && all(==(eps()),buffer)
end

@testset "Inclusion residuals are formed before host subtraction or weighting" begin
    c = create_config(nx=8,ny=8,dx=.01,fc=400e6,npml=1,nt=1,src_ix=4,src_iy=4,
                      rx_iy=4,rx_ix_list=[4])
    w = [1e13]
    mask = falses(8,8)
    mask[4,4] = true
    bg = map(v -> fill(v,8,8), (1.,2.,.22e-9,.004))
    m = map(copy,bg)
    m[1][mask] .= 16.
    y = only(run_forward!(c,m...,w))
    @test y > 2.0^53 && only(run_forward!(c,bg...,w)) > 10y
    for sample in (Int64(y)+1, BigFloat(y)+.25, nextfloat(y))
        obs = fill(sample,1,1)
        delta = Float64(BigFloat(sample)-BigFloat(y))
        fit = fit_dispersive_inclusion([c],[obs],[w],bg...,mask,m[1];fixed_support=mask,
                                       fit_poles=false,shot_weights=[.75],sigma_profile=[.004])
        expected = (.75delta)^2/2
        @test first(fit.history).loss == expected
        @test only(fit.profile).loss == expected
    end
    # At the first update E = constant / denominator. The one-count
    # residual gives d(loss)/d(eps_inf) = E * eps0 / denominator.
    data = GPRADFWI._inclusion_observations(fill(Int64(y)+1,1,1))
    denominator = eps0*(16+4c.dt/(2*.22e-9+c.dt)) + .5c.dt*.004
    expected = y*eps0/denominator
    hand = GPRADFWI._inclusion_hand_gradient(c,data,w,m,mask)
    poles = debye_gradient(c,data,w,m...,mask)
    backend = KernelAbstractions.CPU()
    yd = only(run_forward!(backend,c,m...,w;precision=Float64))
    device_data = GPRADFWI._inclusion_observations(fill(Int64(yd)+1,1,1))
    device = device_gradient(backend,[16.,.004],c,device_data,w,m...,mask,:both;precision=Float64)
    @test hand[1] ≈ expected rtol=32eps()
    @test only(poles.gradient.eps_inf) ≈ expected rtol=32eps()
    @test device.gradient[1] ≈ yd*eps0/denominator rtol=32eps()
    @test poles.misfit == device.misfit == .5
    fine = BigInt(y) + 1 // (big(2)^300)
    wide = BigFloat(fine;precision=512)
    setprecision(32) do
        for a in (fine,wide)
            @test y - only(GPRADFWI._inclusion_observations(fill(a,1,1))) == -2.0^-300
        end
    end
    for a in (big"1e400",big"1e-400")
        @test_throws ArgumentError GPRADFWI._inclusion_observations(fill(a,1,1))
    end

    # With a field near -1/2, subtracting the rounded count first loses
    # the field. The difference rounds to -(2^53+2) before weighting.
    n = Int64(2)^53 + 1
    pulse = [-.5 / only(run_forward!(c,m...,[1.]))]
    field = only(run_forward!(c,m...,pulse))
    @test -1 < field < 0
    r = -(2.0^53+2)
    off_midpoint = big(n) + 1 // (big(1) << 320)
    @test 0.0 - only(GPRADFWI._inclusion_observations(fill(off_midpoint,1,1))) == r
    for sample in (n,BigFloat(n),off_midpoint)
        obs = fill(sample,1,1)
        fit = fit_dispersive_inclusion([c],[obs],[pulse],bg...,mask,m[1];fixed_support=mask,
                                       fit_poles=false,shot_weights=[.5],sigma_profile=[.004])
        @test first(fit.history).loss == only(fit.profile).loss == (.5r)^2/2
    end
    counts = GPRADFWI._inclusion_observations(fill(n,1,1))
    runs,ncells = GPRADFWI._hand_cell_runs(mask)
    shot = GPRADFWI._hand_shot_forward(c,counts,pulse,m...,runs,ncells)
    @test only(shot.residual) == r
    @test debye_gradient(c,counts,pulse,m...,mask).misfit == r^2/2
    for precision in (Float32,Float64)
        result = device_gradient(backend,[16.,.004],c,counts,pulse,m...,mask,:both;precision)
        @test result.misfit == r^2/2
    end
end

@testset "One boundary flip depends on fractions of a receiver spacing" begin
    configs = [create_config(nx=8,ny=8,dx=.01,fc=400e6,npml=1,nt=1,src_ix=i,src_iy=4,
                             rx_iy=4,rx_ix_list=[i,i]) for i in (3,6)]
    waves = [[2.0^45] for _ in configs]
    mask = falses(8,8)
    mask[2:7,2:7] .= true
    bg = map(v -> fill(v,8,8),(4.,2.,.22e-9,.004))
    bg[1][3,4] = nextfloat(6.)
    image = copy(bg[1])
    image[4:5,4:5] .= 6.
    host = run_forward_survey(configs,waves,bg...)
    flipped = copy(image)
    flipped[3,4] = 6.
    step = run_forward!(configs[1],flipped,bg[2:end]...,waves[1])[1,1] - host[1][1,1]
    @test step > 0
    obs = [BigFloat.(a) for a in host]
    obs[1][1,1] += 3step/8
    obs[1][1,2] += 7step/8
    for fit_poles in (false,true)
        r = fit_dispersive_inclusion(configs,obs,waves,bg...,mask,image;
                                     fit_poles,iterations=1,widths=(.01,),refinement_steps=1)
        @test first(r.history).loss ≈ 29step^2/64 rtol=8eps()
        @test last(r.history).stage == :boundary
        @test last(r.history).loss ≈ 13step^2/64 rtol=8eps()
        @test r.support[3,4] && count(r.support) == 5
    end
end

@testset "Boundary refinement uses the same samples as the trace fit" begin
    c = create_config(nx=8,ny=8,dx=.01,fc=400e6,npml=1,nt=14,src_ix=3,src_iy=3,
                      rx_iy=3,rx_ix_list=[3,4])
    wave = vcat(1.,zeros(c.nt-1))
    bg = (fill(4.,8,8),fill(2.,8,8),fill(.22e-9,8,8),fill(.004,8,8))
    init = copy(first(bg)); init[4:5,4:5] .= 6.
    mask = falses(8,8); mask[2:7,2:7] .= true
    obs = run_forward!(c,init,bg[2:end]...,wave)
    # This first sample cannot depend on the target. Its unit residual keeps
    # the fit from exiting before it calls the boundary gradient.
    obs[1,2] += 1.
    for fit_poles in (false,true)
        fit(d,w) = fit_dispersive_inclusion([c],[d],[w],bg...,mask,init;
                                            fit_poles,iterations=1,widths=(.5,),refinement_steps=1)
        for (d,w) in ((Float32.(obs),Float32.(wave)),(view(obs,:,:),view(wave,:)))
            baseline = fit(Matrix{Float64}(d),Vector{Float64}(w))
            result = fit(d,w)
            @test result.history == baseline.history
            @test result.material == baseline.material
            @test result.support == baseline.support
            @test last(result.history).loss >= 0.5
        end
    end
end

@testset "Profiled conductivity, trainable support and held-out traces" begin
    nx,ny=24,22
    shots = [create_config(;nx,ny,dx=.012,fc=f,npml=3,nt=115,src_ix=i,src_iy=5,
                           rx_iy=6,rx_ix_list=[5,9,12,15,19])
             for (i,f) in ((8,200e6),(16,650e6),(13,360e6))]
    sources = [vcat(zeros(5),[1.,.7,-.3,-.4],zeros(106)) .* cos.(collect(0:114).*c.dt.*(2pi*c.source.fc)) for c in shots]
    bg=(fill(4.,nx,ny),fill(2.,nx,ny),fill(.22e-9,nx,ny),fill(.004,nx,ny))
    mask=falses(nx,ny); mask[7:17,8:17].=true
    target=falses(nx,ny); target[10:12,10:12].=true
    truth=map(copy,bg)
    for (m,p) in zip(truth,(6.,3.3,.32e-9,.008))
        m[target].=p
    end
    obs=run_forward_survey(shots,sources,truth...)
    host=run_forward_survey(shots,sources,bg...)
    init=copy(bg[1]); init[9:12,10:12].+=1.0
    weights=[inv(norm(obs[k]-host[k])) for k in 1:2]
    fit(;kw...)=GPRADFWI.fit_dispersive_inclusion(shots[1:2],obs[1:2],sources[1:2],bg...,
                         mask,init;shot_weights=weights,iterations=4,kw...)
    r=fit(;fixed_support=target,sigma_profile=[.004])
    @test r.material ≈ [6.,3.3,.32e-9,.008] rtol=1e-5
    @test r.material[3] ≈ .32e-9 rtol=1e-5
    @test r.support == target
    @test 0 < r.sigma_independent_fraction <= 1
    @test length(r.singular_values)==4 && last(r.singular_values)>0
    @test only(r.profile).loss > last(r.history).loss+1e-8
    d=run_forward!(shots[3],r.eps_inf_est,r.deps_est,r.tau_est,r.sigma_est,sources[3])
    @test norm(d-obs[3])/norm(host[3]-obs[3]) < 1e-6
    f32=fit(;fixed_support=target,backend=KernelAbstractions.CPU(),precision=Float32,batch_size=2)
    @test all(isapprox.(f32.material,[6.,3.3,.32e-9,.008];rtol=.005))
    d32=run_forward!(shots[3],f32.eps_inf_est,f32.deps_est,f32.tau_est,f32.sigma_est,sources[3])
    @test norm(d32-obs[3])/norm(host[3]-obs[3]) < 5e-5
    s=fit(;widths=(.9,.32),refinement_steps=2)
    @test all(.!s.support .| mask)
    @test count(s.support .& target)/count(s.support .| target) > .7
    @test s.sigma_est == fill(bg[4][1],nx,ny) .+ s.support.*(s.material[4]-bg[4][1])
    @test last(s.history).loss < .12*first(s.history).loss
    # Here the best-ranked outline cell raises the loss eightfold while the
    # second-ranked cell alone halves it; nested best-ranked sets alone stop at
    # nine of thirteen support cells inside the target, with no boundary move.
    plain=map(copy,bg)
    for (m,p) in zip(plain,(6.,2.,.22e-9,.008))
        m[target].=p
    end
    plain_obs=run_forward_survey(shots[1:2],sources[1:2],plain...)
    plain_weights=[inv(norm(plain_obs[k]-host[k])) for k in 1:2]
    b=fit_dispersive_inclusion(shots[1:2],plain_obs,sources[1:2],bg...,mask,init;shot_weights=plain_weights,
                               fit_poles=false,iterations=3,refinement_steps=8,widths=(.9,.32))
    @test count(h->h.stage==:boundary && h.iteration==0,b.history) >= 2
    @test b.support == target
    # Identical residual weights must rank the same cells even when a
    # weight squared in the caller's integer type would wrap to zero.
    weighted_fit(a) = fit_dispersive_inclusion(shots[1:2],plain_obs,sources[1:2],bg...,mask,init;
        shot_weights=[a,a],fit_poles=false,iterations=3,refinement_steps=8,widths=(.9,.32))
    reference = weighted_fit(2.0^32)
    counts = weighted_fit(Int64(2)^32)
    @test any(h -> h.stage == :boundary,reference.history)
    @test counts.support == reference.support
    @test counts.history == reference.history
    @test counts.material == reference.material
    @test b.material[[1,4]] ≈ [6.,.008] rtol=1e-6
    @test_throws ArgumentError fit(;fixed_support=Int.(target))
    @test_throws ArgumentError fit(;sigma_profile=[-0.1])
    short=create_config(;nx,ny,dx=.012,fc=200e6,npml=3,nt=2,src_ix=11,src_iy=11,
                        rx_iy=11,rx_ix_list=[11])
    two=[1.,0.]
    obs2=run_forward!(short,truth...,two)
    sparse_fit=GPRADFWI.fit_dispersive_inclusion([short],[obs2],[two],bg...,mask,init;
                                        fixed_support=target,iterations=1)
    @test sparse_fit.material_rank < 4
    @test isinf(sparse_fit.condition)
    fixed_deps=zeros(nx,ny); fixed_deps[10,10]=2.2
    fixed_tau=zeros(nx,ny); fixed_tau[10,10]=.21e-9
    fixed_obs=run_forward_survey(shots[1:2],sources[1:2],truth[1],fixed_deps,fixed_tau,truth[4])
    fixed=fit_dispersive_inclusion(shots[1:2],fixed_obs,sources[1:2],bg[1],fixed_deps,fixed_tau,bg[4],
                        mask,init;fixed_support=target,fit_poles=false,sigma_profile=[.004],iterations=3)
    @test fixed.material[2:3] == [0.,0.]
    @test only(fixed.profile).material[2:3] == [0.,0.]
    @test fixed.deps_est == fixed_deps
    @test fixed.tau_est == fixed_tau
    disconnected=falses(nx,ny)
    disconnected[5:9,8:13].=true; disconnected[16:20,8:13].=true
    compact=falses(nx,ny); compact[6:8,9:11].=true
    seed=copy(bg[1]); seed[compact].+=2.; seed[17:19,9:11].+=1.75
    local_model=map(copy,bg)
    for (m,p) in zip(local_model,(6.,3.3,.32e-9,.008))
        m[compact].=p
    end
    scattered=run_forward_survey(shots[1:2],sources[1:2],local_model...)
    local_weights=[inv(norm(scattered[k]-host[k])) for k in 1:2]
    rlocal=fit_dispersive_inclusion(shots[1:2],scattered,sources[1:2],bg...,disconnected,seed;
                                   shot_weights=local_weights)
    @test rlocal.initial_geometry[1:2] == [7.,10.]
    @test any(rlocal.support)
    @test all(.!rlocal.support .| disconnected)
    @test count(rlocal.support .& compact)/count(rlocal.support .| compact)>0.65
end

@testset "A fully occupied cell takes its fitted material exactly" begin
    c = create_config(nx=8,ny=8,nt=7,dx=.01,fc=500e6,npml=1,src_ix=4,src_iy=4,
                      rx_iy=4,rx_ix_list=[4,5])
    w = [.001;zeros(6)]
    target = falses(8,8)
    target[4,4] = true
    # A very slow host pole makes host + (tau - host) round to zero.
    bg = (fill(4.,8,8),fill(2.,8,8),fill(1e8,8,8),fill(.004,8,8))
    truth = map(copy,bg)
    truth[3][target] .= 2e-9  # upper bound and clamped starting value
    data = run_forward!(c,truth...,w)
    r = fit_dispersive_inclusion([c],[data],[w],bg...,target,bg[1];fixed_support=target)
    @test first(r.history).loss == 0.
    @test only(r.tau_est[target]) == r.material[3] == 2e-9
    @test r.tau_est == truth[3]
end

@testset "A reusable inclusion residual keeps its reference intact" begin
    pred = [fill(3.,257,9),fill(-1.,133,11)]
    data = [ones(size(g)) for g in pred]
    w = (.75,2.)
    reference = GPRADFWI._weighted_traces(pred,data,w)
    expected = vcat(fill(1.5,length(pred[1])),fill(-4.,length(pred[2])))
    work = similar(reference)
    pack(g) = GPRADFWI._weighted_traces!(work,g,data,w)
    @test pack(pred) == expected
    @test iszero(pack(data))
    @test pack(pred) === work && work == reference == expected
    @test (@allocated pack(pred)) < sizeof(work) ÷ 2
    @test_throws DimensionMismatch GPRADFWI._weighted_traces!(similar(work,length(work)+1),pred,data,w)
end

@testset "A single output buffer for ragged weighted residuals" begin
    x = 2.0^54
    gathers = [fill(x,257,9),fill(3.,133,11)]
    target = [GPRADFWI._inclusion_observations(fill(Int64(x)+1,257,9)),ones(133,11)]
    residuals() = GPRADFWI._weighted_traces(gathers,target,(.75,2.))
    expected = vcat(fill(-.75,257*9),fill(4.,133*11))
    @test residuals() == expected
    # Allow the result and array headers, excluding a second trace payload.
    @test (@allocated residuals()) < 2sizeof(expected)
    @test all(==(x),gathers[1]) && all(isone,target[2])
end

@testset "Inclusion trials restore all active cells from the host" begin
    bg = map(v -> fill(v,96,80),(4.,2.,.3e-9,.005))
    cells = CartesianIndex.([(7,8),(3,11),(5,15)])
    maps = map(copy,bg)
    props = [8.,4.,.6e-9,.007]
    for active in ([1,4],[1,2,3,4])
        trial(q) = GPRADFWI._inclusion_maps!(maps,bg,cells,q,props,active)
        trial(ones(3))
        q = [0.,.5,1.]
        result = trial(q)
        for f in 1:4
            host = bg[f]
            @test result[f][cells] == (f in active ? [host[1],host[1]+.5*(props[f]-host[1]),props[f]] : host[cells])
            @test result[f][2,3] == host[1] && !Base.mightalias(result[f],host)
        end
        @test (@allocated trial(q)) < sizeof(bg[1]) ÷ 2
    end
end

@testset "Ranked boundary groups and individual trials" begin
    for n in 0:33
        sizes = unique(min.(n,(16,8,4,2,1)))
        expected = [1:k for k in sizes if k>0]
        append!(expected,(k:k for k in 2:n))
        @test collect(GPRADFWI._boundary_trials(n)) == expected
    end
end

@testset "Three ranked boundary cells still admit a two-cell update" begin
    # On the first step each co-located channel depends only on its source cell.
    # A sharp central square leaves three observed neighbors outside the support.
    neighbors = [(3,4),(4,3),(6,5)]
    configs = [create_config(nx=8,ny=8,dx=.01,fc=450e6,npml=1,nt=1,
                             src_ix=i,src_iy=j,rx_iy=j,rx_ix_list=[i]) for (i,j) in neighbors]
    waves = [[.001] for _ in configs]
    bg = map(v -> fill(v,8,8),(4.,2.,.22e-9,.004))
    mask = falses(8,8)
    mask[2:7,2:7] .= true
    image = copy(bg[1])
    image[4:5,4:5] .= 6.
    dt = configs[1].dt
    response(e) = .001dt / (.01^2 * (eps0*(e + 2dt/(.22e-9 + dt/2)) + .004dt/2))
    step = response(6.) - response(4.)
    fractions = [.65,.60,.10]
    obs = [fill(response(4.) + a*step,1,1) for a in fractions]
    # In units of step^2/2 the three flips cost 1.0925, the initial square
    # costs .7925, the first two flips cost .2925 and the first alone costs .4925.
    r = fit_dispersive_inclusion(configs,obs,waves,bg...,mask,image;
                                 fit_poles=false,widths=(.01,),iterations=1,refinement_steps=1)
    expected = image .== 6.
    expected[3,4] = expected[4,3] = true
    @test r.support == expected
    boundary = first(h for h in r.history if h.stage === :boundary)
    @test boundary.loss ≈ .2925 * step^2/2
    @test last(r.history).loss < .10 * step^2/2

    # A change of amplitude units cancels against the residual weight.
    # Squaring these weights directly would overflow or round to zero.
    for exponent in (512,600,-600)
        weight = 2.0^exponent
        scaled = fit_dispersive_inclusion(configs,obs./weight,waves./weight,bg...,mask,image;
            shot_weights=fill(weight,3),fit_poles=false,widths=(.01,),iterations=1,refinement_steps=1)
        @test scaled.support == expected
        @test scaled.history == r.history
    end

    # A normal weight square alone cannot protect the unweighted pullback
    # or the device fields from the inverse change in amplitude units.
    for (backend,T,power) in ((nothing,Float64,-511),(GPRADFWI.KA.CPU(),Float32,-130),
                              (GPRADFWI.KA.CPU(),Float32,160))
        function rescaled(weight)
            factor = 16.0 / weight
            fit_dispersive_inclusion(configs,obs .* factor,waves .* factor,bg...,mask,image;
                shot_weights=fill(weight,3),fit_poles=false,widths=(.01,),iterations=1,
                refinement_steps=1,backend,precision=T)
        end
        reference = rescaled(1.)
        @test reference.support == expected
        @test rescaled(2.0^power).history == reference.history
    end
end
