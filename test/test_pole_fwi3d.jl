using Test, LinearAlgebra, GPRADFWI
import KernelAbstractions as KA

function pole_fwi3d_fixture()
    grid = YeeGrid3D(7,8,7;spacing=(.013,.015,.012),npml=(1,2,1))
    cells = (CartesianIndex(3,4,4),CartesianIndex(4,4,4))
    mask = falses(size(grid))
    mask[collect(cells)] .= true
    left = (3.2, .003, 1.2, .10e-9, .55, .5e-9)
    right = (3.5, .006, 1.4, .17e-9, .7, .62e-9)
    initial = [left...,right...]
    function make_model(x)
        fields = map(eachindex(left)) do f
            a = fill(left[f],size(grid))
            a[cells[1]],a[cells[2]] = x[f],x[6+f]
            return a
        end
        return DebyeModel3D(fields[1],fields[2];strengths=(fields[3],fields[5]),
                            relaxation_times=(fields[4],fields[6]))
    end
    base = make_model(initial)
    truth = make_model(initial .* [1.13,1.5,.82,1.2,1.3,.89, .93,1.2,1.3,.85,.91,1.3])
    a,b = YeePoint3D(3,4,4,:Ex),YeePoint3D(4,4,4,:Ey)
    sources = [a,b]
    receivers = [[a,b,YeePoint3D(3,4,5,:Hz)],[b,a,b,YeePoint3D(4,3,4,:Hx)]]
    pulse = zeros(32)
    pulse[1:5] .= 1e-5 .* (1.,.6,-.7,-.35,.1)
    waves = [pulse,-.8pulse[1:27]]
    observed = forward3d_survey(grid,truth,sources,receivers,waves)
    weights = (.7,1.4)
    scales = (1.,.005,1.,.12e-9,.5,.5e-9)
    penalties = (.3,300.,.2,3e19,.4,5e18)
    options = (;param_type=:material,shot_weights=weights,eps_scale=scales[1],sigma_scale=scales[2],
               strength_scales=scales[[3,5]],tau_scales=scales[[4,6]],lambda=penalties[1],lambda_sigma=penalties[2],
               lambda_strength=penalties[[3,5]],lambda_tau=penalties[[4,6]],
               strength_bounds=((.1,.1),(4.,3.)),tau_bounds=((.02e-9,.12e-9),(.4e-9,1.5e-9)))
    # The mask has one face-neighbor pair, with normal spacing dx and area dy*dz.
    dx,dy,dz = grid.spacing
    function oracle(x)
        predictions = forward3d_survey(grid,make_model(x),sources,receivers,waves)
        data = sum(weights[k]*sum(abs2,predictions[k]-observed[k])/2 for k in eachindex(sources))
        reg = [dy*dz/dx*penalties[f]*(x[f]-x[f+6])^2 for f in eachindex(left)]
        return (;total=data+sum(reg),data,reg)
    end
    run(m;kwargs...) = run_fwi3d(grid,m,sources,receivers,waves,observed,mask;verbose=false,kwargs...)
    return (;base,initial,mask,scales,options,oracle,run)
end

function test_pole_fwi3d(backend=nothing;precision=GPRADFWI._field_precision(backend),check_enzyme=isnothing(backend))
    @testset "Voxelwise two-pole 3D FWI $backend, $precision" begin
        q = pole_fwi3d_fixture()
        x = q.initial
        options = (;q.options...,backend,precision)
        tol = precision === Float64 ? 2e-6 : 4e-4
        reference = q.oracle(x)
        finite_difference = map(eachindex(x)) do j
            h = 1e-4*q.scales[mod1(j,6)]
            plus,minus = copy(x),copy(x)
            plus[j] += h
            minus[j] -= h
            (q.oracle(plus).total-q.oracle(minus).total)/(2h)
        end
        directions = repeat(collect(q.scales),2) .* [.31,-.08,.12,.21,-.27,.41,-.13,.23,-.55,.36,.48,-.25]
        for gradient_backend in (check_enzyme ? (:adjoint,:enzyme) : (:adjoint,))
            states = NamedTuple[]
            start = q.run(q.base;options...,gradient_backend,max_iter=0)
            @test start.x == x
            @test only(start.loss_history) ≈ reference.total rtol=tol
            @test only(start.loss_data_history) ≈ reference.data rtol=tol
            for f in 1:6
                ix = f:6:length(x)
                @test norm(finite_difference[ix]) > 0
                @test norm(start.gradient[ix]-finite_difference[ix])/norm(finite_difference[ix]) < tol
            end
            fit = q.run(q.base;options...,gradient_backend,max_iter=3,callback=s->push!(states,s))
            @test fit.n_iter == 3
            @test all(diff(fit.loss_history) .< 0)
            @test length(states) == length(fit.loss_history)
            @test last(states).params == fit.x
            @test length(fit.x) == 6count(q.mask)
            maps(m) = (m.eps_inf,m.sigma,m.strengths[1],m.relaxation_times[1],m.strengths[2],m.relaxation_times[2])
            for (f,(result,prior)) in enumerate(zip(maps(fit.model),maps(q.base)))
                @test result[q.mask] == fit.x[f:6:end]
                @test result[.!q.mask] == prior[.!q.mask]
                @test prior[q.mask] == x[f:6:end]
            end
            for (i,state) in pairs(states)
                expected = q.oracle(state.params)
                @test state.loss_total ≈ expected.total rtol=tol
                @test state.loss_reg_eps ≈ expected.reg[1] rtol=1e-13
                @test state.loss_reg_sigma ≈ expected.reg[2] rtol=1e-13
                @test collect(state.loss_reg_strength) ≈ expected.reg[[3,5]] rtol=1e-13
                @test collect(state.loss_reg_tau) ≈ expected.reg[[4,6]] rtol=1e-13
                @test fit.loss_reg_strength_history[i] == state.loss_reg_strength
                @test fit.loss_reg_tau_history[i] == state.loss_reg_tau
            end
            # The coefficients and their pole derivatives change after an accepted step.
            h = 2e-5
            directional = (q.oracle(fit.x+h*directions).total-q.oracle(fit.x-h*directions).total)/(2h)
            @test dot(fit.gradient,directions) ≈ directional rtol=tol
        end
    end
end

function test_pole_fwi3d_controls()
    @testset "3D pole coordinate bounds and model selection" begin
        q = pole_fwi3d_fixture()
        m = q.base
        bare = DebyeModel3D(m.eps_inf,m.sigma)
        both = q.run(bare;param_type=:both,max_iter=1)
        material = q.run(bare;param_type=:material,max_iter=1,strength_bounds=((),()),tau_scales=())
        @test both.x == material.x
        @test both.loss_history == material.loss_history
        @test all(isempty,material.loss_reg_strength_history)
        @test all(isempty,material.loss_reg_tau_history)
        # A positive fixed pole can span soft or hard bounds independently of the other.
        fixed = DebyeModel3D(m.eps_inf,m.sigma;strengths=(m.strengths[1],.6),
                             relaxation_times=(m.relaxation_times[1],.5e-9))
        result = q.run(fixed;param_type=:material,max_iter=2,strength_bounds=((.1,.6),(3.,.6)),
                       tau_bounds=((.01e-9,.5e-9),(.4e-9,.5e-9)))
        @test result.n_iter == 2
        @test all(==(.6),result.model.strengths[2])
        @test all(==(.5e-9),result.model.relaxation_times[2])
        @test result.model.strengths[1][q.mask] != m.strengths[1][q.mask]
        @test result.model.relaxation_times[1][q.mask] != m.relaxation_times[1][q.mask]
        for (param,field) in ((:eps_inf,1),(:sigma,2))
            start = q.run(m;param_type=param,max_iter=0)
            @test start.x == q.initial[field:6:end]
            @test start.model.strengths == m.strengths
            @test start.model.relaxation_times == m.relaxation_times
        end
        invalid = ((ArgumentError,(;tau_scales=(1e-9,0.))),(ArgumentError,(;strength_scales=NaN)),
                   (DimensionMismatch,(;strength_scales=(1.,))),(ArgumentError,(;tau_bounds=(0.,1e-9))),
                   (ArgumentError,(;strength_bounds=((.2,.8),(.1,1.)))),
                   (ArgumentError,(;strength_bounds=1.)),(ArgumentError,(;lambda_strength=(.1,-.2))),
                   (DomainError,(;tau_bounds=(.11e-9,2e-9))))
        for (exception,kw) in invalid
            @test_throws exception q.run(m;param_type=:material,max_iter=0,kw...)
        end
        @test_throws ArgumentError q.run(m;param_type=:both,strength_scales=1.,max_iter=0)
        @test_throws ArgumentError q.run(bare;param_type=:material,tau_scales=1.,max_iter=0)
        times = copy(m.relaxation_times[1])
        times[.!q.mask] .= 0.
        free_time() = DebyeModel3D(m.eps_inf,m.sigma;strengths=m.strengths,relaxation_times=(times,m.relaxation_times[2]))
        @test all(isfinite,q.run(free_time();param_type=:material,max_iter=0).gradient)
        times[findfirst(q.mask)] = 0.
        @test_throws DomainError q.run(free_time();param_type=:material,max_iter=0)

        # At zero strength the relaxation time is unobservable, while adding
        # dispersive strength has a finite one-sided waveform derivative.
        g = YeeGrid3D(7,6,5;spacing=.012)
        s = YeePoint3D(3,3,3,:Ez)
        tau = 2g.dt
        model(d) = DebyeModel3D(3.0,.005;strengths=d,relaxation_times=tau)
        mask = falses(size(g))
        mask[3,3,3] = true
        w = [1e-6]
        obs = forward3d(g,model(.35),s,[s],w)
        den = 3.0 + .005*g.dt/(2eps0)
        e = -(g.dt/eps0)*w[1]/(den*prod(g.spacing))
        wnew = 1+(tau/g.dt)*expm1(-g.dt/tau)
        expected = -(e-only(obs))*e*wnew/den
        for f in (gradient3d,ad_gradient3d)
            out = f(g,model(0.0),s,[s],w,obs;mask,pole_gradients=true)
            @test only(only(out.gradient.strengths)) ≈ expected rtol=1e-13
            @test iszero(only(only(out.gradient.relaxation_times)))
        end
        fit = run_fwi3d(g,model(0.0),[s],[s],[w],[obs],mask;param_type=:material,
                        lower_bound=3.0,upper_bound=3.0,lower_bound_sigma=.005,upper_bound_sigma=.005,
                        tau_bounds=(tau,tau),max_iter=3,verbose=false)
        @test only(fit.model.strengths[1][mask])>0
        @test last(fit.loss_history)<first(fit.loss_history)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    test_pole_fwi3d()
    test_pole_fwi3d(KA.CPU();precision=Float32)
    test_pole_fwi3d_controls()
end

@testset "3D material histories need no parameter snapshot without a callback" begin
    grid = YeeGrid3D(12,12,12;spacing=.01)
    point = YeePoint3D(6,6,6,:Ez)
    mask = trues(size(grid))
    model = DebyeModel3D(4.,.003;strengths=1.,relaxation_times=.2e-9)
    solve(cb) = run_fwi3d(grid,model,[point],[point],[[1e-6]],[zeros(1,1)],mask;
                          param_type=:material,max_iter=1,verbose=false,callback=cb)
    saved = Ref(Float64[])
    capture(state) = (saved[] = state.params)
    a,b = solve(nothing),solve(capture)
    @test a.n_iter == b.n_iter == 1
    @test a.x == b.x == saved[]
    @test a.gradient == b.gradient
    @test a.loss_reg_strength_history == b.loss_reg_strength_history == [(0.,),(0.,)]
    @test a.loss_reg_tau_history == b.loss_reg_tau_history == [(0.,),(0.,)]
    # Two callbacks copy two full vectors. Allow one vector for allocator variation.
    measure(cb) = @allocated solve(cb)
    measure(capture)
    measure(nothing)
    @test measure(capture) - measure(nothing) >= sizeof(a.x)
end
