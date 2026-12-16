using Test, GPRADFWI
import KernelAbstractions as KA

# The public 2D kernels use one-based node, time, receiver and parameter indices.
struct _Shifted2DInput{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    data::A
end
Base.size(a::_Shifted2DInput) = size(a.data)
Base.axes(a::_Shifted2DInput{T,N}) where {T,N} = ntuple(k -> 0:size(a,k)-1, N)
Base.getindex(a::_Shifted2DInput{T,N}, i::Vararg{Int,N}) where {T,N} =
    getindex(a.data, map(k -> k+1, i)...)

@testset "AD of mixed floating and integer receiver samples" begin
    function check_counts(data,x,expected)
        f(a) = compute_misfit(reshape(a,:,1),data)
        r(a) = compute_misfit(data,reshape(a,:,1))
        @test f(x)==r(x)
        @test ad_gradient(f,x)==expected
        @test ad_gradient(r,x)==expected
    end
    x=[.2,.1,.5]
    for T in (Int16,UInt32,Int64,UInt64,Int128,UInt128,BigInt)
        check_counts(reshape(T[1,1,3],:,1),x,[-.8,-.9,-2.5])
    end
    check_counts(fill(typemax(Int64),1,1),[2.0^63],[1.0])
    check_counts(fill(typemax(UInt64),1,1),[2.0^64],[1.0])
end

@testset "Scalar Enzyme seeds and one evaluation" begin
    calls = Ref(0)
    factors = [floatmax(Float64), 2.0]
    function objective(x)
        calls[] += 1
        return (x[1] * factors[1]) * factors[2]
    end
    @test_throws DomainError ad_gradient(objective, [0.0])
    @test calls[] == 1
    @test_throws DomainError ad_gradient(objective, [0.0]; seed_exponent=-128)
    @test calls[] == 2
    @test_throws ArgumentError ad_gradient(objective, [0.0]; seed_exponent=1023)
    @test_throws ArgumentError ad_gradient(objective, [0.0]; seed_exponent=-1023)
    @test calls[] == 2

    # This constant would overflow if the primal value were scaled. Its
    # derivative is zero. The gradient must keep the smallest sample too.
    function offset(x)
        calls[] += 1
        return floatmax(Float64) + 2.0*x[1] + x[2]*nextfloat(0.0)
    end
    for shift in (0, 128)
        previous = calls[]
        @test ad_gradient(offset, zeros(2); seed_exponent=shift) == [2.0, nextfloat(0.0)]
        @test calls[] == previous + 1
    end
end

function test_2d_receiver_range()
    @testset "2D receiver loss and source range" begin
        shot(nt) = create_config(nx=7,ny=6,dx=0.01,fc=500e6,npml=1,
            src_ix=3,src_iy=3,rx_ix_list=[3],rx_iy=3,nt=nt)
        c = shot(1)
        ei, sg = fill(2.0,c.nx,c.ny), fill(0.003,c.nx,c.ny)
        de, ta = fill(0.8,size(ei)), fill(3c.dt,size(ei))
        medium = MultiPoleDebyeMedium(cat(de,0.5de;dims=3),cat(ta,2ta;dims=3))
        mask = falses(size(ei))
        mask[3,3] = true
        x = [ei[3,3],sg[3,3]]
        wave, obs = [1e-5], fill(1.5e154,1,1)
        expected_loss = Float64(BigFloat(only(obs))^2/2)
        @test compute_misfit(zero(obs),obs) ≈ expected_loss rtol=2eps()
        @test compute_misfit(fill(typemax(Int),1,1),fill(typemax(Int)-1,1,1)) == 0.5
        far_integer = big(2)^1030
        @test compute_misfit(fill(far_integer,1,1),fill(far_integer+1,1,1)) == 0.5

        for physics in ((de,ta),(medium,))
            # At the collocated first sample H and the old polarization vanish.
            # Ampere's update gives E = dt*I/(area*denom), where the two
            # physical derivatives follow from differentiating the denominator.
            b = de[3,3]*c.dt/(ta[3,3]+c.dt/2)
            if length(physics)==1
                b += 0.5de[3,3]*c.dt/(2ta[3,3]+c.dt/2)
            end
            denom = eps0*(x[1]+b)+x[2]*c.dt/2
            field = c.dt*only(wave)/(c.dx*c.dy*denom)
            expected_grad = ((field-only(obs))*(-field/denom)) .* [eps0,c.dt/2]
            objective(z) = forward_misfit(z,c,obs,wave,ei,physics...,sg,mask,:both)
            @test objective(x) ≈ expected_loss rtol=2eps()
            @test ad_gradient(objective,x) ≈ expected_grad rtol=1e-13
            g = checkpointed_gradient(x,c,obs,wave,ei,physics...,sg,mask,:both;block_size=1)
            @test g.misfit ≈ expected_loss rtol=2eps()
            @test g.gradient ≈ expected_grad rtol=1e-13
            if length(physics)==2
                h = hand_adjoint_gradient(x,c,obs,wave,ei,physics...,sg,mask,:both;return_value=true)
                @test h.misfit ≈ expected_loss rtol=2eps()
                @test h.gradient ≈ expected_grad rtol=1e-13
            end
        end

        extreme_wave = [floatmax(Float64)/8]
        @test_throws DomainError hand_adjoint_gradient(x,c,zero(obs),extreme_wave,ei,de,ta,sg,mask,:both)
        @test_throws DomainError hand_adjoint_gradient(x,c,zero(obs),extreme_wave,ei,de,ta,sg,mask,:both;diagnostics=true)
        @test_throws DomainError debye_gradient(c,zero(obs),extreme_wave,ei,de,ta,sg,mask)
        for physics in ((de,ta),(medium,))
            @test_throws DomainError checkpointed_gradient(x,c,zero(obs),extreme_wave,ei,physics...,sg,mask,:both)
        end
        # A tiny *relative* residual on a very large finite field has a
        # representable objective but an unrepresentable physical gradient.
        large_wave = [1e161]
        large_field = run_forward!(c,ei,de,ta,sg,large_wave)
        large_observation = large_field .* (1 + 1e-14)
        @test isfinite(compute_misfit(large_field,large_observation))
        @test_throws DomainError hand_adjoint_gradient(x,c,large_observation,large_wave,ei,de,ta,sg,mask,:both)
        @test_throws DomainError checkpointed_gradient(x,c,large_observation,large_wave,ei,de,ta,sg,mask,:both)

        # A residual may be individually too small to square in Float64 while
        # the sum over time is representable, even with one step per block.
        c = shot(101)
        tiny_obs, rest = fill(1e-162,c.nt,1), zeros(c.nt)
        small_total = Float64(sum(abs2,BigFloat.(tiny_obs))/2)
        @test small_total > 0
        @test compute_misfit(zero(tiny_obs),tiny_obs) == small_total
        for physics in ((de,ta),(medium,)), block in (1,9,101)
            g = checkpointed_gradient(x,c,tiny_obs,rest,ei,physics...,sg,mask,:both;block_size=block)
            @test g.misfit == small_total
            @test iszero(g.gradient)
        end
        paths = [shot(1),shot(1)]
        obs_pair = [fill(1.6e-162,1,1) for _ in paths]
        drives = [zeros(1) for _ in paths]
        total = Float64(sum(q -> sum(abs2,BigFloat.(q)), obs_pair)/2)
        @test total > 0
        fit = run_fwi_multisource(paths,obs_pair,drives,ei,de,ta,sg,mask;max_iter=0,verbose=false)
        @test only(fit.loss_data_history) == total
        mpfit = run_fwi_multipole(paths,obs_pair,drives,ei,medium,sg,mask;max_iter=0,verbose=false)
        @test only(mpfit.loss_data_history) == total
        @test_throws ArgumentError run_fwi_multipole(_Shifted2DInput(paths),obs_pair,drives,
            ei,medium,sg,mask;max_iter=0,verbose=false)
        @test ad_gradient(z -> sum(abs2,z), x) == 2x
        samples = [1e-162,1e-289,1e-310,nextfloat(0.0)]
        @test ad_gradient(z -> compute_misfit(reshape(z,:,1),zeros(length(z),1)),samples) == samples

        source(t,fc,t0) = GPRADFWI.ricker_wavelet(t,fc,t0)
        @test source(0.0,2e8,1e200) == 0.0
        @test source(0.0,floatmax(Float64),0.0) == 1.0
        cycles = sqrt(748.0)/π
        arg = (big(π)*BigFloat(cycles))^2
        tail = Float64((1-2arg)*exp(-arg))
        @test tail < 0
        @test source(cycles,1.0,0.0) == tail
        far = FDTDConfig(c.nx,c.ny,c.dx,c.dy,c.dt,c.nt,c.cpml,
            SourceConfig(c.source.fc,3,3,1e200),c.rx_ix,c.rx_iy)
        @test iszero(create_source(far))
    end
end

@testset "Interior electric updates require a representable coefficient" begin
    # The exact first sample is normal, but dt/(eps0*eps_r) rounds to zero.
    # Storing zero in cb would disconnect the source from the field.
    dx, eps_r, I = 1e-200, 1e150, 1e-220
    c = create_config(;nx=5,ny=5,dx,fc=1e7,npml=0,src_ix=3,src_iy=3,
                      rx_ix_list=[3],rx_iy=3,nt=1)
    cb = big(c.dt)/(big(eps0)*eps_r)
    @test iszero(Float64(cb))
    @test floatmin() < cb*I/big(dx)^2 < floatmax()
    e, z = fill(4.,5,5), zeros(5,5)
    medium = MultiPoleDebyeMedium(zeros(5,5,2),zeros(5,5,2))
    for (forward,physics) in ((run_forward!,(z,z)),(run_forward_multipole!,(medium,)))
        e[3,3] = eps_r
        @test_throws DomainError forward(c,e,physics...,z,[I])
        # The outermost cells do not take part in the electric update.
        e[3,3] = 4.
        e[1,1] = eps_r
        sample = big(c.dt)*I/(4big(eps0)*big(dx)^2)
        @test only(forward(c,e,physics...,z,[I])) ≈ Float64(sample) rtol=16eps()
        e[1,1] = 4.
    end
end

@testset "Representable electric fields after scaling the 2D line current" begin
    # A collocated receiver on step one sees only dt*I/(eps0*eps*dx*dy).
    # Both factors of a product can be normal even if the product rounds
    # to zero or infinity. Round the independent balance only at the end.
    center = (3,3)
    mask = falses(5,5)
    mask[center...] = true
    z = zeros(5,5)
    medium = MultiPoleDebyeMedium(zeros(5,5,2),zeros(5,5,2))
    for (dx,eps_r,I) in ((1e-10,1e10,1e-307), (1e-9,20.,-1e-316),
                         (1e-160,20.,1e-300), (1e155,20.,1e6), (1e10,2.,1e300))
        c = create_config(;nx=5,ny=5,dx,fc=1e7,npml=0,src_ix=3,src_iy=3,
                          rx_ix_list=[3],rx_iy=3,nt=1)
        e,w = fill(eps_r,5,5),[I]
        exact = big(c.dt)*I/(big(eps0)*eps_r*big(dx)^2)
        @test floatmin() < abs(exact) < floatmax()
        # A few products and quotients in the material and source coefficients.
        tol = 16eps(Float64)
        for (forward,physics) in ((run_forward!,(z,z)),(run_forward_multipole!,(medium,)))
            syn = forward(c,e,physics...,z,w)
            @test only(syn) ≈ Float64(exact) rtol=tol
            @test only(run_forward_survey([c],[w],e,physics...,z)) == syn
            @test only(forward(KA.CPU(),c,e,physics...,z,w)) ≈ Float64(exact) rtol=tol
            dx == 1e-10 || continue
            # A large finite observation keeps both physical gradients normal.
            obs = fill(1e20,1,1)
            expected = Float64.(((only(obs)-exact)*exact/eps_r) .* [1,big(c.dt)/(2big(eps0))])
            args = ([eps_r,0.],c,obs,w,e,physics...,z,mask,:both)
            objective(v) = forward_misfit(v,c,obs,w,e,physics...,z,mask,:both)
            @test all(isapprox.(ad_gradient(objective,args[1]),expected;rtol=tol))
            traces = similar(obs)
            cp = checkpointed_gradient(args...;traces)
            @test traces == syn
            @test all(isapprox.(cp.gradient,expected;rtol=tol))
            @test all(isapprox.(device_gradient(KA.CPU(),args...).gradient,expected;rtol=tol))
            if forward === run_forward!
                for diagnostics in (false,true)
                    hand = hand_adjoint_gradient(args...;diagnostics,return_value=true)
                    @test all(isapprox.(hand.gradient,expected;rtol=tol))
                end
            end
        end
        _,snap = run_forward_snapshots(c,e,z,z,z,w,[1])
        @test only(snap)[center...] ≈ Float64(exact) rtol=tol
    end
end

function test_2d_array_inputs(backend; precision=Float64)
    @testset "2D host array inputs on $(typeof(backend)), $precision" begin
        shot(p,nt=9) = create_config(nx=8,ny=7,dx=0.012,fc=400e6,npml=p,
            src_ix=3,src_iy=4,rx_ix_list=[3,5,5],rx_iy=4,nt=nt)
        c = shot(2)
        # The maps are one-based noncontiguous views into Float32 storage.
        layers = fill(2f0,2c.nx,c.ny,4)
        layers[:,:,2] .= 0.7f0
        layers[:,:,3] .= Float32(2.4c.dt)
        layers[:,:,4] .= 0.004f0
        e,d,t,s = ntuple(k -> view(layers,1:2:2c.nx,:,k),4)
        w = @view Float32[sin(i)*1e-4 for i in 1:2c.nt][1:2:end]
        raw = Float64.(w)
        E,D,T,S = map(a -> Float64.(a),(e,d,t,s))
        mask = falses(size(e))
        mask[3,4] = true
        x = Float64[e[3,4]+1e-8,s[3,4]+1e-10]
        medium = MultiPoleDebyeMedium(cat(D,0.3D;dims=3),cat(T,3T;dims=3))
        for (physics,dense,forward) in (((d,t),(D,T),run_forward!),
                                        ((medium,),(medium,),run_forward_multipole!))
            rec = forward(c,E,dense...,S,raw)
            @test forward(c,e,physics...,s,w) == rec
            @test only(run_forward_survey([c],[w],e,physics...,s)) == rec
            expected = forward(backend,c,E,dense...,S,raw;precision)
            @test forward(backend,c,e,physics...,s,w;precision) == expected
            @test only(run_forward_survey([c],[w],e,physics...,s;backend,precision)) == expected
            observed = view(rec,axes(rec)...)
            args = (c,observed,w,e,physics...,s,mask,:both)
            a = device_gradient(backend,x,args...;precision)
            b = device_gradient(backend,x,c,Matrix(observed),raw,E,dense...,S,mask,:both;precision)
            @test a == b
            @test_throws ArgumentError device_gradient(backend,_Shifted2DInput(x),args...;precision)
            @test_throws ArgumentError device_gradient(backend,x,c,_Shifted2DInput(rec),w,e,physics...,s,mask,:both;precision)
            @test_throws ArgumentError forward(backend,c,e,physics...,s,_Shifted2DInput(raw);precision)
            @test_throws ArgumentError forward(c,_Shifted2DInput(e),physics...,s,w)
        end
        got,snaps = run_forward_snapshots(c,e,d,t,s,w,[c.nt,1])
        @test got == run_forward!(c,E,D,T,S,raw)
        @test snaps[1][3,4] == got[end,1]
        @test snaps[2][3,4] == got[1,1]

        # Each group alone has less than half a subnormal ULP of energy.
        # The exact sum over both groups rounds to a positive Float64.
        configs = [shot(0,1),shot(1,1)]
        waves = [zeros(1),zeros(1)]
        observations = [fill(1.1e-162,1,3),fill(1.1e-162,1,3)]
        exact = Float64(sum(v -> sum(abs2,BigFloat.(v)),observations)/2)
        @test exact > 0
        for gradient in (true,false)
            r = device_survey(backend,x,configs,observations,waves,e,d,t,s,mask,:both;precision,gradient)
            @test r.misfit == exact
            @test gradient ? iszero(r.gradient) : isnothing(r.gradient)
        end
        huge = [zeros(1,3), zeros(1,3)]
        huge[1][1] = 1.5e154
        waves[1][1] = 1e-5
        r = device_survey(backend,x,configs,huge,waves,e,d,t,s,mask,:both;precision,gradient=false)
        @test r.misfit ≈ Float64(BigFloat(huge[1][1])^2/2) rtol=2eps()
        if precision === Float64
            args = (configs[1],huge[1],waves[1],E,D,T,S,mask,:both)
            expected = hand_adjoint_gradient(x,args...)
            r = device_survey(backend,x,configs,huge,waves,e,d,t,s,mask,:both;precision)
            @test r.gradient ≈ expected rtol=1e-13
        end
    end
end
