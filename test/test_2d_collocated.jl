using Test, GPRADFWI
import KernelAbstractions as KA

function _collocated_quadratic(v)
    config = (; rx_ix=[3,3,3], rx_iy=[3,3,3])
    return GPRADFWI._waveform_misfit(config, fill(v[1],1,3), [0.25 0.5 0.75])
end

function test_2d_collocated(backend=nothing; precision=Float64)
    @testset "Collocated 2D receiver pullbacks, $(typeof(backend)), $precision" begin
        base = create_config(nx=5,ny=5,dx=1.,fc=1e7,npml=0,src_ix=3,src_iy=3,
                             rx_ix_list=[3],rx_iy=3,nt=1)
        z = zeros(5,5)
        medium = MultiPoleDebyeMedium(zeros(5,5,2),zeros(5,5,2))
        mask = falses(5,5)
        mask[3,3] = true
        scratch = Any[]
        for nt in (1,2)
            # Unit area and dt = eps0*eps make cb = 1, E1 = 1. At step
            # two, curl H = -u. The second drive cancels E2 exactly but
            # its derivatives are u/eps and -(2-u)/2 at zero conductivity.
            er = nt == 1 ? 4. : 128.
            dt = er*eps0
            u = 4dt/mu0
            w = nt == 1 ? [1.] : [1.,u-1]
            x, e = [er,0.], fill(er,5,5)
            # The nested terms cancel both the running sum and its first
            # correction. Every observation is exactly representable.
            r = nt == 1 ? [0x1p50,0x1p-10,-0x1p50] :
                [0x1p490,0x1p300,0x1p-470,-0x1p300,-0x1p490]
            seed = nt == 1 ? 0x1p-10 : 0x1p-470
            expected = seed .* (nt == 1 ? [-1/er,-.5] : [u/er,-(2-u)/2])
            loss = nt == 1 ? 0x1p100 : 0x1p980
            # The permittivity derivative on step two cancels O(1) terms
            # to O(u). The conductivity derivative stays well conditioned.
            tol = 16eps(precision) .* [nt == 1 ? 1. : inv(u),1.]
            check(g) = all(i -> isapprox(g[i], expected[i]; rtol=tol[i]), eachindex(g,expected))
            rx = fill(3,length(r))
            c = FDTDConfig(5,5,1.,1.,dt,nt,base.cpml,base.source,rx,copy(rx))
            syn = zeros(nt,length(r))
            syn[1,:] .= 1.
            if nt == 2 && isnothing(backend)
                # A partial sum overflows before the large terms cancel.
                # Only the gradient is representable for this observation.
                obs = copy(syn)
                hi = floatmax()
                obs[2,:] .-= (hi,hi,seed,-hi,-hi)
                args = (x,c,obs,w,e,z,z,z,mask,:both)
                @test check(hand_adjoint_gradient(args...))
                @test_throws DomainError hand_adjoint_gradient(args...;return_value=true)
            end
            for perm in ([1,2,3],[1,3,2],[2,1,3],[2,3,1],[3,1,2],[3,2,1])
                obs = copy(syn)
                obs[nt,:] .-= vcat(r[perm],r[4:end])
                for poles in ((z,z),(medium,))
                    args = (c,obs,w,e,poles...,z,mask,:both)
                    if !isnothing(backend)
                        result = device_gradient(backend,x,args...;precision)
                        @test result.misfit == loss
                        @test check(result.gradient)
                        continue
                    end
                    objective(v) = forward_misfit(v,args...)
                    @test objective(x) == loss
                    @test check(ad_gradient(objective,x))
                    traces = similar(obs)
                    cp = checkpointed_gradient(x,args...;block_size=1,traces,scratch)
                    @test cp.misfit == loss
                    @test traces == syn
                    @test check(cp.gradient)
                    if length(poles) == 2
                        hand = hand_adjoint_gradient(x,args...;return_value=true)
                        @test hand.misfit == loss
                        @test check(hand.gradient)
                    end
                    perm == [1,2,3] && nt == 1 || continue
                    @test check(ad_gradient(objective,x;seed_exponent=-128))
                    methods = length(poles) == 2 ? (:adjoint,:enzyme,:checkpointed) : (:enzyme,:checkpointed)
                    for gradient_backend in methods
                        solve = length(poles) == 2 ? run_fwi_multisource : run_fwi_multipole
                        fit = solve([c],[obs],[w],e,poles...,z,mask;gradient_backend,max_iter=0,verbose=false)
                        @test only(fit.loss_history) == loss
                        @test only(fit.grad_norm_history) ≈ abs(expected[1]) rtol=16eps()
                    end
                end
            end
        end

        # A channel at the same column in another row must keep its own
        # residual. It cannot affect the first update at either selected
        # cell. The active pole contributes deps*dt/(tau+dt/2) = 1.
        c = FDTDConfig(5,5,1.,1.,4eps0,1,base.cpml,base.source,fill(3,4),[3,4,3,3])
        e, d, t = fill(3.,5,5), fill(2.,5,5), fill(1.5c.dt,5,5)
        mask[3,4] = true
        obs = [1.0-0x1p50 -2.0 1.0-0x1p-10 1.0+0x1p50]
        expected = 0x1p-10 .* [-.25,-.5,0.,0.]
        args = (c,obs,[1.],e,d,t,z,mask)
        x = [3.,0.,3.,0.]
        if isnothing(backend)
            # Each channel has unit curvature, even after combining seeds.
            @test _collocated_quadratic([1.]) == 7/16
            @test ad_gradient(_collocated_quadratic,[1.]) == [1.5]
            @test GPRADFWI.Enzyme.hvp(_collocated_quadratic,[1.],[1.]) == [3.]
            line = (; rx_ix=collect(2:45), rx_iy=fill(3,44))
            for _ in 1:2
                @test isnothing(GPRADFWI._collocated_receivers(line))
                @test (@allocated GPRADFWI._collocated_receivers(line)) == 0
                reverse!(line.rx_ix)
            end
            line.rx_ix[end] = line.rx_ix[1]
            @test !isnothing(GPRADFWI._collocated_receivers(line))
            # A whole trace uses the existing columns as scratch. The
            # separate receiver in column two must remain untouched.
            order = [1,3,4,5,6]
            records = repeat([0x1p50 2. 0x1p-10 0x1p-22 -0x1p50 -0x1p-10],33,1)
            buf = copy(records)
            GPRADFWI._combine_receiver_group!(buf,order,1:5)
            copyto!(buf,records)
            @test (@allocated GPRADFWI._combine_receiver_group!(buf,order,1:5)) == 0
            @test all(==(0x1p-22),buf[:,1])
            @test buf[:,2] == records[:,2]
            @test iszero(buf[:,3:end])
            g = debye_gradient(args...)
            @test g.misfit == 0x1p100
            # Only roundoff from the coefficient and source products.
            for (a,slope) in zip(g.gradient,(-.25,-.125,1/(8c.dt),-.5))
                @test first(a) ≈ 0x1p-10*slope rtol=32eps()
                @test iszero(last(a))
            end
            h = hand_adjoint_gradient(x,args...,:both;diagnostics=true,return_value=true)
            @test h.synthetic == [1. 0. 1. 1.]
            @test h.gradient ≈ expected rtol=32eps()
            @test h.misfit == g.misfit
            @test forward_misfit(x,c,fill(floatmax(),1,4),[1.],e,d,t,z,mask,:both) == Inf
        else
            g = device_gradient(backend,x,args...,:both;precision)
            @test g.gradient ≈ expected rtol=32eps(precision)
            @test g.misfit == 0x1p100
        end
    end
end
