import KernelAbstractions as KA

@testset "Device source increments can outlive the current density" begin
    # The first co-located field equals dt * current / (eps0 * eps_inf * area).
    # The middle lane uses an ordinary density. The last batch is short.
    for (T,dx) in ((Float32,1e8),(Float64,1e150),(Float64,1e155))
        c = create_config(nx=7,ny=7,nt=1,npml=0,dx=dx,fc=1.,src_ix=3,src_iy=3,
                          rx_ix_list=[3],rx_iy=3)
        e = fill(2.,7,7)
        z = zero(e)
        waves = [[1e-30],[1e10],[-2e-30]]
        @test iszero(T(first(waves[1])/BigFloat(dx)^2))
        expected = [Float64(T(BigFloat(c.dt)*only(w)/(2*eps0*BigFloat(dx)^2))) for w in waves]
        @test all(x -> floatmin(T) <= abs(x) < Inf,expected)
        backend = KA.CPU()
        single = @inferred run_forward!(backend,c,e,z,z,z,waves[1];precision=T)
        @test only(single) ≈ first(expected) rtol=4eps(T)
        # With a unit residual, the derivative is -E / eps_inf.
        mask = falses(7,7)
        mask[3,3] = true
        g = device_gradient(backend,[2.],c,fill(-1.,1,1),waves[1],e,z,z,z,mask,:eps_inf;precision=T)
        @test only(g.gradient) ≈ -first(expected)/2 rtol=5eps(T)
        for batch_size in (1,2,3)
            traces = run_forward_survey(fill(c,3),waves,e,z,z,z;backend,precision=T,batch_size)
            @test all(isapprox.(only.(traces),expected;rtol=4eps(T)))
        end
    end
end

@testset "Host kernels reuse read-only 2D coefficients" begin
    c = create_config(nx=64,ny=48,dx=.01,nt=3,npml=2,fc=6e8,src_ix=3,src_iy=4,
                      rx_iy=4,rx_ix_list=[3,4])
    e,d,t,s = (fill(x,c.nx,c.ny) for x in (3.,.7,2e-10,.004))
    dc = GPRADFWI._device_coefficients(c,e,d,t,s,[1e-5,0.,0.])
    build(T) = GPRADFWI._device_model(KA.CPU(),c,dc,nothing,T)
    for T in (Float32,Float64)
        model = build(T)
        @test model.dc.ca == T.(dc.ca) && model.dc.cb == T.(dc.cb)
        @test model.dc.c1[:,:,1] == T.(dc.c1)
        @test model.dc.c2[:,:,1] == T.(dc.c2 ./ eps0)
        @test model.dc.cp[:,:,1] == T.(dc.cp .* eps0)
        if T === Float64
            @test model.dc.ca === dc.ca && model.dc.cb === dc.cb
            @test Base.mightalias(model.dc.c1,dc.c1)
        end
    end
end

function test_device_backend(backend; precisions=(Float64,Float32))
    @testset "Parallel Yee propagator and transpose on $(typeof(backend))" begin
        for pml in (0, 4)
            c = create_config(nx=27,ny=23,dx=0.008,fc=600e6,npml=pml,
                              src_ix=5,src_iy=7,rx_iy=7,rx_ix_list=[5,5,13,22],nt=112)
            # Rectangular cells and repeated receiver channels test directional factors and scatter.
            c = FDTDConfig(c.nx,c.ny,c.dx,1.3c.dy,c.dt,c.nt,c.cpml,c.source,c.rx_ix,[7,7,9,17])
            src = create_source(c)
            ei = fill(4.0,c.nx,c.ny)
            ei[12:end,10:end] .= 6.5
            deps = fill(1.2,size(ei))
            tau = fill(0.22e-9,size(ei))
            tau[3:6,4:9] .= 0.1c.dt
            sigma = fill(0.003,size(ei))
            medium = MultiPoleDebyeMedium(cat(deps,0.4deps;dims=3),
                                          cat(tau,3tau;dims=3))
            mask = falses(size(ei))
            mask[2:3,4] .= true
            mask[5,7] = mask[9,9] = true
            for physics in ((deps,tau), (medium,))
                propagate(config,e,s) = length(physics)==1 ?
                    run_forward_multipole!(config,e,physics...,s,src) :
                    run_forward!(config,e,physics...,s,src)
                cpu = propagate(c,ei,sigma)
                e_true, s_true = copy(ei), copy(sigma)
                e_true[mask] .+= 1
                s_true[mask] .+= 0.001
                obs = propagate(c,e_true,s_true)
                for T in precisions
                    # The public methods return a Float64 gather that inference can see.
                    device = length(physics)==1 ?
                        @inferred(run_forward_multipole!(backend,c,ei,physics...,sigma,src;precision=T)) :
                        @inferred(run_forward!(backend,c,ei,physics...,sigma,src;precision=T))
                    @test norm(device-cpu)/norm(cpu) < (T===Float64 ? 3e-13 : 3e-5)
                    for kind in (:eps_inf,:sigma,:both)
                        x = kind===:eps_inf ? ei[mask] : kind===:sigma ? sigma[mask] :
                            vec(permutedims(hcat(ei[mask],sigma[mask])))
                        function reference(z)
                            e,s = copy(ei),copy(sigma)
                            kind !== :sigma && (e[mask] .= kind === :both ? z[1:2:end] : z)
                            kind !== :eps_inf && (s[mask] .= kind === :both ? z[2:2:end] : z)
                            return compute_misfit(propagate(c,e,s),obs)
                        end
                        exact = fd_gradient(reference,x; h=2e-6)
                        d = device_gradient(backend,x,c,obs,src,ei,physics...,sigma,mask,kind; precision=T)
                        @test norm(d.gradient-exact)/norm(exact) < (T===Float64 ? 2e-6 : 3e-5)
                        @test d.misfit ≈ compute_misfit(device,obs) rtol=2e-15
                        @test d.trajectory_bytes == count(mask)*(c.nt+1)*sizeof(T)
                    end
                    if pml > 0
                        result = if length(physics) == 1
                            run_fwi_multipole([c],[obs],[src],ei,medium,sigma,mask;
                                backend,precision=T,max_iter=2,verbose=false)
                        else
                            run_fwi_multisource([c],[obs],[src],ei,deps,tau,sigma,mask;
                                backend,precision=T,max_iter=2,verbose=false)
                        end
                        @test result.n_iter == 2
                        @test last(result.loss_history) < first(result.loss_history)
                        final_cpu = propagate(c,result.eps_inf_est,sigma)
                        final_device = length(physics)==1 ?
                            run_forward_multipole!(backend,c,result.eps_inf_est,physics...,sigma,src;precision=T) :
                            run_forward!(backend,c,result.eps_inf_est,physics...,sigma,src;precision=T)
                        @test norm(final_device-final_cpu)/norm(final_cpu) < (T===Float64 ? 3e-13 : 3e-5)
                        # The recorded objective uses the selected precision. Relative
                        # loss errors against Float64 can grow as the residual vanishes.
                        @test last(result.loss_data_history) ≈ compute_misfit(final_device,obs) rtol=2e-13
                    end
                end
            end
            # An invalid material value is reported as such on both paths, and not as a
            # stability violation on one of them.
            invalid = copy(ei)
            invalid[12,12] = NaN
            message(f) = try f(); "no error" catch err; sprint(showerror,err) end
            native = message(() -> run_forward_multipole!(c,invalid,medium,sigma,src))
            @test occursin("eps_inf",native)
            @test message(() -> run_forward_multipole!(backend,c,invalid,medium,sigma,src;precision=Float64)) == native
        end
    end
end

@testset "Device slots use a single Int32 map" begin
    c = create_config(nx=96,ny=80,dx=.01,fc=500e6,npml=4,nt=3,src_ix=6,
                      src_iy=7,rx_iy=7,rx_ix_list=[6,7,6])
    e,d,t,s = map(v -> fill(v,c.nx,c.ny),(4.,.8,.2e-9,.006))
    mask = falses(size(e))
    mask[6,7] = mask[7,8] = true
    wave = [.001,0.,0.]
    bk = KA.CPU()
    dc = GPRADFWI._device_coefficients(c,e,d,t,s,wave)
    build(m) = GPRADFWI._device_model(bk,c,dc,m,Float64)
    slot = build(mask).slots
    @test slot isa Matrix{Int32}
    @test slot[mask] == [1,2] && iszero(slot[.!mask])
    bytes(f) = (f(); @allocated f())
    # Retain just the Int32 slots, allowing space for array headers.
    @test bytes(() -> build(mask)) - bytes(() -> build(nothing)) < 2sizeof(slot)
end
