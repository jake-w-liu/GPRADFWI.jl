using Test, LinearAlgebra, GPRADFWI
import KernelAbstractions as KA

@testset "Cartesian-indexed shot views keep linear survey order" begin
    c = create_config(nx=7,ny=6,dx=.01,fc=5e8,npml=1,nt=4,
                      src_ix=3,src_iy=3,rx_iy=3,rx_ix_list=[3,4,3])
    shots = view(fill(c,2,2),[2,1],:)
    w = reshape([[Float64(k),0.,0.,0.] for k in 1:4],2,2)
    waves = view(w,[2,1],:)
    e = fill(4.,7,6)
    z = zero(e)
    mask = falses(size(e))
    mask[3,3] = true
    for backend in (nothing, GPRADFWI.KA.CPU())
        opts = (;backend,batch_size=isnothing(backend) ? 1 : 3)
        direct = run_forward_survey(vec(collect(shots)),vec(collect(waves)),e,z,z,z;opts...)
        @test run_forward_survey(shots,waves,e,z,z,z;opts...) == direct
        @test run_forward_survey(shots,vec(collect(waves)),e,z,z,z;opts...) == direct
        if !isnothing(backend)
            shot = device_survey(backend,[4.],shots,direct,waves,e,z,z,z,mask,:eps_inf;batch_size=3)
            @test iszero(shot.misfit) && iszero(shot.gradient)
        end
    end
end

function test_device_survey(backend; precisions=(Float64, Float32))
    Float32 in precisions && test_float32_seed_range(backend)
    @testset "Batched survey on $(typeof(backend))" begin
        default_type = KA.supports_float64(backend) ? Float64 : Float32
        nx, ny = 23, 18
        shot(i, receivers; p=3, nt=53) =
            create_config(nx=nx, ny=ny, dx=0.01, fc=650e6, npml=p, nt=nt,
                          src_ix=i, src_iy=6, rx_ix_list=receivers, rx_iy=6)
        # Nonconsecutive shots 1, 3 and 4 share the mesh but have different
        # waveforms, source sites, receiver counts and repeated channels.
        c1 = shot(5, [5, 9, 9])
        other = shot(6, [6, 12]; p=0, nt=47)
        c2 = FDTDConfig(nx, ny, other.dx, 1.3other.dy, 0.9other.dt, other.nt,
                        other.cpml, other.source, other.rx_ix, [7,8])
        configs = [c1, c2, shot(11,[11]), shot(15,[12,15,15,18])]
        waves = [zeros(c.nt) for c in configs]
        for (i, w) in enumerate(waves)
            w[1:3] .= (1e-4*i, -2e-5, -3e-5*i)
        end
        eps_bg, sigma = fill(3.4,nx,ny), fill(0.003,nx,ny)
        deps, tau = fill(1.2,nx,ny), fill(0.27e-9,nx,ny)
        eps_bg[6,6] = 3.55
        tau[5,6] = 0.4c1.dt
        tau[6,6] = 0.01c1.dt
        medium = MultiPoleDebyeMedium(cat(deps,0.45deps; dims=3), cat(tau,3tau; dims=3))
        mask = falses(nx,ny)
        mask[5,6] = mask[6,6] = mask[11,6] = mask[15,6] = true
        eps_true, sig_true = copy(eps_bg), copy(sigma)
        eps_true[mask] .+= 0.6
        sig_true[mask] .+= 0.0008
        x = vec(permutedims(hcat(eps_bg[mask], sigma[mask])))

        for kind in (:eps_inf, :sigma, :both)
            buf = GPRADFWI._device_workspace(backend, c1, 1, count(mask), 2, 5, kind, default_type)
            @test size(buf.reverse.ge) == (kind === :sigma ? 0 : count(mask), 2)
            @test size(buf.reverse.gs) == (kind === :eps_inf ? 0 : count(mask), 2)
        end

        @testset "A short batch reuses only its own source and receiver slots" begin
            buf = GPRADFWI._device_workspace(backend, c1, 1, 0, 2, 7, :eps_inf, default_type)
            load(ids) = GPRADFWI._load_device_shots!(buf, configs, waves, ids, default_type)
            wide, short = [1,4], [3]
            @test load(wide) == 7
            @test Array(buf.next_rx) == [0,3,0,0,6,0,0]
            @test Array(buf.first_rx)[9,6,1] == 2
            host = isnothing(buf.staging) ? buf : buf.staging
            host.density[1,2] = NaN
            @test load(short) == 1
            @test iszero(Array(buf.first_rx)[9,6,1])
            @test Array(buf.first_rx)[11,6,1] == 1
            @test iszero(first(Array(buf.next_rx)))
            @test Array(buf.density)[:,1] == default_type.(waves[3] ./ (c1.dx*c1.dy))
            @test load(wide) == 7
            @test Array(buf.next_rx) == [0,3,0,0,6,0,0]
            if backend isa KA.CPU
                # A repeat must not allocate another grid of receiver indices.
                bytes() = @allocated load(wide)
                bytes()
                @test bytes() < sizeof(buf.first_rx)
            end
        end

        if backend isa KA.CPU
            @testset "Only finished batches can share host columns" begin
                table = reshape(collect(1.:1024.), 256, 4)
                active() = GPRADFWI._host_columns(table, 3)
                @test active() == table[:,1:3]
                @test Base.mightalias(active(), table)
                @test (@allocated active()) < sizeof(table) ÷ 4
                for T in (Float32, Float64), width in (1, 2)
                    shots, pulses = fill(c1,3), [i .* waves[1] for i in 1:3]
                    records = run_forward_survey(shots,pulses,eps_bg,deps,tau,sigma;
                                                 backend,precision=T,batch_size=width)
                    @test all(x -> x isa Matrix{Float64}, records)
                    @test all(i -> records[i] == run_forward_survey([c1], [pulses[i]],
                        eps_bg,deps,tau,sigma;backend,precision=T)[1], 1:3)
                    @test !Base.mightalias(records[1],records[end])
                end
            end
        end

        for physics in ((deps,tau), (medium,))
            raw = [length(physics)==1 ?
                   run_forward_multipole!(configs[k],eps_bg,medium,sigma,waves[k]) :
                   run_forward!(configs[k],eps_bg,deps,tau,sigma,waves[k]) for k in eachindex(configs)]
            @test run_forward_survey(configs,waves,eps_bg,physics...,sigma) == raw
            silent = copy(waves)
            silent[end] = zeros(configs[end].nt)
            clean = run_forward_survey(configs,silent,eps_bg,physics...,sigma)
            @test clean[1:end-1] == raw[1:end-1]
            @test iszero(clean[end])
            silent[end][1] = NaN
            @test_throws ArgumentError run_forward_survey(configs,silent,eps_bg,physics...,sigma)
            @test_throws DimensionMismatch run_forward_survey(configs,waves[1:end-1],eps_bg,physics...,sigma;backend)
            @test_throws ArgumentError run_forward_survey(configs,waves,eps_bg,physics...,sigma;backend,batch_size=0)
            observations = map(eachindex(configs)) do j
                args = (configs[j], eps_true, physics..., sig_true, waves[j])
                rec = length(physics)==1 ? run_forward_multipole!(args...) : run_forward!(args...)
                # Deliberately distinguish coincident channels in the residual.
                rec[2, end] += 0.03
                rec
            end
            obj(z) = sum(forward_misfit(z, configs[j], observations[j], waves[j], eps_bg,
                                        physics..., sigma, mask, :both) for j in eachindex(configs))
            expected = length(physics)==1 ? fd_gradient(obj,x; h=2e-6) :
                sum(hand_adjoint_gradient(x,configs[j],observations[j],waves[j],eps_bg,
                                          deps,tau,sigma,mask,:both) for j in eachindex(configs))
            expected_loss = obj(x)
            args = (x,configs,observations,waves,eps_bg,physics...,sigma,mask,:both)
            for T in precisions, width in (1,2,5)
                gathered = run_forward_survey(configs,waves,eps_bg,physics...,sigma;
                                              backend,precision=T,batch_size=width)
                @test all(k -> isapprox(gathered[k],raw[k];rtol=T === Float64 ? 1e-12 : 3e-5),
                          eachindex(raw))
                result = GPRADFWI.device_survey(backend,args...; batch_size=width, precision=T)
                tol = T === Float64 ? 1e-8 : 1e-5
                @test result.misfit ≈ expected_loss rtol=(T === Float64 ? 2e-13 : 1e-5)
                @test result.gradient[1:2:end] ≈ expected[1:2:end] rtol=tol
                @test result.gradient[2:2:end] ≈ expected[2:2:end] rtol=tol
                # Both constitutive parameters at the under-resolved source pole.
                @test isapprox(result.gradient[1], expected[1]; rtol=tol)
                @test isapprox(result.gradient[2], expected[2]; rtol=tol)
                @test result.trajectory_bytes == sizeof(T)*count(mask)*(c1.nt+1)*min(3,width)
            end
            for T in precisions
                settings = T === default_type ? (;) : (;precision=T)
                loss_only = GPRADFWI.device_survey(backend,args...; batch_size=2,
                                                   gradient=false,settings...)
                # Sum independent single-shot residuals in Float64 after
                # propagating the fields at the same precision as the survey.
                single_shots = run_forward_survey(configs,waves,eps_bg,physics...,sigma;
                                                  backend,precision=T,batch_size=1)
                measured_loss = sum(0.5 * sum(abs2, y - d) for (y,d) in zip(single_shots,observations))
                @test loss_only.misfit ≈ measured_loss rtol=2e-13
                @test loss_only.misfit ≈ expected_loss rtol=(T === Float64 ? 2e-13 : 1e-5)
                @test isnothing(loss_only.gradient)
                @test loss_only.trajectory_bytes == 0
            end
            @test_throws ArgumentError GPRADFWI.device_survey(backend,args...; batch_size=0)
            @test_throws DimensionMismatch GPRADFWI.device_survey(backend,x,configs,
                observations[1:end-1],waves,eps_bg,physics...,sigma,mask,:both)
            @test_throws ArgumentError GPRADFWI.device_survey(backend,x,configs[1:0],
                observations[1:0],waves[1:0],eps_bg,physics...,sigma,mask,:both)

            # The inversion has one common material spacing and a single
            # regularization edge between (5,6) and (6,6). Three shots leave
            # a one-shot tail at width two.
            chosen = [1,3,4]
            cs, ds, ws = configs[chosen], observations[chosen], waves[chosen]
            lambda = 0.012
            initial = eps_bg[mask]
            penalty(z) = lambda * (z[1] - z[2])^2
            data_loss(z) = sum(forward_misfit(z,cs[j],ds[j],ws[j],eps_bg,physics...,
                                               sigma,mask,:eps_inf) for j in eachindex(cs))
            gradient_fd = fd_gradient(z -> data_loss(z) + penalty(z), initial; h=2e-6)
            if !KA.supports_float64(backend)
                @test_throws ArgumentError run_forward_survey(cs,ws,eps_bg,physics...,sigma;
                                                              backend,precision=Float64)
            end
            fit(B; kwargs...) = if length(physics)==1
                run_fwi_multipole(cs,ds,ws,eps_bg,medium,sigma,mask;
                                  backend, batch_size=B, max_iter=2, lambda, verbose=false,kwargs...)
            else
                run_fwi_multisource(cs,ds,ws,eps_bg,deps,tau,sigma,mask;
                                    backend, batch_size=B, max_iter=2, lambda, verbose=false,kwargs...)
            end
            default_fit = fit(1)
            for T in precisions
                serial = T === default_type ? default_fit : fit(1;precision=T)
                batched = fit(2;precision=T)
                @test batched.n_iter == 2
                @test all(diff(batched.loss_history) .< 0)
                # The FD and fresh data-loss oracles both propagate in Float64.
                grad_tol = T === Float64 ? 3e-8 : 32eps(Float32)
                loss_tol = T === Float64 ? 1e-12 : 64eps(Float32)
                @test first(batched.grad_norm_history) ≈ norm(gradient_fd) rtol=grad_tol
                @test first(batched.loss_reg_eps_history) ≈ penalty(initial) rtol=1e-13
                final = batched.eps_inf_est[mask]
                @test last(batched.loss_reg_eps_history) ≈ penalty(final) rtol=1e-13
                @test last(batched.loss_data_history) ≈ data_loss(final) rtol=loss_tol
                @test batched.loss_history ≈ serial.loss_history rtol=1e-12
                @test batched.eps_inf_est ≈ serial.eps_inf_est rtol=1e-12
            end
        end
    end
    backend isa KA.CPU && test_float32_batch_storage()
    test_float32_survey_fd(backend)
    test_2d_device_range(backend)
    test_batched_receiver_scales(backend)
    test_device_ampere_range(backend)
end

function test_float32_seed_range(backend)
    @testset "Weak and strong 2D channels in a Float32 shot on $backend" begin
        c = FDTDConfig(5,5,1.,1.,4eps0,1,CPMLParams(npml=0),SourceConfig(1e7,3,3,0.),
                       [3,2,4],fill(3,3))
        mask = falses(5,5)
        mask[3,3] = true
        e,z = fill(4.,5,5),zeros(5,5)
        # Only the source cell depends on the material at step one. Its
        # field equals the drive, including when the other residuals are large.
        a = 0x1p-50
        obs = [[0. 0x1p120 0.],zeros(1,3),[0. 0x1p350 0x1p140]]
        waves = [[a],[2a],[-a]]
        expected = [-a^2/4,-a^2/2]
        args = (e,z,z,z,mask,:both)
        # At exponent 24 the scaled permittivity product is floatmin.
        # At 25 it is subnormal, at 75 it vanishes and at 120 even the
        # seed vanishes without a separate transpose.
        for peak in (0x1p24,0x1p25,0x1p75,0x1p120)
            one = device_gradient(backend,[4.,0.],c,[0. peak 0.],waves[1],args...;precision=Float32)
            @test one.gradient == expected
        end
        # A weak arrival after a large residual in the same trace. All
        # fields are zero at the earlier time, so its gradient is zero.
        later = FDTDConfig(5,5,1.,1.,4eps0,2,c.cpml,c.source,[3],[3])
        pulse = device_gradient(backend,[4.,0.],later,reshape([0x1p75,0.],2,1),[0.,a],args...;precision=Float32)
        @test pulse.gradient == expected
        # A later unit drive with zero residual cannot change the first
        # sample's gradient or the precision needed to recover it.
        pair = FDTDConfig(5,5,1.,1.,4eps0,2,c.cpml,c.source,[3,2],[3,3])
        data = run_forward!(backend,pair,e,z,z,z,[a,1.];precision=Float32)
        data[1,:] .= (0.,0x1p70)
        early = device_gradient(backend,[4.,0.],pair,data,[a,1.],args...;precision=Float32)
        @test early.gradient == expected
        # The rightmost cell first responds on the last step. The source
        # receiver has a much stronger field and residual but cannot yet
        # depend on this cell. With E_old=0 and sigma=0, the two local
        # derivatives are -E_new^2/4 and -dt*E_new^2/(8eps0).
        cfar = create_config(nx=31,ny=10,dx=.01,nt=22,fc=600e6,npml=2,
                             src_ix=4,src_iy=5,rx_ix_list=[4,25],rx_iy=5)
        far = falses(31,10)
        far[25,5] = true
        eps_far, rest = fill(4.,31,10), zeros(31,10)
        shot_args = (eps_far,rest,rest,rest,far,:both)
        wave = create_source(cfar)
        traces = run_forward!(backend,cfar,eps_far,rest,rest,rest,wave;precision=Float32)
        @test all(iszero,@view traces[1:end-1,2]) && !iszero(traces[end,2])
        ge = -traces[end,2]^2/4
        reference = [ge,ge*cfar.dt/(2eps0)]
        for amplitude in (1.,1e28)
            shot = device_gradient(backend,[4.,0.],cfar,zeros(22,2),amplitude*wave,
                                   shot_args...;precision=Float32)
            # Allow roundoff accumulated over 21 neighboring cells.
            @test all(isapprox.(shot.gradient,amplitude^2*reference;rtol=1e-5))
        end
        # The second drive produces a unit field. A large cb must still
        # fit when multiplied by the seed chosen for the weak first sample.
        large = create_config(nx=5,ny=5,dx=1e12,nt=2,fc=1.,npml=0,
                              src_ix=3,src_iy=3,rx_ix_list=[3],rx_iy=3)
        drives = [0x1p-105,1.] .* (4eps0*large.dx^2/large.dt)
        shot = device_gradient(backend,[4.,0.],large,zeros(2,1),drives,args...;precision=Float32)
        @test all(isapprox.(shot.gradient,[-.25,-large.dt/(8eps0)];rtol=8eps(Float32)))
        # Consecutive finite fields can overflow the conductivity sum
        # even with a unit seed. Compare each entry with a Float64 solve.
        for nt in (1,2,3)
            top = FDTDConfig(5,5,1.,1.,4eps0,nt,c.cpml,c.source,[3],[3])
            drives = zeros(nt)
            drives[1] = Float64(floatmax(Float32))
            data = zeros(nt,1)
            reference = hand_adjoint_gradient(top,data,drives,args...)
            shot = device_gradient(backend,[4.,0.],top,data,drives,args...;precision=Float32)
            @test all(isapprox.(shot.gradient,reference;rtol=8eps(Float32)))
        end
        # The conductivity product cb*E exceeds Float32 even though both
        # factors and the physical derivatives are finite.
        for h in (1e9,1e10)
            top = FDTDConfig(5,5,h,h,200h*eps0,1,c.cpml,c.source,[3],[3])
            field = 0x1p112
            drives = [field*4eps0*h^2/top.dt]
            reference = field^2 .* [-.25,-top.dt/(8eps0)]
            shot = device_gradient(backend,[4.,0.],top,zeros(1,1),drives,args...;precision=Float32)
            @test all(isapprox.(shot.gradient,reference;rtol=8eps(Float32)))
        end
        # A matched large tail must not flush the first, weak derivative.
        drives = [0x1p-126,Float64(floatmax(Float32))]
        data = run_forward!(backend,later,e,z,z,z,drives;precision=Float32)
        data[1] = -1.
        early = device_gradient(backend,[4.,0.],later,data,drives,args...;precision=Float32)
        @test early.gradient == [-0x1p-128,-0x1p-127]
        # Only the weak neighbor is selected. The second source sample
        # arrives too late to affect it, even with a large residual there.
        edge = FDTDConfig(5,5,1.,1.,4eps0,2,c.cpml,c.source,[3,4],[3,3])
        neighbor = falses(5,5)
        neighbor[4,3] = true
        drives = [0x1p-105,0x1p127]
        value = run_forward!(backend,edge,e,z,z,z,drives;precision=Float32)[2,2]
        @test abs(value) >= floatmin(Float32)
        shot = device_gradient(backend,[4.,0.],edge,zeros(2,2),drives,e,z,z,z,
                               neighbor,:both;precision=Float32)
        @test all(isapprox.(shot.gradient,value^2 .* [-.25,-.5];rtol=8eps(Float32)))
        for batch_size in 1:3
            shots = device_survey(backend,[4.,0.],fill(c,3),obs,waves,args...;precision=Float32,batch_size)
            @test shots.gradient == 6expected
            @test shots.misfit == 0x1p699
            @test shots.trajectory_bytes == 2batch_size*sizeof(Float32)
        end
    end
end

function test_float32_batch_storage()
    @testset "Float32 survey storage follows the largest batch" begin
        c = create_config(nx=9,ny=7,dx=.01,nt=16,npml=2,fc=6e8,src_ix=3,src_iy=4,
                          rx_iy=4,rx_ix_list=repeat([3,4,3,5],128))
        w = [1e-5; zeros(c.nt-1)]
        e,z = fill(3.,9,7),zeros(9,7)
        mask = falses(9,7)
        mask[3,4] = true
        obs = fill(.02,c.nt,length(c.rx_ix))
        solve(n,grad) = device_survey(KA.CPU(),[3.],fill(c,n),fill(obs,n),fill(w,n),
            e,z,z,z,mask,:eps_inf;precision=Float32,batch_size=2,gradient=grad)
        bytes(n,grad) = @allocated solve(n,grad)
        for grad in (false,true)
            single, many = solve(1,grad), solve(5,grad)
            @test many.misfit ≈ 5single.misfit rtol=8eps(Float64)
            if grad
                @test !iszero(single.gradient)
                @test many.gradient ≈ 5single.gradient rtol=8eps(Float64)
            end
            # Two additional batches fit in the same buffers. Allow the
            # bookkeeping to use up to one extra Float64 gather.
            bytes(2,grad)
            bytes(5,grad)
            @test bytes(5,grad)-bytes(2,grad) < sizeof(obs)
        end
    end
end

function test_device_ampere_range(backend)
    @testset "Finite source field with an unrepresentable Ampere coefficient" begin
        c = create_config(nx=7,ny=7,dx=.01,fc=4e8,npml=1,src_ix=4,src_iy=4,
                          rx_ix_list=[4],rx_iy=4,nt=1)
        large = fill(1e60,7,7)
        zero_map = zero(large)
        wave = [1e25]
        expected = c.dt*only(wave)/(c.dx*c.dy*eps0*large[4,4])
        @test floatmin(Float32) < Float32(expected) < floatmax(Float32)
        medium = MultiPoleDebyeMedium(reshape(zero_map,7,7,1),reshape(zero_map,7,7,1))
        mask = falses(7,7)
        mask[4,4] = true
        for (forward,physics) in ((run_forward!,(zero_map,zero_map)),(run_forward_multipole!,(medium,)))
            @test only(forward(c,large,physics...,zero_map,wave)) ≈ expected rtol=2eps()
            @test_throws ArgumentError forward(backend,c,large,physics...,zero_map,wave;precision=Float32)
            @test_throws ArgumentError device_survey(backend,large[mask],[c],[zeros(1,1)],[wave],
                large,physics...,zero_map,mask,:eps_inf;precision=Float32)
        end
        # Fixed outer electric nodes have no Ampere update.
        boundary = fill(2.,7,7)
        boundary[1,:] .= 1e60
        @test run_forward!(backend,c,boundary,zero_map,zero_map,zero_map,[1e-5];precision=Float32) ==
              run_forward!(backend,c,fill(2.,7,7),zero_map,zero_map,zero_map,[1e-5];precision=Float32)
    end
end

function test_batched_receiver_scales(backend)
    @testset "Independent residual scales in a Float32 shot batch" begin
        make_shot(i,rx) = create_config(nx=9,ny=7,dx=.013,fc=4e8,npml=1,nt=1,
                                         src_ix=i,src_iy=3,rx_ix_list=rx,rx_iy=3)
        shots = [make_shot(3,[3]),make_shot(7,[7,7])]
        eps_inf, rest = fill(2.,9,7), zeros(9,7)
        mask = falses(9,7)
        mask[3,3] = mask[7,3] = true
        waves = [[1e-4],[2e-4]]
        observed = [fill(1e60,1,1),zeros(1,2)]
        # At the first step only the collocated source contributes. Differentiate
        # E = dt*I/(area*(eps0*eps_inf + sigma*dt/2)) for each independent shot.
        expected = Float64[]
        for (c,src,obs) in zip(shots,waves,observed)
            field = c.dt*only(src)/(c.dx*c.dy*2eps0)
            ge = -sum(field .- obs)*field/2
            append!(expected,(ge,ge*c.dt/(2eps0)))
        end
        for width in (1,2)
            grad = device_survey(backend,[2.,0.,2.,0.],shots,observed,waves,eps_inf,
                                 rest,rest,rest,mask,:both;precision=Float32,batch_size=width).gradient
            @test all(isapprox.(grad,expected;rtol=3e-6))
        end
    end
end

function test_2d_device_range(backend)
    @testset "2D device gradient selection and dynamic range" begin
        c = create_config(nx=9,ny=8,dx=.012,fc=700e6,npml=1,nt=9,
                          src_ix=4,src_iy=4,rx_iy=4,rx_ix_list=[4,5])
        e,d,t,s = (fill(v,9,8) for v in (4.,1.2,.4e-9,.004))
        mask = falses(9,8)
        mask[4,4] = true
        w = zeros(c.nt)
        w[1] = 1e-5
        y = zeros(c.nt,2)
        args = (c,y,w,e,d,t,s,mask)
        fixed = (;backend,precision=Float32,lower_bound=4.,upper_bound=4.,max_iter=0,verbose=false)
        # A bounded finite difference has zero displacement for this fixed
        # coordinate. An adjoint can also report its nonzero normal derivative.
        @test only(run_fwi(args...;fixed...,use_ad=false).grad_norm_history) == 0
        @test only(run_fwi(args...;fixed...,use_ad=false,gradient_backend=:adjoint).grad_norm_history) > 0
        @test_throws ArgumentError run_forward!(backend,c,e,d,t,s,1e45w;precision=Float32)
        large = fill(1e45,size(y))
        loss = device_survey(backend,[4.],[c],[large],[w],e,d,t,s,mask,:eps_inf;precision=Float32,gradient=false)
        @test loss.misfit ≈ .5sum(abs2,large) rtol=1e-14
        # In the second case the residual and the source fit in Float32 but their
        # adjoint product does not. The residual is scaled by a power of two before
        # the Float32 transpose, so both gradients agree with Float64 to Float32 accuracy.
        strong = 1e22w
        @test all(isfinite,run_forward!(backend,c,e,d,t,s,strong;precision=Float32))
        # The Float64 reference runs on a backend with Float64 (Metal has none).
        reference = KA.supports_float64(backend) ? backend : KA.CPU()
        for (obs,src) in ((large,w),(y,strong))
            g32 = device_gradient(backend,[4.],c,obs,src,e,d,t,s,mask,:eps_inf;precision=Float32)
            g64 = device_gradient(reference,[4.],c,obs,src,e,d,t,s,mask,:eps_inf;precision=Float64)
            @test all(isfinite,g32.gradient) && isapprox(g32.gradient,g64.gradient;rtol=1e-5)
        end
    end
end

function test_float32_survey_fd(backend)
    @testset "Float32 finite differences on $(typeof(backend))" begin
        configs = [create_config(nx=31, ny=27, dx=0.01, fc=f, src_ix=i, src_iy=7,
                                 rx_ix_list=[6,12,18,25], rx_iy=8, npml=4, nt=400)
                   for (f,i) in ((280e6,8), (650e6,23))]
        waves = create_source.(configs)
        e, d, t, s = (fill(v,31,27) for v in (4.0, 2.5, 0.35e-9, 0.005))
        s[17,19] = 0.0
        mask = falses(size(e))
        mask[9,11] = mask[14,15] = mask[17,19] = mask[22,16] = true
        truth_e, truth_s = copy(e), copy(s)
        truth_e[13:18,13:16] .= 7.0
        truth_s[13:18,13:16] .= 0.014
        obs = [run_forward!(c,truth_e,d,t,truth_s,w) for (c,w) in zip(configs,waves)]
        args = (configs,obs,waves,e,d,t,s,mask)
        x = vec(permutedims(hcat(e[mask], s[mask])))
        lower, upper = repeat([1.0,0.0],4), repeat([25.0,0.1],4)
        scores(z) = device_survey(backend,z,args...,:both; precision=Float32,gradient=false).misfit
        scales = GPRADFWI._float32_fd_scales(x,configs,e,d,t,mask,:both)
        omega = 2pi * sqrt((280e6^2 + 650e6^2)/2)
        @test scales[2:2:end] ≈ fill(omega*eps0*(4+2.5/(1+(omega*0.35e-9)^2)),4)
        @test_throws DimensionMismatch fd_gradient(sum,x; scales=[1.0])
        @test_throws ArgumentError fd_gradient(sum,x; scales=zeros(length(x)))
        g = fd_gradient(scores, x; h=cbrt(Float64(eps(Float32))), lower, upper, scales)
        ref = sum(hand_adjoint_gradient(x,c,y,w,e,d,t,s,mask,:both) for (c,y,w) in zip(configs,obs,waves))
        for (mode,js) in ((:eps_inf,1:2:length(x)), (:sigma,2:2:length(x)), (:both,eachindex(x)))
            @test norm(g[js]-ref[js])/norm(ref[js]) < 0.002
            @test sign.(g[js]) == sign.(ref[js])
            result = run_fwi_multisource(args...; backend, precision=Float32, gradient_backend=:finite_difference,
                                         param_type=mode, max_iter=0, verbose=false)
            @test only(result.grad_norm_history) ≈ norm(g[js]) rtol=2e-12
        end
        # Differentiate along a mixed physical direction using Float64 traces.
        # The zero-conductivity coordinate stays fixed for the central oracle.
        direction = [1.0,0.010,-0.6,-0.012,0.3,0.008,-0.8,0.006]
        direction[findall(iszero,x)] .= 0.0
        h = 2e-4
        native(z) = sum(forward_misfit(z,c,y,w,e,d,t,s,mask,:both) for (c,y,w) in zip(configs,obs,waves))
        derivative = (native(x+h*direction)-native(x-h*direction))/(2h)
        @test dot(g,direction) ≈ derivative rtol=0.01
    end
end

@testset "Device surveys share read-only maps across durations" begin
    bk = KA.CPU()
    nx,ny = 96,80
    cs = [create_config(;nx,ny,dx=.01,fc=450e6,npml=3,nt,src_ix=6,
                        src_iy=7,rx_iy=7,rx_ix_list=[6,7,6]) for nt in (6,3,5,4)]
    waves = [[.001k; zeros(c.nt-1)] for (k,c) in pairs(cs)]
    obs = [fill(.03,c.nt,3) for c in cs]
    e,d,t,s = map(v -> fill(v,nx,ny),(4.,.8,.2e-9,.006))
    mask = falses(nx,ny)
    mask[6,7] = mask[7,8] = true
    x = [4.5,4.2]
    forward() = run_forward_survey(cs,waves,e,d,t,s;backend=bk)
    gradient() = device_survey(bk,x,cs,obs,waves,e,d,t,s,mask,:eps_inf)
    separate() = [run_forward!(bk,c,e,d,t,s,w) for (c,w) in zip(cs,waves)]
    singles() = [device_gradient(bk,x,c,o,w,e,d,t,s,mask,:eps_inf) for (c,o,w) in zip(cs,obs,waves)]
    for changed in (false,true)
        if changed
            c = cs[2]
            cs[2] = FDTDConfig(nx,ny,c.dx,c.dy,.8c.dt,c.nt,c.cpml,c.source,c.rx_ix,c.rx_iy)
        end
        @test forward() == separate()
        r, parts = gradient(), singles()
        @test r.misfit ≈ sum(p.misfit for p in parts) rtol=2e-15
        @test r.gradient ≈ sum(p.gradient for p in parts) rtol=2e-15
        @test r.trajectory_bytes == 7count(mask)*sizeof(Float64)
        if !changed
            bytes(f) = (f(); @allocated f())
            # Three extra durations would rebuild 15 host maps plus the device copies.
            @test bytes(separate) - bytes(forward) > 15sizeof(e)
            @test bytes(singles) - bytes(gradient) > 15sizeof(e)
        end
    end
end

@testset "Device gradients copy only active material maps" begin
    c = create_config(nx=96,ny=80,dx=.01,fc=500e6,npml=4,nt=3,src_ix=6,
                      src_iy=7,rx_iy=7,rx_ix_list=[6,7,6])
    e,d,t,s = map(v -> fill(v,c.nx,c.ny),(4.,.8,.2e-9,.006))
    mask = falses(size(e))
    mask[6,7] = mask[7,8] = true
    wave,obs = [.001,0.,0.], zeros(3,3)
    bk = KA.CPU()
    bytes(f) = (f(); @allocated f())
    single(x,k) = device_gradient(bk,x,c,obs,wave,e,d,t,s,mask,k)
    survey(x,k) = device_survey(bk,x,[c],[obs],[wave],e,d,t,s,mask,k)
    for evaluate in (single,survey)
        x = [4.,.006,4.,.006]
        both = evaluate(x,:both)
        joint = bytes(() -> evaluate(x,:both))
        for (i,k) in enumerate((:eps_inf,:sigma))
            active = x[i:2:end]
            r = evaluate(active,k)
            @test r.misfit == both.misfit && r.gradient == both.gradient[i:2:end]
            # Only the active map needs a copy. Two selected cells keep
            # packing and accumulation differences below half a full map.
            @test joint - bytes(() -> evaluate(active,k)) >= sizeof(e) ÷ 2
        end
    end
end
