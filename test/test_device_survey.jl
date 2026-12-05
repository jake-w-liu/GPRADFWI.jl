using Test, LinearAlgebra, GPRADFWI
import KernelAbstractions as KA

function test_device_survey(backend; precisions=(Float64, Float32))
    @testset "Batched survey on $(typeof(backend))" begin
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

        for physics in ((deps,tau), (medium,))
            raw = [length(physics)==1 ?
                   run_forward_multipole!(configs[k],eps_bg,medium,sigma,waves[k]) :
                   run_forward!(configs[k],eps_bg,deps,tau,sigma,waves[k]) for k in eachindex(configs)]
            @test run_forward_survey(configs,waves,eps_bg,physics...,sigma) == raw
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
                @test result.misfit ≈ expected_loss rtol=tol
                @test result.gradient[1:2:end] ≈ expected[1:2:end] rtol=tol
                @test result.gradient[2:2:end] ≈ expected[2:2:end] rtol=tol
                # Both constitutive parameters at the under-resolved source pole.
                @test isapprox(result.gradient[1], expected[1]; rtol=tol)
                @test isapprox(result.gradient[2], expected[2]; rtol=tol)
                @test result.trajectory_bytes == sizeof(T)*count(mask)*(c1.nt+1)*min(3,width)
            end
            loss_only = GPRADFWI.device_survey(backend,args...; batch_size=2, gradient=false)
            @test loss_only.misfit ≈ expected_loss rtol=2e-13
            @test isnothing(loss_only.gradient)
            @test loss_only.trajectory_bytes == 0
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
            default_type = KA.supports_float64(backend) ? Float64 : Float32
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
end
