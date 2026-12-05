# Fit a layered host using four transmitters, score the fifth, then invert the
# same 2,091 cells for 15 iterations using all five shots in each comparison.
module PrimaryBackground
using GPRADFWI, Statistics, LinearAlgebra, Printf
include("full_domain_problem.jl")
import GPRADFWI: TraceFit

function host_maps(ctx,x)
    upper, lower, interface, strength, relaxation, conductivity = x
    e = ones(ctx.nx,ctx.ny)
    d,t,s = zero(e),zero(e),zero(e)
    for j in ctx.surface_j:ctx.ny
        w = clamp((j - interface + 3.5)/7,0,1)
        e[:,j] .= (1-w)*upper+w*lower
        d[:,j] .= strength*((1-w)*4+w*12)
        t[:,j] .= relaxation*((1-w)*0.3e-9+w*1e-9)
        s[:,j] .= conductivity*((1-w)*0.005+w*0.02)
    end
    return e,d,t,s
end

function run_comparison(output;backend=nothing,precision=Float64,
                        batch_size=isnothing(backend) ? 1 : 5)
    mkpath(output)
    ctx = build_full_domain_context()
    forward(c,m,w) = isnothing(backend) ? run_forward!(c,m...,w) :
                        run_forward!(backend,c,m...,w;precision)
    train = [1,2,4,5]
    holdout = 3
    function predict(x)
        m = host_maps(ctx,x)
        return reduce(vcat,[vec(forward(ctx.configs[k],m,ctx.src_waveforms[k])) for k in train])
    end
    obs = reduce(vcat,vec.(ctx.obs_datas_clean[train]))
    # The initial interface is 5 cm shallower and smoothed over eight cells.
    initial = [4.4,5.4,135.5,0.8,1.25,1.2]
    lo,hi = [2.,2.,115.,0.4,0.4,0.4], [8.,14.,158.,2.,2.,2.]
    calibrated, history = TraceFit.fit_traces(predict,obs,initial,[1.,1.,8.,0.2,0.2,0.2],lo,hi;
                                              max_iter=8,ridge=1e-2)
    target = ctx.param_mask .& (ctx.eps_inf_true .== 15)
    cy = (ctx.inv_y_lo+ctx.inv_y_hi)÷2
    ring = [ctx.param_mask[i,j] && 12^2 <= (i-ctx.pipe_cx)^2+(j-cy)^2 <= 16^2
            for i in 1:ctx.nx, j in 1:ctx.ny]
    contrast(m) = median(m[target])-median(m[ring])
    open(joinpath(output,"primary_background.csv"),"w") do io
        println(io,"# Four shots for host fitting, center shot for host validation, all five for field inversion; batch_size=$batch_size, precision=$precision")
        println(io,"case,eps_upper,eps_lower,interface_cell,strength_scale,tau_scale,sigma_scale,host_train_loss,host_holdout_loss,iterations,loss_initial,loss_final,loss_reduction_pct,eps_rmse,median_contrast_recovery_pct")
        for (label,x) in (("fixed",initial),("estimated",calibrated))
            m = host_maps(ctx,x)
            held = compute_misfit(forward(ctx.configs[holdout],m,ctx.src_waveforms[holdout]),
                                  ctx.obs_datas_clean[holdout])
            fit = run_fwi_multisource(ctx.configs,ctx.obs_datas_clean,ctx.src_waveforms,m...,
                                      ctx.param_mask;gradient_backend=:adjoint,backend,precision,batch_size,
                                      lambda=1.,max_iter=15,verbose=false)
            f0,f1 = first(fit.loss_history),last(fit.loss_history)
            rmse = sqrt(mean(abs2,(fit.eps_inf_est-ctx.eps_inf_true)[ctx.param_mask]))
            vals = (label,x...,label=="fixed" ? first(history) : last(history),held,fit.n_iter,
                    f0,f1,100*(1-f1/f0),rmse,100*contrast(fit.eps_inf_est)/contrast(ctx.eps_inf_true))
            println(io,join(vals,','))
            flush(io)
        end
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) in (1,2) || error("usage: run_primary_background.jl output_directory [cpu|cuda|metal]")
    accelerator = length(ARGS)==1 ? "cpu" : ARGS[2]
    if accelerator=="cuda"
        @eval using CUDA
        PrimaryBackground.run_comparison(ARGS[1];backend=CUDA.CUDABackend())
    elseif accelerator=="metal"
        @eval using Metal
        PrimaryBackground.run_comparison(ARGS[1];backend=Metal.MetalBackend(),precision=Float32)
    elseif accelerator=="cpu"
        PrimaryBackground.run_comparison(ARGS[1])
    else
        error("unknown backend $accelerator")
    end
end
