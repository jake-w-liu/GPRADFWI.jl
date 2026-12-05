# Run the five-shot primary survey with identical bounds, regularization and iteration budget.
using GPRADFWI, Statistics, Printf
include("full_domain_problem.jl")

function run_survey_inversions(output; backend=nothing, precision=Float64, max_iter=50,
                               batch_size=isnothing(backend) ? 1 : 5)
    mkpath(output)
    ctx = build_full_domain_context()
    ei,deps,tau,sg = build_initial_model(ctx)
    mask = ctx.param_mask
    # The truth defines evaluation regions only. The optimizer varies every selected cell.
    target = mask .& (ctx.eps_inf_true .!= ei)
    host = mask .& .!target
    cases = ((:single,:eps_inf,1.0),(:joint_unscaled,:both,1.0),
             (:joint_scaled,:both,median(sg[mask])/median(ei[mask])))
    open(joinpath(output,"primary_inversion.csv"),"w") do io
        c = first(ctx.configs)
        println(io,"# $(c.nx)x$(c.ny), nt=$(c.nt), $(length(ctx.configs)) shots, $(length(c.rx_ix)) channels per shot, $(count(mask)) active cells")
        println(io,"# backend=$(isnothing(backend) ? :cpu : nameof(typeof(backend))), batch_size=$batch_size, precision=$precision, Julia=$VERSION, iteration_budget=$max_iter, lambda_eps=1, lambda_sigma=10000")
        println(io,"case,sigma_scale,iterations,wall_seconds,loss_initial,loss_final,loss_reduction_pct,eps_peak_true,eps_peak_est,eps_peak_recovery_pct,eps_rmse,sigma_rmse,sigma_true_contrast_Spm,sigma_est_contrast_Spm")
        for (name,kind,scale) in cases
            elapsed = @elapsed result = run_fwi_multisource(ctx.configs,ctx.obs_datas_clean,
                ctx.src_waveforms,ei,deps,tau,sg,mask; gradient_backend=:adjoint,
                backend,precision,batch_size,max_iter,param_type=kind,eps_scale=1.0,sigma_scale=scale,
                lambda=1.0,lambda_sigma=1e4,verbose=false)
            e,s = result.eps_inf_est, result.sigma_est
            initial, final = first(result.loss_history),last(result.loss_history)
            truth_peak, est_peak = maximum(ctx.eps_inf_true[mask]), maximum(e[mask])
            open(joinpath(output,"primary_$(name)_history.csv"),"w") do history
                println(history,"iteration,loss_total,loss_data,reg_eps,reg_sigma")
                for k in eachindex(result.loss_history)
                    println(history,join((k-1,result.loss_history[k],result.loss_data_history[k],
                            result.loss_reg_eps_history[k],result.loss_reg_sigma_history[k]),','))
                end
            end
            @printf(io,"%s,%.12g,%d,%.9g,%.12g,%.12g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
                    name,scale,result.n_iter,elapsed,initial,final,100*(1-final/initial),
                    truth_peak,est_peak,100*est_peak/truth_peak,
                    sqrt(mean(abs2,e[mask]-ctx.eps_inf_true[mask])),
                    sqrt(mean(abs2,s[mask]-ctx.sigma_true[mask])),
                    mean(ctx.sigma_true[target])-mean(ctx.sigma_true[host]),
                    mean(s[target])-mean(s[host]))
            flush(io)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) in (1,2) || error("usage: run_survey_inversions.jl output_directory [cpu|cuda|metal]")
    backend = length(ARGS)==1 ? "cpu" : ARGS[2]
    if backend == "cpu"
        run_survey_inversions(ARGS[1])
    elseif backend == "cuda"
        @eval using CUDA
        run_survey_inversions(ARGS[1];backend=CUDA.CUDABackend())
    elseif backend == "metal"
        @eval using Metal
        run_survey_inversions(ARGS[1];backend=Metal.MetalBackend(),precision=Float32)
    else
        error("unknown backend $backend")
    end
end
