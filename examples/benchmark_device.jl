using GPRADFWI, LinearAlgebra, Printf, Statistics
import KernelAbstractions as KA
include("full_domain_problem.jl")

function survey_benchmark(backend, device_name, io=stdout; precision=Float64, repeats=5,
                          device_allocation=nothing, driver_package="")
    repeats >= 2 || throw(ArgumentError("at least two timed repetitions are required"))
    ctx = build_full_domain_context()
    ei, deps, tau, sigma = build_initial_model(ctx)
    mask = ctx.param_mask
    x = ei[mask]
    configs, obs, waves = ctx.configs, ctx.obs_datas_clean, ctx.src_waveforms
    args(k) = (x, configs[k], obs[k], waves[k], ei, deps, tau, sigma, mask, :eps_inf)
    function separate(dev, with_gradient)
        loss = 0.0
        gradient = with_gradient ? zeros(length(x)) : nothing
        peak = 0
        for k in eachindex(configs)
            if with_gradient
                if isnothing(dev)
                    res = hand_adjoint_gradient(args(k)...; return_value=true)
                    payload = sizeof(Float64)*length(x)*(configs[k].nt+1)
                else
                    res = device_gradient(dev,args(k)...; precision)
                    payload = res.trajectory_bytes
                end
                loss += res.misfit
                gradient .+= res.gradient
                peak = max(peak, payload)
            elseif isnothing(dev)
                loss += forward_misfit(args(k)...)
            else
                loss += device_survey(dev,x,configs[k:k],obs[k:k],waves[k:k],ei,deps,tau,
                                      sigma,mask,:eps_inf; precision,gradient=false).misfit
            end
        end
        return (; misfit=loss, gradient, trajectory_bytes=peak)
    end
    batched(b, g) = device_survey(backend,x,configs,obs,waves,ei,deps,tau,sigma,mask,
                                   :eps_inf; precision,batch_size=b,gradient=g)
    # Check field parity separately so objective accuracy cannot hide trace errors.
    err2, energy = 0.0, 0.0
    for k in eachindex(configs)
        a = (configs[k],ei,deps,tau,sigma,waves[k])
        ref = run_forward!(a...)
        dev = run_forward!(backend,a...; precision)
        err2 += sum(abs2,dev-ref)
        energy += sum(abs2,ref)
    end
    trace_error = sqrt(err2/energy)
    physical_ref = separate(nothing,true)
    physical_ref.misfit > 0 && norm(physical_ref.gradient) > 0 || error("zero reference")
    tol = precision === Float64 ? 1e-10 : 2e-4
    trace_error < tol || error("trace discrepancy $trace_error")

    println(io,"# Warm end-to-end survey, including acquisition setup, transfers and synchronization")
    println(io,"# device=$device_name, driver_package=$driver_package, KernelAbstractions=$(Base.pkgversion(KA)), CPU=$(Sys.cpu_info()[1].model), OS=$(Sys.KERNEL), Julia=$VERSION, threads=$(Threads.nthreads())")
    println(io,"backend,execution,batch_size,operation,precision,nx,ny,nt,shots,receivers_per_shot,parameters,repeats,median_seconds,minimum_seconds,host_alloc_bytes,device_alloc_bytes,peak_trajectory_bytes,objective,objective_relative_error,gradient_relative_l2,trace_relative_l2")
    c = first(configs)
    function row(f, label, execution, b, g, dev)
        res = f() # Warm the exact operation and check its returned value.
        loss_error = abs(res.misfit-physical_ref.misfit)/physical_ref.misfit
        grad_error = g ? norm(res.gradient-physical_ref.gradient)/norm(physical_ref.gradient) : 0.0
        max(loss_error,grad_error) < tol || error("objective/gradient discrepancy $loss_error, $grad_error")
        times = Float64[]
        allocations = Int[]
        for _ in 1:repeats
            GC.gc()
            sample = @timed f()
            push!(times,sample.time)
            push!(allocations,sample.bytes)
        end
        device_bytes = !dev ? 0 : isnothing(device_allocation) ? NaN : device_allocation(f)
        values = (label,execution,b,g ? "adjoint" : "objective",dev ? precision : Float64,
                  c.nx,c.ny,c.nt,length(configs),length(c.rx_ix),length(x),repeats,
                  median(times),minimum(times),round(Int,median(allocations)),device_bytes,
                  res.trajectory_bytes,res.misfit,loss_error,g ? grad_error : NaN,dev ? trace_error : 0)
        println(io,join(values,','))
        flush(io)
    end
    label = string(nameof(typeof(backend)))
    for g in (false,true)
        row(() -> separate(nothing,g),"cpu","separate",1,g,false)
        row(() -> separate(backend,g),label,"separate",1,g,true)
        for b in unique([1,2,length(configs)])
            row(() -> batched(b,g),label,"survey",b,g,true)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) in (1,2,3) || error("usage: benchmark_device.jl cuda|metal|cpu [output.csv [Float32|Float64]]")
    allocation = nothing
    if ARGS[1] == "cuda"
        @eval using CUDA
        CUDA.functional(true) || error("no functional CUDA device")
        @eval cuda_allocated(f) = CUDA.@allocated f()
        allocation = cuda_allocated
        device, label, T = CUDA.CUDABackend(), CUDA.name(CUDA.device()), Float64
        driver = "CUDA.jl $(Base.pkgversion(CUDA))"
    elseif ARGS[1] == "metal"
        @eval using Metal
        Metal.functional() || error("no functional Metal device")
        device, label, T = Metal.MetalBackend(), string(Metal.device()), Float32
        driver = "Metal.jl $(Base.pkgversion(Metal))"
    elseif ARGS[1] == "cpu"
        device, label, T, driver = KA.CPU(), Sys.CPU_NAME, Float64, ""
    else
        error("unknown backend $(ARGS[1])")
    end
    if length(ARGS) == 3
        T = get(Dict("Float32"=>Float32,"Float64"=>Float64),ARGS[3],nothing)
        isnothing(T) && error("unknown precision $(ARGS[3])")
    end
    run_benchmark(io) = survey_benchmark(device,label,io;precision=T,device_allocation=allocation,
                                         driver_package=driver)
    length(ARGS) >= 2 ? open(run_benchmark,ARGS[2],"w") : run_benchmark(stdout)
end
