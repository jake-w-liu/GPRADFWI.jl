using GPRADFWI, LinearAlgebra, Statistics
import KernelAbstractions as KA

function benchmark_problem3d()
    grid = YeeGrid3D(59,45,35; spacing=(.009,.010,.011), npml=(5,4,4))
    n = size(grid)
    ei = [k < 12 ? 3.0 : 4.5 for i in 1:n[1], j in 1:n[2], k in 1:n[3]]
    sigma = [k < 12 ? .002 : .006 for i in 1:n[1], j in 1:n[2], k in 1:n[3]]
    medium(e,s) = DebyeModel3D(e,s; strengths=(1.7,.5), relaxation_times=(.19e-9,.82e-9))
    model = medium(ei,sigma)
    mask = falses(n)
    mask[22:36,16:29,12:23] .= true
    et,st = copy(ei),copy(sigma)
    et[25:31,19:26,12:17] .+= 2
    st[25:31,19:26,12:17] .+= .012
    source = YeePoint3D(25,20,10,:Ey)
    receivers = [YeePoint3D(i,22,10,c) for i in 20:3:38 for c in (:Ex,:Ey,:Ez,:Hx,:Hy,:Hz)]
    t = ((1:180) .- .5) .* grid.dt
    a = (pi*1.1e9 .* (t .- .7e-9)).^2
    waveform = 1e-6 .* (1 .- 2a) .* exp.(-a)
    observations = forward3d(grid,medium(et,st),source,receivers,waveform)
    return (;grid,model,source,receivers,waveform,observations,mask)
end

function benchmark_solver3d(io,device,label,driver,device_allocated;repeats=3)
    q = benchmark_problem3d()
    traces(b,T) = forward3d(q.grid,q.model,q.source,q.receivers,q.waveform;backend=b,precision=T)
    gradient(b,T) = gradient3d(q.grid,q.model,q.source,q.receivers,q.waveform,q.observations;
                                mask=q.mask,backend=b,precision=T)
    ref = traces(nothing,Float64)
    adj = gradient(nothing,Float64)
    adj.misfit > 0 || error("the benchmark must scatter a nonzero signal")
    rel(x,y) = norm(x-y)/norm(y)
    println(io,"# Warm public calls include material setup, field allocation, receiver transfers and synchronization.")
    println(io,"# Julia=$VERSION, CPU=$(Sys.cpu_info()[1].model), threads=$(Threads.nthreads()), device=$label, $driver, KernelAbstractions=$(Base.pkgversion(KA)), OS=$(Sys.KERNEL)")
    println(io,"backend,precision,operation,nx,ny,nz,nt,poles,channels,mask_voxels,repeats,median_seconds,minimum_seconds,median_gc_seconds,host_alloc_bytes,device_alloc_bytes,retained_history_bytes,max_channel_relative_l2,eps_gradient_relative_l2,sigma_gradient_relative_l2,relative_loss_error")
    devices = isnothing(device) ? [("cpu",nothing)] : [("cpu",nothing),(string(nameof(typeof(device))),device)]
    for (name,b) in devices
        types = isnothing(b) || KA.supports_float64(b) ? (Float64,Float32) : (Float32,)
        for T in types
            wave = traces(b,T)
            err = maximum(rel(view(wave,:,i),view(ref,:,i)) for i in axes(ref,2) if norm(view(ref,:,i))>0)
            tol = T === Float64 ? 1e-10 : 2e-4
            err < tol || error("maximum channel error $err")
            for operation in (:forward,:gradient)
                f = operation===:forward ? () -> traces(b,T) : () -> gradient(b,T)
                result = f()
                de,ds,dl,history = if operation===:gradient
                    re = rel(result.gradient.eps_inf,adj.gradient.eps_inf)
                    rs = rel(result.gradient.sigma,adj.gradient.sigma)
                    rl = abs(result.misfit-adj.misfit)/adj.misfit
                    max(re,rs,rl) < tol || error("gradient or objective discrepancy $((re,rs,rl))")
                    (re,rs,rl,result.stats.electric_tape_bytes+result.stats.polarization_tape_bytes)
                else
                    (NaN,NaN,NaN,0)
                end
                times,bytes,gc = Float64[],Int[],Float64[]
                for _ in 1:repeats
                    GC.gc()
                    trial = @timed f()
                    push!(times,trial.time)
                    push!(bytes,trial.bytes)
                    push!(gc,trial.gctime)
                end
                gpu_bytes = isnothing(b) ? 0 : isnothing(device_allocated) ? NaN : device_allocated(f)
                row = (name,T,operation,size(q.grid)...,length(q.waveform),length(q.model.strengths),
                       length(q.receivers),count(q.mask),repeats,median(times),minimum(times),median(gc),
                       round(Int,median(bytes)),gpu_bytes,history,err,de,ds,dl)
                println(io,join(row,','))
                flush(io)
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) in (1,2) || error("usage: benchmark_3d.jl cpu|cuda|metal [output.csv]")
    if ARGS[1] == "cuda"
        @eval using CUDA
        CUDA.functional(true) || error("no functional CUDA device")
        @eval solver_allocated(f) = CUDA.@allocated f()
        b,label,driver,allocation = CUDA.CUDABackend(),CUDA.name(CUDA.device()),"CUDA.jl $(Base.pkgversion(CUDA))",solver_allocated
    elseif ARGS[1] == "metal"
        @eval using Metal
        Metal.functional() || error("no functional Metal device")
        b,label,driver,allocation = Metal.MetalBackend(),string(Metal.device()),"Metal.jl $(Base.pkgversion(Metal))",nothing
    elseif ARGS[1] == "cpu"
        b,label,driver,allocation = nothing,"CPU","native",nothing
    else
        error("choose cpu, cuda or metal")
    end
    if length(ARGS) == 1
        benchmark_solver3d(stdout,b,label,driver,allocation)
    else
        open(io -> benchmark_solver3d(io,b,label,driver,allocation),ARGS[2],"w")
    end
end
