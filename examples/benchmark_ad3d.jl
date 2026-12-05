using GPRADFWI, LinearAlgebra, Statistics

function ad3d_trial(method)
    g = YeeGrid3D(27,23,19;spacing=(.012,.010,.011),npml=3)
    medium(e) = DebyeModel3D(e,.006;strengths=2.1,relaxation_times=.27e-9)
    m = medium(4.2)
    src = YeePoint3D(10,10,7,:Ey)
    rx = [YeePoint3D(i,12,8,c) for i in 7:3:22 for c in (:Ex,:Ey,:Ez,:Hx,:Hy,:Hz)]
    mask = falses(size(g))
    mask[8:19,9:16,9:14] .= true
    truth = fill(4.2,size(g))
    truth[mask] .+= .8
    t = (1:112) .- 18
    w = 1e-6 .* exp.(-(t ./ 6).^2) .* cos.(.2 .* t)
    data = forward3d(g,medium(truth),src,rx,w)
    ref = gradient3d(g,m,src,rx,w,data;mask)
    block = method=="one_block" ? length(w) : ceil(Int,sqrt(length(w)))
    function evaluate(wave,observed)
        method=="compact_adjoint" && return gradient3d(g,m,src,rx,wave,observed;mask)
        return ad_gradient3d(g,m,src,rx,wave,observed;mask,block_size=block)
    end
    # Compile each method on a shorter time window before measuring the full shot.
    evaluate(w[1:6],data[1:6,:])
    times,allocs = Float64[],Int[]
    result = ref
    for _ in 1:3
        GC.gc()
        run = @timed evaluate(w,data)
        result = run.value
        push!(times,run.time)
        push!(allocs,run.bytes)
    end
    peak_rss = Int(Sys.maxrss())
    err(a,b) = norm(a-b)/norm(b)
    de = err(result.gradient.eps_inf,ref.gradient.eps_inf)
    ds = err(result.gradient.sigma,ref.gradient.sigma)
    de < 5e-11 && ds < 5e-11 && result.misfit ≈ ref.misfit || error("3D gradient mismatch")
    if method=="compact_adjoint"
        saved = result.stats.electric_tape_bytes+result.stats.polarization_tape_bytes
        checkpoints,replayed = 0,0
    else
        saved = result.stats.checkpoint_bytes
        checkpoints,replayed = result.stats.checkpoints,result.stats.replayed_steps
    end
    println(join((method,size(g)...,length(w),count(mask),Threads.nthreads(),3,
                  median(times),minimum(times),Int(median(allocs)),peak_rss,saved,
                  checkpoints,replayed,de,ds),','))
end

function compare_ad3d(io)
    println(io,"# Independent processes; warm single-thread Julia $VERSION, Enzyme $(Base.pkgversion(GPRADFWI.Enzyme)), $(Sys.cpu_info()[1].model), $(Sys.KERNEL).")
    println(io,"# RSS is the whole-process high-water mark including compilation. Explicit persistent history excludes Enzyme's temporary tape.")
    println(io,"method,nx,ny,nz,nt,mask_voxels,threads,repeats,median_seconds,minimum_seconds,host_alloc_bytes,peak_rss_bytes,explicit_persistent_history_bytes,checkpoints,replayed_steps,eps_gradient_relative_l2,sigma_gradient_relative_l2")
    for method in ("compact_adjoint","one_block","checkpointed")
        project = dirname(Base.active_project())
        worker = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$project $(@__FILE__) --trial $method`
        write(io,read(worker,String))
        flush(io)
    end
end

if abspath(PROGRAM_FILE)==@__FILE__
    if length(ARGS)==2 && ARGS[1]=="--trial" && ARGS[2] in ("compact_adjoint","one_block","checkpointed")
        ad3d_trial(ARGS[2])
    elseif isempty(ARGS)
        compare_ad3d(stdout)
    elseif length(ARGS)==1
        open(compare_ad3d,only(ARGS),"w")
    else
        error("usage: benchmark_ad3d.jl [output.csv]")
    end
end
