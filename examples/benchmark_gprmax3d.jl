# julia --project=. examples/benchmark_gprmax3d.jl OUT.csv GPRMAX_PYTHON cpu 1,4 5 standard
# For CUDA, start Julia in an environment containing CUDA and pass a Python
# interpreter containing gprMax 4.0.2 and PyCUDA with a working NVCC toolchain.
# Run CPU and CUDA invocations sequentially to merge their rows into one file.
# Threads count native Julia or gprMax OpenMP host workers. Each CUDA case
# uses one GPU with the requested host worker count.
# The second and third cases share continuum Debye properties and six-cell
# cubic PML profiles across the two codes. Each uses its production time
# discretisation. The first receiver lies beyond the interface in the layered
# case. Both solve the sampled gprMax dipole moment without fitting amplitude.
# Error columns compare the two time-aligned gathers and repeat on both rows.
# A component below 1e-5 of its largest E or H channel is assessed against
# that group's scale, so symmetry-null components never divide by roundoff.
# Each timed warm repetition advances all nt steps and returns the gather to
# host memory. State bytes count electric, magnetic, pole and CPML histories.
# Material bytes include coefficient tables, edge IDs and CPML profiles.
# Receiver bytes include in-loop numerical arrays for gathers and indexing.
# The sum excludes immutable grid metadata, source/input data and allocator
# overhead. Process peak RSS is the worker's OS lifetime host peak, including
# runtime, compilation, model construction and any host staging on GPU runs.
module GPRMax3DBenchmark
using GPRADFWI, DelimitedFiles, LinearAlgebra, Statistics
include(joinpath(@__DIR__, "provenance.jl"))

const components = (:Ex,:Ey,:Ez,:Hx,:Hy,:Hz)
const worker_py = joinpath(@__DIR__,"gprmax3d_worker.py")
const columns = ("case","backend","threads","precision_bits","solver","gprmax_version","julia_version",
    "cells_x","cells_y","cells_z","spacing_m","npml","dt_s","steps","receiver_channels",
    "repetitions","median_loop_s","min_loop_s","max_loop_s","trial_loop_s",
    "state_bytes","coefficient_id_bytes","process_peak_rss_bytes","electric_relative_l2",
    "magnetic_relative_l2","worst_resolved_channel_relative_l2","null_relative_leakage",
    "resolved_channels","speedup_vs_gprmax","receiver_bytes","field_material_receiver_bytes",
    "gprmax_reported_median_s","cpu_model","gpu_model","operating_system","python_version",
    "julia_cuda_version","pycuda_version","cuda_driver_api_version")

arraybytes(a) = sizeof(eltype(a))*length(a)
arraybytes(a::Number) = sizeof(a)
arraybytes(a::Tuple) = sum(arraybytes,a;init=0)

function environment(python,device)
    os,py,gpu,driver,pycuda = split(strip(read(`$python $worker_py --environment $device`,String)),'|')
    if device=="cuda"
        @eval using CUDA
        jcuda=@eval string(Base.pkgversion(CUDA))
    else
        jcuda="none"
    end
    cpu=first(Sys.cpu_info()).model
    return map(x->replace(x,','=>' '),(cpu,gpu,os,py,jcuda,pycuda,driver))
end

function coordinates(cells)
    nx,ny,nz=cells
    source=(nx÷3+1,ny÷2-2,nz÷2)
    rx=[YeePoint3D((source .+ offset)...,c) for offset in ((7,5,6),(-4,4,-5)) for c in components]
    return YeePoint3D(source...,:Ez),rx
end

function medium(case,grid,source)
    case=="ohmic_pec" && return DebyeModel3D(3.24,.004)
    case=="debye_cpml" && return DebyeModel3D(3.24,.004;strengths=1.8,relaxation_times=3e-10)
    case=="layered_debye_cpml" || error("unknown material case $case")
    property(a,b) = [i>=source.ix+3 ? b : a for i in 1:grid.nx,j in 1:grid.ny,k in 1:grid.nz]
    return DebyeModel3D(property(3.24,5.),property(.004,.011);strengths=property(1.8,1.2),
                        relaxation_times=property(3e-10,4.5e-10))
end

function trace_errors(values,reference)
    # The recorded clocks differ by one row. Each solver advances nt steps.
    x,y = @view(values[1:end-1,:]),@view(reference[2:end,:])
    err=x-y
    group = map((1:3,4:6)) do c
        cols=vcat(collect(c),collect(c).+6)
        norm(err[:,cols])/norm(y[:,cols])
    end
    norms=[norm(col) for col in eachcol(y)]
    diffs=[norm(col) for col in eachcol(err)]
    worst,leak,number=0.,0.,0
    for j in axes(y,2)
        local_group=mod1(j,6)<=3 ? (1,2,3,7,8,9) : (4,5,6,10,11,12)
        reference_scale=maximum(k->norms[k],local_group)
        if norms[j]>1e-5*reference_scale
            worst=max(worst,diffs[j]/norms[j])
            number+=1
        else
            leak=max(leak,diffs[j]/reference_scale)
        end
    end
    return (;e=group[1],h=group[2],worst,leak,number)
end

function timed_shot!(ctx,state,src,density,record)
    GPRADFWI._yee3_record_shot!(ctx,state,src,density,record)
    # gprMax's timed finalisation returns the receiver arrays to host memory.
    return record.values isa Matrix ? record.values : Array(record.values)
end

function julia_worker(folder,case,device,bits,threads,repeats,nt,cells)
    Threads.nthreads()==threads || error("Julia worker thread count differs from gprMax")
    T=bits==32 ? Float32 : Float64
    if device=="cuda"
        @eval using CUDA
        CUDA.functional(true) || error("CUDA device unavailable")
        CUDA.allowscalar(false)
        backend=Base.invokelatest(CUDA.CUDABackend)
    else
        backend=nothing
    end
    vals=readdlm(joinpath(folder,"reference.csv"),',',Float64)
    gpr=readdlm(joinpath(folder,"gprmax.csv"),',',Float64;skipstart=1)
    dt=first(@view gpr[:,5])
    p=case=="ohmic_pec" ? 0 : 6
    grid=YeeGrid3D((cells .+ 1)...;spacing=.008,dt,npml=p,order=3,kappa_max=1.,reflection=1e-6)
    source,rx=coordinates(cells)
    model=medium(case,grid,source)
    # Setup, HDF5/CSV I/O, and the first full compilation/warmup solve are
    # outside the recorded time. Subsequent shots start from a zero state.
    ctx=GPRADFWI._yee3_prepare(grid,model,backend,T;compact=true)
    state=GPRADFWI._yee3_state(ctx.backend,ctx.g,length(model.strengths),T)
    src=GPRADFWI._yee3_point(grid,source;source=true)
    rec=GPRADFWI._yee3_recorder(ctx,grid,rx,nt,T)
    density=T.(vals[:,1]./prod(grid.spacing))
    length(density)==nt || error("wrong gprMax time window")
    Base.invokelatest(timed_shot!,ctx,state,src,density,rec)
    samples=Float64[]
    result=Matrix{T}(undef,0,0)
    for _ in 1:repeats
        GPRADFWI._yee3_initialize!(state,ctx.g,nothing,true)
        GPRADFWI._yee3_synchronize(ctx.backend)
        start=time_ns()
        result=timed_shot!(ctx,state,src,density,rec)
        push!(samples,(time_ns()-start)*1e-9)
    end
    peak=Sys.maxrss()
    statebytes=sum(group->sum(arraybytes,group),state)
    coeffbytes=sum(arraybytes,ctx.dc)+sum(group->sum(axis->sum(arraybytes,axis),group),ctx.profiles)
    receiverbytes=sum(arraybytes,rec)
    e=trace_errors(result,vals[:,2:end])
    # Conductive PEC media have a common update. Dispersive media and PML
    # use independent discretisations of the same continuous constitutive laws.
    tolerance=case=="ohmic_pec" ? (T===Float64 ? 1e-7 : 2e-4) : .01
    e.number>=10 && max(e.e,e.h,e.worst,e.leak)<=tolerance ||
        error("unmatched waveform in $case at $bits bits: $e, required $tolerance")
    open(joinpath(folder,"julia.csv"),"w") do io
        println(io,"seconds,state_bytes,coefficient_id_bytes,process_peak_rss_bytes,dt_s,Eerror,Herror,worst,null,channels,receiver_bytes")
        for time in samples
            println(io,join((time,statebytes,coeffbytes,peak,dt,e.e,e.h,e.worst,e.leak,e.number,receiverbytes),','))
        end
    end
end

function pairs_for(folder,case,device,bits,threads,repeats,nt,cells,python,machine)
    run(`$python $worker_py $folder $case $device $bits $threads $repeats $nt $cells`)
    project=dirname(Base.active_project())
    run(`$(Base.julia_cmd()) --startup-file=no --threads=$threads --project=$project $(@__FILE__) --worker $folder $case $device $bits $threads $repeats $nt $cells`)
    g=readdlm(joinpath(folder,"gprmax.csv"),',',Float64;skipstart=1)
    j=readdlm(joinpath(folder,"julia.csv"),',',Float64;skipstart=1)
    size(g,1)==size(j,1)==repeats || error("missing benchmark repetitions")
    rows=String[]
    for (name,records) in (("gprMax",g),("GPRADFWI",j))
        times=records[:,1]
        rxbytes=Int(name=="gprMax" ? g[1,6] : j[1,11])
        meta=(case,device,threads,bits,name,"4.0.2",VERSION,cells...,0.008,case=="ohmic_pec" ? 0 : 6,
              records[1,5],nt,12,repeats,median(times),minimum(times),maximum(times),join(times,'|'),
              Int(records[1,2]),Int(records[1,3]),Int(records[1,4]),j[1,6],j[1,7],j[1,8],j[1,9],
              Int(j[1,10]),median(g[:,1])/median(times),rxbytes,Int(records[1,2]+records[1,3])+rxbytes,
              median(g[:,7]),machine...)
        push!(rows,join(meta,','))
    end
    return rows
end

# Compare the CUDA samples from two runs of this driver on the same device.
# Revisions identify the committed forward source; the blob hashes refer to
# the exact contents of src/yee3d.jl, independently of unrelated working files.
# The normalized speedup divides each Julia median by its campaign's gprMax
# median before comparing revisions, accounting for changes in reference speed.
function cuda_trials(path)
    lines=readlines(path)
    names=split(first(lines),',')
    rows=Dict{Tuple{String,String,String},Dict{String,String}}()
    for line in lines[2:end]
        row=Dict{String,String}(zip(names,split(line,',')))
        row["backend"]=="cuda" && row["threads"]=="1" || continue
        samples=parse.(Float64,split(row["trial_loop_s"],'|'))
        (length(samples)==parse(Int,row["repetitions"])==5 && all(t->isfinite(t)&&t>0,samples) &&
         median(samples)==parse(Float64,row["median_loop_s"]) && minimum(samples)==parse(Float64,row["min_loop_s"]) &&
         maximum(samples)==parse(Float64,row["max_loop_s"])) || error("inconsistent raw timings in $path")
        key=(row["case"],row["precision_bits"],row["solver"])
        haskey(rows,key) && error("duplicate CUDA case in $path")
        rows[key]=row
    end
    return rows
end

function compare_revisions(before,after,outfile,old_revision,new_revision)
    old,new=cuda_trials(before),cuda_trials(after)
    cases=("ohmic_pec","debye_cpml","layered_debye_cpml")
    expected=Set((case,bits,solver) for case in cases for bits in ("32","64") for solver in ("gprMax","GPRADFWI"))
    Set(keys(old))==Set(keys(new))==expected || error("expected six complete CUDA solver pairs in each run")
    repodir=dirname(@__DIR__)
    hash(ref)=strip(read(`git -C $repodir rev-parse --verify $ref`,String))
    old_rev,new_rev=map(ref->hash(string(ref,"^{commit}")),(old_revision,new_revision))
    old_blob,new_blob=map(ref->hash(string(ref,":src/yee3d.jl")),(old_rev,new_rev))
    same=("case","backend","threads","precision_bits","gprmax_version","julia_version","cells_x","cells_y","cells_z",
          "spacing_m","npml","dt_s","steps","receiver_channels","repetitions","resolved_channels")
    header=(same...,"old_forward_revision","old_yee3d_git_blob","new_forward_revision","new_yee3d_git_blob",
            "old_julia_median_s","new_julia_median_s","old_julia_trials_s","new_julia_trials_s",
            "old_gprmax_median_s","new_gprmax_median_s","old_gprmax_trials_s","new_gprmax_trials_s",
            "old_worst_channel_relative_l2","new_worst_channel_relative_l2","julia_speedup","speedup_normalized_to_gprmax")
    rows=String[]
    for case in cases, bits in ("32","64")
        a,b=old[(case,bits,"GPRADFWI")],new[(case,bits,"GPRADFWI")]
        c,d=old[(case,bits,"gprMax")],new[(case,bits,"gprMax")]
        all(k->a[k]==b[k]==c[k]==d[k],same) || error("geometry, clocks, precision or recording changed for $case, $bits")
        for k in ("gpu_model","cpu_model","operating_system","julia_cuda_version","pycuda_version","cuda_driver_api_version")
            haskey(a,k) && haskey(b,k) && a[k]!=b[k] && error("$k changed between benchmark runs")
        end
        gettime(r)=parse(Float64,r["median_loop_s"])
        ratio=gettime(a)/gettime(b)
        calibrated=ratio*gettime(d)/gettime(c)
        values=([a[k] for k in same]...,old_rev,old_blob,new_rev,new_blob,a["median_loop_s"],b["median_loop_s"],
                a["trial_loop_s"],b["trial_loop_s"],c["median_loop_s"],d["median_loop_s"],c["trial_loop_s"],d["trial_loop_s"],
                a["worst_resolved_channel_relative_l2"],b["worst_resolved_channel_relative_l2"],ratio,calibrated)
        push!(rows,join(values,','))
    end
    mkpath(dirname(abspath(outfile)))
    open(outfile,"w") do io
        println(io,join(header,','))
        foreach(row->println(io,row),rows)
    end
end

function main(args)
    if !isempty(args) && args[1]=="--history"
        length(args)==6 || error("usage: --history BEFORE.csv AFTER.csv OUT.csv OLD_REVISION NEW_REVISION")
        return compare_revisions(args[2:end]...)
    end
    if !isempty(args) && args[1]=="--worker"
        folder,case,device=args[2:4]
        bits,threads,reps,nt=parse.(Int,args[5:8])
        cells=Tuple(parse.(Int,args[9:11]))
        # Load the device extension before compiling methods that dispatch on it.
        device=="cuda" && (@eval using CUDA)
        return Base.invokelatest(julia_worker,folder,case,device,bits,threads,reps,nt,cells)
    end
    length(args) in 2:6 || error("usage: benchmark_gprmax3d.jl OUT.csv GPRMAX_PYTHON [cpu|cuda] [1,4] [repeats] [standard|quick]")
    outfile,python=args[1:2]
    device=get(args,3,"cpu")
    device in ("cpu","cuda") || error("choose cpu or cuda")
    threads=parse.(Int,split(get(args,4,device=="cpu" ? "1,4" : "1"),','))
    all(>(0),threads) || error("positive thread counts required")
    reps=parse(Int,get(args,5,"5"))
    reps>0 || error("positive repetition count required")
    size_label=get(args,6,"standard")
    size_label in ("standard","quick") || error("choose standard or quick")
    cells,nt=size_label=="quick" ? ((36,32,28),120) : ((96,80,64),256)
    mkpath(dirname(abspath(outfile)))
    rows=String[]
    # The first line names the code that measured every row; output of other code is not extended.
    note="# "*provenance(threads=false)
    if isfile(outfile)
        lines=readlines(outfile)
        length(lines)>=2 && lines[1]==note || error("existing output was measured by other code: $(get(lines,1,""))")
        lines[2]==join(columns,',') || error("existing output has a different benchmark schema")
        all(line->length(split(line,','))==length(columns),lines[3:end]) || error("incomplete row in existing output")
        append!(rows,lines[3:end])
    end
    machine=environment(python,device)
    for nth in threads, case in ("ohmic_pec","debye_cpml","layered_debye_cpml"), bits in (32,64)
        print("Comparing ",case,", ",device,", ",bits," bits, ",nth," threads ... ")
        flush(stdout)
        incoming=mktempdir() do folder
            pairs_for(folder,case,device,bits,nth,reps,nt,cells,python,machine)
        end
        function key(line)
            f=split(line,',')
            return Tuple(vcat(f[1:5],f[8:10],f[13:14]))
        end
        fresh=Set(key.(incoming))
        filter!(r->key(r) ∉ fresh,rows)
        append!(rows,incoming)
        tmp=tempname(dirname(abspath(outfile)))
        open(tmp,"w") do io
            println(io,note)
            println(io,join(columns,','))
            foreach(row->println(io,row),rows)
        end
        mv(tmp,outfile;force=true)
        println("verified")
    end
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    GPRMax3DBenchmark.main(ARGS)
end
