# Cost of the 3D reverse-mode gradient relative to a forward solve and to the
# hand-derived adjoint: time, peak memory, the growth of the reverse-mode
# record with the block length, the effect of the loop structure, and what the
# window step saves against the time step of the forward solver differentiated
# as it stands (the `native_` methods, native_step3d.jl).
#   julia +1.13.5 --threads=1,1 --project=. examples/benchmark_ad3d.jl results.csv cylinder
# Omit the path for standard output. Omit scales to run all of AD3D_METHODS.
# Each worker uses a fresh process with one computing thread. The model
# differs from voxel to voxel, as an inversion iterate does (inside the window
# on the two scenes of the manuscript), so every method reads full coefficient
# arrays. A process compiles on a grid of a few cells with the same types and
# the same coefficient storage, so the rise of its resident memory during the
# first full call is the memory of that call (see peak_memory.jl). The environment
# variable GPR_BENCH_REPEATS sets the number of timed calls (default 3). On
# the extruded grids (extruded, extruded_short) that first full call is the
# only one and is also timed.
# Every gradient process also times the forward solve and, for AD, the
# hand-derived adjoint (own_forward_seconds, hand_adjoint_seconds), so that
# ratios compare calls in one process. These are medians. The fastest
# repetition of the row and of the two references is written as well, because
# other work on the machine can only lengthen a call. Every row also gives the
# processors that the rest of the machine kept busy during its timed calls
# (other_load_processors), and GPR_BENCH_MAX_OTHER_LOAD=<x> repeats a timed
# call with more than x (see peak_memory.jl). GPR_BENCH_CPUS=<n,...> binds the
# computing thread of each process to one of the listed logical processors.
using GPRADFWI, Enzyme, LinearAlgebra, Random, Statistics
include(joinpath(@__DIR__, "peak_memory.jl"))
include(joinpath(@__DIR__, "scenes3d.jl"))
include(joinpath(@__DIR__, "native_step3d.jl"))

const AD3D_SCALES = (small=((27,23,19),112,3), medium=((60,50,40),200,3),
                     large=((100,80,64),300,8))
# `block_N` is the reverse sweep in blocks of N steps with one level of saved
# states, `checkpointed` the same with blocks of ceil(sqrt(nt)) steps,
# `one_block` a single sweep and `two_level_N_M` blocks of N steps inside
# segments of M steps; `two_level` is the default schedule of the package. The
# `_poles` methods also return the gradients of the pole strengths and
# relaxation times. A `native_` method differentiates the time step of the
# forward solver as it stands with the same schedule (native_step3d.jl), and
# `native_two_level` with the two levels that its record makes cheapest.
const AD3D_METHODS = (small=("forward","forward_cell_tests","hand_adjoint","one_block",
                             "checkpointed","one_block_poles","native_one_block_poles",
                             "one_block_cell_tests"),
                      medium=("forward","hand_adjoint","checkpointed","block_4","block_8",
                              "block_30","block_60","block_100","one_block",
                              "hand_adjoint_poles","checkpointed_poles"),
                      large=("forward","hand_adjoint","checkpointed","hand_adjoint_poles",
                             "checkpointed_poles"),
                      cylinder=("forward","hand_adjoint","checkpointed","two_level",
                                "hand_adjoint_poles","two_level_poles","native_two_level"),
                      cylinder_together=("forward_x5","hand_adjoint_x5","two_level_x5"),
                      cylinder_blocks=("block_4","block_8","block_13","block_24","block_48","block_96",
                                       "two_level_2_34","two_level_8_64","two_level_13_91"),
                      cylinder_native=("native_block_4","native_block_8","native_block_13","native_block_24",
                                       "native_block_48","native_block_96","native_two_level_2_34",
                                       "native_two_level_8_64","native_two_level_13_91"),
                      extruded=("forward","hand_adjoint","two_level"),
                      extruded_short=("block_4","block_8","block_12"))

# Reject invalid settings before the driver opens the output file.
function ad3d_repetitions(setting)
    repeats = parse(Int, setting)
    repeats > 0 || throw(ArgumentError("GPR_BENCH_REPEATS must be positive"))
    return repeats
end
const AD3D_REPEATS = ad3d_repetitions(get(ENV,"GPR_BENCH_REPEATS","3"))

# `cylinder`, `cylinder_blocks`, `cylinder_native` and `cylinder_together` are the centre shot of the 3D inversion problem of the manuscript
# and `extruded` the centre shot of the 2D primary problem extended to 3D
# (scenes3d.jl); `extruded_short` is the first 24 steps of the latter, on which
# the record of one step is measured. The other scales use the random voxel
# model below. A method with the suffix `_xK` runs K processes of the method at
# the same time, as K shots on K cores do, and reports the median of their times.
const AD3D_SHORT_STEPS = 24

function ad3d_problem(scale)
    if scale in (:cylinder,:cylinder_blocks,:cylinder_native,:cylinder_together,:extruded,:extruded_short)
        cylinder = scale in (:cylinder,:cylinder_blocks,:cylinder_native,:cylinder_together)
        s = cylinder ? cylinder3d_scene() : extruded3d_scene()
        src = s.sources[cld(length(s.sources),2) + (cylinder ? 2 : 0)]
        w = scale == :extruded_short ? s.wave[1:AD3D_SHORT_STEPS] : s.wave
        data = forward3d(s.grid,s.truth,src,s.receivers,w)
        return (; g=s.grid,m=iterate_like(s.host,s.window),src,rx=s.receivers,mask=s.window,w,data)
    end
    dims,nt,npml = AD3D_SCALES[scale]
    g = YeeGrid3D(dims...;spacing=(.012,.010,.011),npml)
    rng = MersenneTwister(2026)
    base = 4.2 .+ .2 .* rand(rng,dims...)
    sigma = .006 .* (1 .+ .2 .* rand(rng,dims...))
    medium(e) = DebyeModel3D(e,sigma;strengths=2.1,relaxation_times=.27e-9)
    c = dims .÷ 2
    src = YeePoint3D(c[1]-3,c[2]-1,c[3]-2,:Ey)
    rx = [YeePoint3D(i,c[2]+1,c[3]-1,k) for i in (npml+4):3:(dims[1]-npml-3)
          for k in (:Ex,:Ey,:Ez,:Hx,:Hy,:Hz)]
    mask = falses(dims)
    mask[(c[1]-5):(c[1]+6),(c[2]-3):(c[2]+4),c[3]:(c[3]+5)] .= true
    truth = copy(base)
    truth[mask] .+= .8
    t = (1:nt) .- 18
    w = 1e-6 .* exp.(-(t ./ 6).^2) .* cos.(.2 .* t)
    data = forward3d(g,medium(truth),src,rx,w)
    return (; g,m=medium(base),src,rx,mask,w,data)
end

# The host of a scene with its permittivity changed from voxel to voxel inside
# the window, by parts in 10^6, as the iterates of an inversion are. A layered
# host has three materials, which the forward solve and the hand-derived adjoint
# would read through one byte per voxel, whereas an iterate, like the AD
# gradient, reads full coefficient arrays.
function iterate_like(host,window)
    eps_inf = copy(host.eps_inf)
    eps_inf[window] .*= 1 .+ 1e-6 .* rand(MersenneTwister(2026),count(window))
    return DebyeModel3D(eps_inf,host.sigma;strengths=host.strengths,relaxation_times=host.relaxation_times)
end

# Coefficient storage that the forward solve and the hand-derived adjoint select for a model.
coefficient_storage(q) = typeof(GPRADFWI._yee3_prepare(q.g,q.m,nothing,Float64;compact=true).dc)

# A problem of a few cells with the types, field components and coefficient
# storage of `p`: its maps are those of `p` sampled at evenly spaced voxels.
function compile_problem(p)
    npml = p.g.npml
    dims = 2 .* npml .+ 10
    g = YeeGrid3D(dims...;spacing=p.g.spacing,npml)
    pick(axis) = round.(Int,range(1,size(p.g)[axis];length=dims[axis]))
    shrink(a::AbstractArray) = a[pick(1),pick(2),pick(3)]
    shrink(a::Tuple) = map(shrink,a)
    shrink(a) = a
    m = DebyeModel3D(shrink(p.m.eps_inf),shrink(p.m.sigma);strengths=shrink(p.m.strengths),
                     relaxation_times=shrink(p.m.relaxation_times))
    c = dims .÷ 2
    src = YeePoint3D(c[1]-1,c[2],c[3],p.src.component)
    rx = [YeePoint3D(c[1]+1,c[2]+1,c[3],k) for k in unique(r.component for r in p.rx)]
    mask = falses(dims)
    mask[c[1]:c[1]+1,c[2]:c[2]+1,c[3]:c[3]+1] .= true
    w = p.w[1:6]
    return (; g,m,src,rx,mask,w,data=forward3d(g,m,src,rx,w))
end

# The update of the region loops with the CPML strip, the fixed boundary and
# the source decided at every edge. The device kernels use this form. It
# produces the fields of the native step, so a difference between the cost of
# its reverse sweep (`one_block_cell_tests`) and that of the native step
# (`native_one_block_poles`) is caused by the loop structure alone.
function cell_test_step!(s,dc,profiles,g,source,amplitude)
    for k in 1:g.n[3], j in 1:g.n[2], i in 1:g.n[1]
        GPRADFWI._yee3_hnode!(s,profiles,g,i,j,k)
    end
    for k in 1:g.n[3], j in 1:g.n[2], i in 1:g.n[1]
        GPRADFWI._yee3_enode!(s,dc,profiles,g,source,amplitude,i,j,k)
    end
    return nothing
end

function cell_test_loss!(state,dc,profiles,g,source,receivers,current,observations)
    loss = 0.0
    @inbounds for n in eachindex(current)
        cell_test_step!(state,dc,profiles,g,source,current[n])
        for r in eachindex(receivers)
            residual = GPRADFWI._yee3_read(state,receivers[r]...) - observations[n,r]
            loss += .5*residual*residual
        end
    end
    return loss
end

function cell_test_setup(p,nt)
    G = GPRADFWI
    w,data = p.w[1:nt],p.data[1:nt,:]
    src,points = G._r3_inputs(p.g,p.src,p.rx,w,data)
    ctx = G._yee3_prepare(p.g,p.m,nothing,Float64)
    state = G._yee3_state(ctx.backend,ctx.g,length(p.m.strengths),Float64)
    current = G._yee3_density(w,prod(p.g.spacing),Float64)
    return (; ctx,state,src,points,current,observed=Matrix{Float64}(data))
end

function cell_test_forward(p,nt=length(p.w))
    s = cell_test_setup(p,nt)
    return cell_test_loss!(s.state,s.ctx.dc,s.ctx.profiles,s.ctx.g,s.src,s.points,
                           s.current,s.observed)
end

# One reverse sweep over the whole time loop. The update of an edge reads all
# its coefficients from one named tuple, which a reverse sweep cannot divide
# into active and constant arrays. The coefficients of the pole recurrence are
# therefore active here, as in the `_poles` methods of the native step, and
# `native_one_block_poles` is the region-loop gradient with the same active arrays.
function cell_test_gradient(p,nt=length(p.w))
    G = GPRADFWI
    s = cell_test_setup(p,nt)
    state_bar = map(group -> map(zero,group),s.state)
    bars = map(zero,s.ctx.dc)
    _,misfit = Enzyme.autodiff(Enzyme.ReverseWithPrimal,cell_test_loss!,Enzyme.Active,
        Enzyme.Duplicated(s.state,state_bar),Enzyme.Duplicated(s.ctx.dc,bars),
        Enzyme.Const(s.ctx.profiles),Enzyme.Const(s.ctx.g),
        Enzyme.Const(s.src),Enzyme.Const(s.points),Enzyme.Const(s.current),
        Enzyme.Const(s.observed))
    gradient = G._ad3_material_gradient(p.m,bars,G._r3_mask_cells(p.g,p.mask),p.g.dt,Val(false))
    return (; misfit,gradient,stats=(; checkpoint_bytes=0,checkpoints=0,replayed_steps=0))
end

# Validate the requested lengths before shortening a block to the shot.
# A segment covering the whole shot needs no outer checkpoint level.
function ad3d_lengths(nt, block, segment)
    isnothing(segment) || segment % block == 0 ||
        throw(ArgumentError("segment size must be a multiple of the requested block size"))
    return min(block, nt), isnothing(segment) || segment >= nt ? nothing : segment
end

# The schedule of a method on problem `p`: whether it differentiates the native step, whether it
# returns the pole gradients, and its lengths. Blocks of `block` steps inside segments of `segment`
# steps; without a segment, one level. `two_level` is the default schedule of the package (one
# sweep, or one level of blocks), and for the native step the two levels that its record makes
# cheapest.
function ad3d_schedule(p,method)
    nt = length(p.w)
    poles = endswith(method,"_poles")
    native = startswith(method,"native_")
    name = (poles ? method[1:end-6] : method)[(native ? 8 : 1):end]
    levels = match(r"^two_level_([1-9][0-9]*)_([1-9][0-9]*)$",name)
    np = length(p.m.strengths)
    default = native ? native_schedule(nt) :
        GPRADFWI._ad3_schedule(nt,nothing,nothing,GPRADFWI._ad3_state_bytes(p.g,np),
                               GPRADFWI._ad3_record_step_bytes(GPRADFWI._ad3_window(p.g,GPRADFWI._r3_mask_cells(p.g,p.mask)),np,poles))
    requested_block,requested_segment = name == "two_level" ? default :
                    !isnothing(levels) ? (parse(Int,levels[1]),parse(Int,levels[2])) :
                    name == "checkpointed" ? (ceil(Int,sqrt(nt)),nothing) :
                    startswith(name,"block_") ? (parse(Int,name[7:end]),nothing) : (nt,nothing)
    block, segment = ad3d_lengths(nt, requested_block, requested_segment)
    return (; native, poles, block, segment)
end

function ad3d_trial(scale,method)
    bind_processor()
    p = ad3d_problem(scale)
    nt = length(p.w)
    hand = startswith(method,"hand_adjoint")
    (; native, poles, block, segment) = ad3d_schedule(p,method)
    # One full call, timed together with its memory, where a call takes many minutes.
    # The block-length sweep of the inversion grid is timed as medians like the other rows;
    # only the extruded grid, whose shots take minutes, is timed once.
    single = scale in (:extruded,:extruded_short)
    # Both the six-step compile problem and the measurement own complete inputs.
    function evaluate(q,span,part=segment)
        method=="forward" && return forward3d(q.g,q.m,q.src,q.rx,q.w)
        method=="forward_cell_tests" && return cell_test_forward(q)
        hand && return gradient3d(q.g,q.m,q.src,q.rx,q.w,q.data;q.mask,pole_gradients=poles)
        method=="one_block_cell_tests" && return cell_test_gradient(q)
        native && return native_ad_gradient3d(q.g,q.m,q.src,q.rx,q.w,q.data;q.mask,block_size=span,
                                              segment_size=part,pole_gradients=poles)
        return ad_gradient3d(q.g,q.m,q.src,q.rx,q.w,q.data;q.mask,block_size=span,
                             segment_size=part,pole_gradients=poles)
    end
    # The references of the row: the forward solve with the loops of the method and the hand-derived adjoint.
    own_forward(q) = endswith(method,"_cell_tests") ? cell_test_forward(q) : forward3d(q.g,q.m,q.src,q.rx,q.w)
    reference(q) = gradient3d(q.g,q.m,q.src,q.rx,q.w,q.data;q.mask,pole_gradients=poles)
    small = compile_problem(p)
    # A model with another storage would leave the first full call to compile.
    coefficient_storage(small) == coefficient_storage(p) ||
        error("the compile problem has another coefficient storage than the measured problem")
    for _ in 1:2
        isnothing(segment) ? evaluate(small,block>=nt ? 6 : min(block,3)) : evaluate(small,2,4)
        own_forward(small)
        reference(small)
    end
    with_peak_memory(() -> own_forward(small))
    # The CPU backend of KernelAbstractions fills a workspace above 1 MiB with zeros through a kernel,
    # which it compiles at the first such workspace; the grid of a few cells has none.
    GPRADFWI.KA.zeros(GPRADFWI.KA.CPU(),Float64,2^17+1)
    GC.gc()
    # The first full call gives the memory of the method. With a limit in GPR_BENCH_MAX_OTHER_LOAD,
    # every timed call waits for a quiet machine and is repeated when other work disturbed it
    # (`timed_quietly`); on the extruded grids the first full call is the timed one if the machine
    # stays quiet, so it waits too. Without a limit no call waits.
    single && wait_for_quiet()
    machine = machine_times()
    first_call = @timed with_peak_memory(() -> evaluate(p,block))
    first_load = busy_processors(machine,machine_times()) - 1
    first_call.compile_time < 0.1 ||
        error("the first full call compiled for $(first_call.compile_time) s, so its memory is not that of the method")
    result,rise = first_call.value
    times,allocs,loads = Float64[],Int[],Float64[]
    function timed!(seconds,f)
        run,load = timed_quietly(f)
        push!(seconds,run.time)
        push!(loads,load)
        return run
    end
    # A disturbed first call of an extruded grid gives the memory only, and the call is timed again.
    limit = other_load_limit()
    reuse_first = single && (isnothing(limit) || first_load <= limit)
    samples = single ? 1 : AD3D_REPEATS
    forward_times = startswith(method,"forward") ? times : Float64[]
    hand_times = hand ? times : Float64[]
    ref = result
    # Each repetition times the method and then its references, so that every ratio of a pair
    # divides two calls made under the load of the same moment.
    for i in 1:samples
        if i == 1 && reuse_first
            push!(times,first_call.time)
            push!(allocs,first_call.bytes)
            push!(loads,first_load)
        else
            run = timed!(times,() -> evaluate(p,block))
            result = run.value
            push!(allocs,run.bytes)
        end
        startswith(method,"forward") || timed!(forward_times,() -> own_forward(p))
        if !startswith(method,"forward") && !hand
            ref = timed!(hand_times,() -> reference(p)).value
        end
    end
    # The median over the repetitions of the ratio of a pair (NaN without the reference).
    paired(reference) = isempty(reference) || reference === times ? (reference === times ? 1.0 : NaN) :
                        median(times ./ reference)
    state = restart = history = checkpoints = replayed = record = 0
    de = ds = dp = dt = NaN
    # The largest load of the rest of the machine during a timed call of this row.
    other_load = maximum(loads)
    if !startswith(method,"forward")
        # The relative difference is undefined (NaN) where the reference gradient is zero, as on
        # the short extruded record, which ends before the wave reaches the window; there the two
        # gradients must be equal. 5e-11 bounds the rounding of two transposes of the same steps.
        err(a,b) = iszero(norm(b)) ? NaN : norm(a-b)/norm(b)
        agree(a,b) = a == b || err(a,b) < 5e-11
        de = err(result.gradient.eps_inf,ref.gradient.eps_inf)
        ds = err(result.gradient.sigma,ref.gradient.sigma)
        agree(result.gradient.eps_inf,ref.gradient.eps_inf) && agree(result.gradient.sigma,ref.gradient.sigma) &&
            result.misfit ≈ ref.misfit || error("3D gradient mismatch")
        if poles
            dp = err(reduce(vcat,result.gradient.strengths),reduce(vcat,ref.gradient.strengths))
            dt = err(reduce(vcat,result.gradient.relaxation_times),reduce(vcat,ref.gradient.relaxation_times))
            agree(reduce(vcat,result.gradient.strengths),reduce(vcat,ref.gradient.strengths)) &&
                agree(reduce(vcat,result.gradient.relaxation_times),reduce(vcat,ref.gradient.relaxation_times)) ||
                error("3D pole gradient mismatch")
        end
        if hand
            history = result.stats.electric_tape_bytes+result.stats.polarization_tape_bytes
        elseif method != "one_block_cell_tests"
            state,restart = result.stats.state_bytes,result.stats.checkpoint_bytes
            checkpoints,replayed = result.stats.checkpoints,result.stats.replayed_steps
            record = hasproperty(result.stats,:record_bytes) ? result.stats.record_bytes : 0
        end
    end
    println(join((scale,method,size(p.g)...,nt,count(p.mask),Threads.nthreads(:default),length(times),
                  startswith(method,"forward") || hand ? 0 : block,
                  median(times),minimum(times),round(Int,median(allocs)),rise,Int(Sys.maxrss()),
                  state,restart,history,checkpoints,replayed,de,ds,dp,dt,something(segment,0),
                  median(forward_times),isempty(hand_times) ? NaN : median(hand_times),
                  minimum(forward_times),isempty(hand_times) ? NaN : minimum(hand_times),
                  round(other_load;digits=2),record,paired(forward_times),paired(hand_times)),','))
end

const AD3D_HEADER = "scale,method,nx,ny,nz,nt,mask_voxels,threads,repeats,block_size,median_seconds,minimum_seconds,julia_allocated_bytes,peak_memory_rise_bytes,process_high_water_bytes,state_bytes,restart_bytes,hand_history_bytes,restart_states,replayed_steps,eps_gradient_relative_l2,sigma_gradient_relative_l2,strength_gradient_relative_l2,relaxation_gradient_relative_l2,segment_size,own_forward_seconds,hand_adjoint_seconds,own_forward_minimum_seconds,hand_adjoint_minimum_seconds,other_load_processors,record_bytes,paired_over_forward,paired_over_hand"
"Position of the column `name` in a row of the table."
ad3d_column(name) = something(findfirst(==(name),split(AD3D_HEADER,',')))

function ad3d_group(method)
    together = match(r"^(.*)_x([1-9][0-9]*)$",method)
    return isnothing(together) ? (method,1) : (together[1],parse(Int,together[2]))
end

function compare_ad3d(io,scales=keys(AD3D_METHODS))
    bound = haskey(ENV,"GPR_BENCH_CPUS") ? " bound to one of the logical processors $(ENV["GPR_BENCH_CPUS"])" : ""
    println(io,"# One shot per worker, fresh processes with one computing thread$bound; Julia $VERSION, Enzyme $(Base.pkgversion(GPRADFWI.Enzyme)), $(Sys.cpu_info()[1].model), $(Sys.KERNEL).")
    println(io,"# own_forward_seconds and hand_adjoint_seconds are median reference times in the same process. The minimum columns give the fastest repetition. paired_over_forward and paired_over_hand are medians of within-repetition ratios. Unavailable values are NaN. For _xK rows all references and paired ratios are NaN.")
    println(io,"# other_load_processors is the maximum load from other processes during a worker's timed calls. For _xK rows the estimated outside load is the median of the K worker maxima minus (K - 1).")
    println(io,"# peak_memory_rise_bytes measures the first full call, hand_history_bytes the forward history kept by the hand adjoint, and record_bytes one reverse-mode block. For _xK rows, times, allocated bytes, peak rises and high-water marks are medians across K simultaneous workers. Gradient differences are from the first worker.")
    println(io,AD3D_HEADER)
    project = dirname(Base.active_project())
    for scale in scales, method in AD3D_METHODS[scale]
        base,copies = ad3d_group(method)
        worker = `$(Base.julia_cmd()) --startup-file=no --threads=1,1 --project=$project $(@__FILE__) --trial $scale $base`
        if copies == 1
            # The trial's error output goes to a file of its own, so that a crash leaves a trace.
            errlog = joinpath(get(ENV,"GPR_BENCH_LOGS",tempdir()),"ad3d_trial_$(scale)_$(base).stderr")
            # With a limit in GPR_BENCH_MAX_OTHER_LOAD the trial waits for a quiet machine before each
            # of its timed calls.
            write(io,read(pipeline(setenv(worker,processor_environment());stderr=errlog),String))
        else
            # Each of the processes counts the others as other work.
            load_column = ad3d_column("other_load_processors")
            other_load(rows) = median(parse.(Float64,getindex.(rows,load_column))) - (copies-1)
            environments = [processor_environment(k;together=true) for k in 1:copies]
            rows = measure_quietly(other_load) do
                tasks = [Threads.@spawn read(setenv(worker,env),String) for env in environments]
                # Wait for every process before reporting a failure, so none is left running.
                outputs = map(t -> try fetch(t) catch err; err end, tasks)
                failed = findfirst(o -> o isa Exception, outputs)
                isnothing(failed) || throw(outputs[failed])
                [split(strip(o),',') for o in outputs]
            end
            row = copy(first(rows))
            row[2] = method
            # The references of these processes do not run together and are left out.
            row[ad3d_column("own_forward_seconds"):ad3d_column("hand_adjoint_minimum_seconds")] .= "NaN"
            row[ad3d_column("paired_over_forward"):ad3d_column("paired_over_hand")] .= "NaN"
            # Median and minimum time, Julia allocation, memory rise and high-water mark, as medians
            # over the processes.
            for k in ad3d_column("median_seconds"):ad3d_column("process_high_water_bytes")
                row[k] = string(median(parse.(Float64,getindex.(rows,k))))
            end
            row[load_column] = string(round(other_load(rows);digits=2))
            println(io,join(row,','))
        end
        flush(io)
    end
end

function ad3d_arguments(args)
    # A scale on its own selects the problems to print. In particular, never
    # open a file called "cylinder" when the caller omitted the CSV path.
    path = isempty(args) || haskey(AD3D_METHODS, Symbol(first(args))) ? nothing : first(args)
    names = isnothing(path) ? args : args[2:end]
    scales = isempty(names) ? keys(AD3D_METHODS) : Tuple(Symbol.(names))
    all(scale -> haskey(AD3D_METHODS, scale), scales) ||
        throw(ArgumentError("usage: benchmark_ad3d.jl [output.csv] [$(join(keys(AD3D_METHODS), '|')) ...]"))
    # Validate the largest group before opening the output or running any trial.
    copies = maximum(last(ad3d_group(m)) for scale in scales for m in AD3D_METHODS[scale])
    processor_environment(copies; together=copies > 1)
    return path, scales
end

if abspath(PROGRAM_FILE)==@__FILE__
    if length(ARGS)==3 && ARGS[1]=="--trial"
        scale = Symbol(ARGS[2])
        # A method of the scale, the method of one of its groups of processes, or a schedule.
        single(m) = replace(m,r"_x[1-9][0-9]*$" => "")
        haskey(AD3D_METHODS,scale) && (ARGS[3] in single.(AD3D_METHODS[scale]) ||
            occursin(r"^(block_[1-9][0-9]*|two_level(_[1-9][0-9]*_[1-9][0-9]*)?)(_poles)?$",ARGS[3])) || error("unknown scale or method")
        ad3d_trial(scale,ARGS[3])
    else
        path, scales = ad3d_arguments(ARGS)
        if isnothing(path)
            compare_ad3d(stdout, scales)
        else
            open(io -> compare_ad3d(io, scales), path, "w")
        end
    end
end
