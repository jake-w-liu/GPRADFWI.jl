# Work of the 3D reverse-mode gradient against a forward solve and the hand-derived adjoint: the
# instructions that each method executes (instruction_count.jl), the bytes it allocates and holds
# (memory_count.jl, in a second fresh process),
# the growth of the reverse-mode record with the block length, the effect of the loop structure, and
# what the window step saves against the time step of the forward solver differentiated as it stands
# (the `native_` methods, native_step3d.jl).
#   julia +1.13.5 --threads=1,0 --project=. examples/benchmark_ad3d.jl results.csv cylinder
# Omit the path for standard output. Omit scales to run all of AD3D_METHODS.
# The blocks of a reverse sweep are not stepped through: their count is an affine function of the block
# length, a + b * B, which the process counts on single-level blocks of 2 and 4 steps first, checked on 3
# (calibrate_blocks! of instruction_count.jl; GPR_COUNT_PREDICT=0 counts every block in full).
# Each row is counted in a fresh process with one thread, after the process has compiled on a grid of a
# few cells with the same types and the same coefficient storage and has made one uncounted call. The
# model differs from voxel to voxel, as an inversion iterate does (inside the window on the two scenes of
# the manuscript), so every method reads full coefficient arrays. Every gradient is compared with the
# hand-derived adjoint.
using GPRADFWI, Enzyme, LinearAlgebra, Random, Statistics
include(joinpath(@__DIR__, "scenes3d.jl"))
include(joinpath(@__DIR__, "native_step3d.jl"))
include(joinpath(@__DIR__, "provenance.jl"))
include(joinpath(@__DIR__, "instruction_count.jl"))
using .InstructionCount
include(joinpath(@__DIR__, "memory_count.jl"))
using .MemoryCount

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
                      cylinder_blocks=("block_4","block_8","block_13","block_24","block_48","block_96",
                                       "two_level_2_34","two_level_8_64","two_level_13_91"),
                      cylinder_native=("native_block_4","native_block_8","native_block_13","native_block_24",
                                       "native_block_48","native_block_96","native_two_level_2_34",
                                       "native_two_level_8_64","native_two_level_13_91"),
                      extruded=("forward","hand_adjoint","two_level"),
                      extruded_short=("block_4","block_8","block_12"))

# `cylinder`, `cylinder_blocks` and `cylinder_native` are the centre shot of the 3D inversion problem of the manuscript
# and `extruded` the centre shot of the 2D primary problem extended to 3D
# (scenes3d.jl); `extruded_short` is the first 24 steps of the latter, on which
# the record of one step is measured. The other scales use the random voxel
# model below.
const AD3D_SHORT_STEPS = 24
# The record on which the blocks of a scale are calibrated: its first 12 steps, which blocks of 2, 3 and
# 4 steps divide. A block executes the same instructions for every record length on the same grid,
# whereas a long record with blocks of a few steps would store hundreds of states (about 0.5 GB each
# on the extruded grid).
const AD3D_CALIBRATION_STEPS = 12

# The problem of a scale, or its first `steps` steps (the data are computed for those steps).
function ad3d_problem(scale; steps=nothing)
    if scale in (:cylinder,:cylinder_blocks,:cylinder_native,:extruded,:extruded_short)
        cylinder = scale in (:cylinder,:cylinder_blocks,:cylinder_native)
        s = cylinder ? cylinder3d_scene() : extruded3d_scene()
        src = s.sources[cld(length(s.sources),2) + (cylinder ? 2 : 0)]
        w = scale == :extruded_short ? s.wave[1:AD3D_SHORT_STEPS] : s.wave
        isnothing(steps) || (w = w[1:steps])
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
    t = (1:something(steps,nt)) .- 18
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

# The rows whose counts predict their reverse-mode blocks (every gradient but the hand adjoint and the
# single sweep with cell branches), the kind of part of their blocks, and the rows that share one
# calibration: a + bB depends on the problem, on the step (the AD step or the native one) and on the pole
# gradients, not on the schedule of a row, since the calibration runs single-level blocks of 2, 4 and 3 steps.
calibrates(method) = !(startswith(method,"hand_adjoint") || startswith(method,"forward") || method=="one_block_cell_tests")
calibration_kind(native) = native ? POINT_NATIVE_BLOCK_3D : GPRADFWI._POINT_AD_BLOCK_3D
calibration_group(scale,method) = (scale,startswith(method,"native_"),endswith(method,"_poles"))
predicting() = get(ENV,"GPR_COUNT_PREDICT","1") != "0"

# The count of the first block of `L` steps of the kind of a row's gradient, on the first
# AD3D_CALIBRATION_STEPS steps of the row's problem (printed for compare_ad3d); with L == 0, the counts
# of all BLOCK_LENGTHS in this one process, separated by commas.
function ad3d_calibrate(scale,method,L)
    calibrates(method) || throw(ArgumentError("$method predicts no blocks"))
    load_counter(; hook=GPRADFWI._COUNT_POINT, point=GPRADFWI._count_point)
    native,poles = startswith(method,"native_"),endswith(method,"_poles")
    p = ad3d_problem(scale; steps=AD3D_CALIBRATION_STEPS)
    gradient(q,B) = native ? native_ad_gradient3d(q.g,q.m,q.src,q.rx,q.w,q.data;q.mask,block_size=B,segment_size=nothing,
                                                  pole_gradients=poles) :
                    ad_gradient3d(q.g,q.m,q.src,q.rx,q.w,q.data;q.mask,block_size=B,segment_size=nothing,pole_gradients=poles)
    small = compile_problem(p)
    coefficient_storage(small) == coefficient_storage(p) ||
        error("the compile problem has another coefficient storage than the counted problem")
    warm = L == 0 ? 2 : min(L,3)
    gradient(small,warm); gradient(small,warm)
    GPRADFWI.KA.zeros(GPRADFWI.KA.CPU(),Float64,2^17+1)
    lengths = L == 0 ? BLOCK_LENGTHS : (L,)
    println(join((block_count(B -> gradient(p,B),calibration_kind(native),n) for n in lengths),','))
end

# `measure` is `instructions` (the row's count) or `memory` (its bytes).
function ad3d_trial(scale,method,measure)
    measure in ("instructions","memory") || throw(ArgumentError("measure instructions or memory"))
    # Enzyme's records of numbers are counted only in the memory process, before any gradient is compiled.
    measure == "memory" ? count_records!() : load_counter(; hook=GPRADFWI._COUNT_POINT, point=GPRADFWI._count_point)
    p = ad3d_problem(scale)
    nt = length(p.w)
    hand = startswith(method,"hand_adjoint")
    (; native, poles, block, segment) = ad3d_schedule(p,method)
    # Both the six-step compile problem and the counted problem own complete inputs.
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
    # The gradient of every row is checked against the hand-derived adjoint.
    reference(q) = gradient3d(q.g,q.m,q.src,q.rx,q.w,q.data;q.mask,pole_gradients=poles)
    small = compile_problem(p)
    # A model with another storage would leave the first full call to compile.
    coefficient_storage(small) == coefficient_storage(p) ||
        error("the compile problem has another coefficient storage than the counted problem")
    for _ in 1:2
        isnothing(segment) ? evaluate(small,block>=nt ? 6 : min(block,3)) : evaluate(small,2,4)
        reference(small)
    end
    # The CPU backend of KernelAbstractions fills a workspace above 1 MiB with zeros through a kernel,
    # which it compiles at the first such workspace; the grid of a few cells has none.
    GPRADFWI.KA.zeros(GPRADFWI.KA.CPU(),Float64,2^17+1)
    if measure == "memory"
        memory = held_memory(() -> evaluate(p,block); hook=GPRADFWI._COUNT_POINT,
                             transient=(GPRADFWI._POINT_AD_BLOCK_3D,POINT_NATIVE_BLOCK_3D))
        println(memory.held,',',memory.allocated)
        return
    end
    calibration = nothing
    if calibrates(method) && predicting()
        kind = calibration_kind(native)
        # compare_ad3d passes the calibration of the row's group; a trial run alone calibrates itself.
        given = tryparse.(Int,(get(ENV,"GPR_COUNT_INTERCEPT",""),get(ENV,"GPR_COUNT_SLOPE","")))
        if any(isnothing,given)
            short = ad3d_problem(scale; steps=AD3D_CALIBRATION_STEPS)
            calibration = calibrate_blocks!(B -> evaluate(short,B,nothing),kind)
        else
            InstructionCount.predict!(kind,given...)
            calibration = (intercept=given[1],slope=given[2])
        end
    end
    tally = counted(() -> evaluate(p,block))
    result = tally.value
    predicted = sum(q -> q.state === :predicted ? q.skipped : 0,tally.parts;init=0)
    intercept,slope = isnothing(calibration) ? (NaN,NaN) : (calibration.intercept,calibration.slope)
    ref = hand || startswith(method,"forward") ? result : reference(p)
    state = restart = history = checkpoints = replayed = record = 0
    de = ds = dp = dt = NaN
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
    println(join((scale,method,size(p.g)...,nt,count(p.mask),
                  startswith(method,"forward") || hand ? 0 : block,something(segment,0),
                  tally.instructions,intercept,slope,predicted,state,restart,history,checkpoints,replayed,record,de,ds,dp,dt),','))
end

const AD3D_HEADER = "scale,method,nx,ny,nz,nt,mask_voxels,block_size,segment_size,instructions,block_intercept,block_slope,predicted_blocks," *
                    "state_bytes,restart_bytes,hand_history_bytes,restart_states,replayed_steps,record_bytes," *
                    "eps_gradient_relative_l2,sigma_gradient_relative_l2,strength_gradient_relative_l2,relaxation_gradient_relative_l2," *
                    "held_bytes,allocated_bytes"
"Position of the column `name` in a row of the table."
ad3d_column(name) = something(findfirst(==(name),split(AD3D_HEADER,',')))

function compare_ad3d(io,scales=keys(AD3D_METHODS))
    println(io,"# One shot per row, counted in a fresh process with one thread; $(provenance(threads=false)), $(Sys.KERNEL).")
    println(io,"# instructions are those of one call (instruction_count.jl); predicted_blocks blocks were counted as block_intercept + block_slope * B ",
            "from single-level blocks of 2 and 4 steps, checked on 3, on the first 12 steps of the record, once for the rows ",
            "of the same step and unknowns (each length in a process of its own for the AD step, all three in one process for the ",
            "forward step as it stands). held_bytes is the memory that the call holds and allocated_bytes ",
            "the bytes that it allocates, Enzyme's records included, measured in a second fresh process (memory_count.jl).")
    println(io,"# state_bytes is one field state, restart_bytes the stored states, hand_history_bytes the forward history kept by the hand adjoint and record_bytes the record of one reverse-mode block.")
    println(io,"# The gradient columns give the relative difference from the hand-derived adjoint.")
    println(io,AD3D_HEADER)
    project = dirname(Base.active_project())
    rows = [(scale,method) for scale in scales for method in AD3D_METHODS[scale]]
    jobs = something(tryparse(Int,get(ENV,"GPR_COUNT_JOBS","4")),0)
    jobs >= 1 || throw(ArgumentError("GPR_COUNT_JOBS must be a positive integer"))
    # Every count runs in a fresh process whose error output goes to a file of its own, so that a crash
    # leaves a trace; at most GPR_COUNT_JOBS processes run side by side.
    slots = Base.Semaphore(jobs)
    function worker(name,args,env=())
        cmd = addenv(`$(Base.julia_cmd()) --startup-file=no --threads=1,0 --project=$project $(@__FILE__) $args`,env...)
        errlog = joinpath(get(ENV,"GPR_BENCH_LOGS",tempdir()),"ad3d_$name.stderr")
        Base.acquire(() -> chomp(read(pipeline(cmd;stderr=errlog),String)),slots)
    end
    # One calibration per group of rows. The blocks of the AD step are counted in three processes side by
    # side: their counts agree between processes to about 3e-5. Those of the forward step as it stands
    # differ between processes by up to 5e-3 on the small grid, whereas in one process they lie on a line
    # to 1e-5, so its three lengths are counted in one process. The calibration tasks are created before
    # those of the rows, so that they ask for process slots first (the semaphore serves its waiters in
    # order) and the rows of a group, which wait for its calibration, start sooner.
    calibrations = Dict{Any,Task}()
    for (scale,method) in rows
        calibrates(method) && predicting() || continue
        group = calibration_group(scale,method)
        haskey(calibrations,group) && continue
        calibrations[group] = if startswith(method,"native_")
            @async affine_blocks(BLOCK_LENGTHS,parse.(Int,split(worker("calibrate_$(scale)_$(method)_all",
                                                                          `--calibrate $scale $method 0`),',')))
        else
            counts = [@async parse(Int,worker("calibrate_$(scale)_$(method)_$L",`--calibrate $scale $method $L`))
                      for L in BLOCK_LENGTHS]
            @async affine_blocks(BLOCK_LENGTHS,fetch.(counts))
        end
    end
    # The instructions and the memory of a row, each from a fresh process.
    function trial(scale,method)
        group = calibration_group(scale,method)
        env = !(calibrates(method) && haskey(calibrations,group)) ? () :
              let fit = fetch(calibrations[group])
                  ("GPR_COUNT_INTERCEPT" => string(fit.intercept),"GPR_COUNT_SLOPE" => string(fit.slope))
              end
        output = map(("instructions","memory")) do measure
            worker("trial_$(scale)_$(method)_$measure",`--trial $scale $method $measure`,env)
        end
        return join(output,',')
    end
    for line in asyncmap(r -> trial(r...),rows;ntasks=max(length(rows),1))
        println(io,line)
    end
    flush(io)
end

function ad3d_arguments(args)
    # A scale on its own selects the problems to print. In particular, never
    # open a file called "cylinder" when the caller omitted the CSV path.
    path = isempty(args) || haskey(AD3D_METHODS, Symbol(first(args))) ? nothing : first(args)
    names = isnothing(path) ? args : args[2:end]
    scales = isempty(names) ? keys(AD3D_METHODS) : Tuple(Symbol.(names))
    all(scale -> haskey(AD3D_METHODS, scale), scales) ||
        throw(ArgumentError("usage: benchmark_ad3d.jl [output.csv] [$(join(keys(AD3D_METHODS), '|')) ...]"))
    return path, scales
end

if abspath(PROGRAM_FILE)==@__FILE__
    if length(ARGS)==4 && ARGS[1]=="--trial"
        scale = Symbol(ARGS[2])
        # A method of the scale or a schedule.
        haskey(AD3D_METHODS,scale) && (ARGS[3] in AD3D_METHODS[scale] ||
            occursin(r"^(block_[1-9][0-9]*|two_level(_[1-9][0-9]*_[1-9][0-9]*)?)(_poles)?$",ARGS[3])) || error("unknown scale or method")
        ad3d_trial(scale,ARGS[3],ARGS[4])
    elseif length(ARGS)==4 && ARGS[1]=="--calibrate"
        scale = Symbol(ARGS[2])
        haskey(AD3D_METHODS,scale) && ARGS[3] in AD3D_METHODS[scale] || error("unknown scale or method")
        ad3d_calibrate(scale,ARGS[3],parse(Int,ARGS[4]))
    else
        path, scales = ad3d_arguments(ARGS)
        if isnothing(path)
            compare_ad3d(stdout, scales)
        else
            open(io -> compare_ad3d(io, scales), path, "w")
        end
    end
end
