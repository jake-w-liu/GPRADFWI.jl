# Rise of the resident memory of the process during one call, for the
# benchmark scripts. The reverse-mode record of Enzyme lies outside the Julia
# heap, so the allocation counter of Julia does not see it and the resident
# memory of the process is the only measure of it.
#
# The sampler needs a thread of its own, hence `--threads=1,1`. With that
# setting a script runs on the interactive thread, so the sampler takes the
# default thread (and the reverse otherwise). It blocks in the operating
# system between samples: a Julia `sleep` would wait for the event loop of the
# busy thread.

function resident_bytes()
    rss = Ref{Csize_t}(0)
    ccall(:uv_resident_set_memory, Cint, (Ref{Csize_t},), rss) == 0 || error("resident memory is unavailable")
    return Int(rss[])
end

"Run `f` once and return its value with the rise of the resident memory, sampled every `interval` seconds."
function with_peak_memory(f; interval=0.001)
    value, start, peak = sampled_memory(f; interval)
    return value, peak - start
end

"Return the value, initial RSS and largest observed RSS in bytes from the same sampling interval."
function sampled_memory(f; interval=0.001, read_rss=resident_bytes)
    here = Threads.threadpool()
    other = here === :interactive ? :default : :interactive
    Threads.nthreads(other) > 0 || error("start Julia with --threads=1,1 to sample memory")
    done = Threads.Atomic{Bool}(false)
    samples = Threads.Atomic{Int}(0)
    start = read_rss()
    function sample()
        peak = read_rss()
        while !done[]
            peak = max(peak, read_rss())
            Threads.atomic_add!(samples, 1)
            Libc.systemsleep(interval)
            GC.safepoint()   # let a collection started by the measured call proceed
        end
        return max(peak, read_rss())
    end
    monitor = here === :interactive ? (Threads.@spawn :default sample()) : (Threads.@spawn :interactive sample())
    value = try
        # A late sampler must see the stop flag even if startup times out.
        waited = time()
        while samples[] == 0
            istaskdone(monitor) && fetch(monitor)
            time() - waited < 10 || error("the memory sampler did not start")
            yield()
        end
        f()
    finally
        done[] = true
    end
    return value, start, max(start, fetch(monitor))
end

# Timings of a process that moves between processors of different speed are
# not comparable. GPR_BENCH_CPUS lists logical processors, counted from zero,
# for the benchmark processes: a driver gives one of them to each process it
# starts, and the process binds its computing thread to it.

"""
Environment of the `k`-th process started at the same time, with its processor in GPR_BENCH_CPU.
Processes that run `together` do not wait for a quiet machine themselves, since each of them
keeps the others busy; their driver does.
"""
function processor_environment(k=1; together=false)
    environment = copy(ENV)
    together && delete!(environment, "GPR_BENCH_MAX_OTHER_LOAD")
    if !haskey(environment, "GPR_BENCH_CPUS")
        together && k > 1 && haskey(environment, "GPR_BENCH_CPU") &&
            throw(ArgumentError("use GPR_BENCH_CPUS to assign distinct processors to $k processes"))
        return environment
    end
    listed = split(environment["GPR_BENCH_CPUS"], ','; keepempty=true)
    k <= length(listed) || throw(ArgumentError("GPR_BENCH_CPUS names $(length(listed)) processors and $k processes run together"))
    cpus = [something(tryparse(Int, id), -1) for id in listed]
    all(>=(0), cpus) || throw(ArgumentError("GPR_BENCH_CPUS must list nonnegative processor numbers"))
    together && !allunique(@view cpus[1:k]) &&
        throw(ArgumentError("the first $k processors in GPR_BENCH_CPUS must be distinct"))
    environment["GPR_BENCH_CPU"] = string(cpus[k])
    return environment
end

"Bind the calling thread to the logical processor in GPR_BENCH_CPU and return its number, or `nothing` without one."
function bind_processor()
    haskey(ENV, "GPR_BENCH_CPU") || return nothing
    cpu = parse(Int, ENV["GPR_BENCH_CPU"])
    if Sys.iswindows()
        0 <= cpu < 64 || error("GPR_BENCH_CPU must lie in the first processor group")
        thread = ccall((:GetCurrentThread, "kernel32"), Ptr{Cvoid}, ())
        ccall((:SetThreadAffinityMask, "kernel32"), UInt, (Ptr{Cvoid}, UInt), thread, UInt(1) << cpu) == 0 &&
            error("could not bind the thread to processor $cpu")
    elseif Sys.islinux()
        0 <= cpu < 1024 || error("GPR_BENCH_CPU must be below 1024")
        mask = zeros(UInt64, 16)
        mask[cpu÷64+1] = UInt64(1) << (cpu % 64)
        ccall(:sched_setaffinity, Cint, (Cint, Csize_t, Ptr{UInt64}), 0, sizeof(mask), mask) == 0 ||
            error("could not bind the thread to processor $cpu")
    else
        error("GPR_BENCH_CPUS is supported on Windows and Linux")
    end
    return cpu
end

# Other work on the machine lengthens a timed call, most of all one whose data
# do not fit in the processor cache. A benchmark process therefore reports how
# many processors the rest of the machine kept busy during its timed calls.
# With GPR_BENCH_MAX_OTHER_LOAD=<processors> a measuring process also waits
# until the machine is that quiet before every timed call and repeats a call
# during which it was not (`timed_quietly`). Processes that are measured
# together cannot do so; their driver waits before it starts them and repeats
# the whole measurement (`measure_quietly`).

"Busy and total processor time of the whole machine since it started, in one unit, and its number of processors."
function machine_times()
    info = Sys.cpu_info()
    busy = sum(c -> Float64(c.cpu_times!user) + c.cpu_times!nice + c.cpu_times!sys, info)
    return (; busy, total=busy + sum(c -> Float64(c.cpu_times!idle), info), processors=length(info))
end

"Processors that the machine kept busy, on average, between the readings `a` and `b` of `machine_times`."
busy_processors(a, b) = b.total > a.total ? b.processors * (b.busy - a.busy) / (b.total - a.total) : 0.0

"The limit on the other load in GPR_BENCH_MAX_OTHER_LOAD, or `nothing` without one."
function other_load_limit()
    setting = get(ENV, "GPR_BENCH_MAX_OTHER_LOAD", "")
    isempty(setting) && return nothing
    limit = tryparse(Float64, setting)
    # NaN and negative limits can never admit even an idle machine.
    !isnothing(limit) && isfinite(limit) && limit >= 0 ||
        throw(ArgumentError("GPR_BENCH_MAX_OTHER_LOAD must be finite and nonnegative"))
    return limit
end

"Wait for a quiet machine when GPR_BENCH_MAX_OTHER_LOAD sets a limit. The calling process must be idle meanwhile."
wait_for_quiet() = (limit = other_load_limit(); isnothing(limit) || wait_for_quiet(limit); nothing)

"Wait until the machine kept at most `limit` processors busy in `windows` consecutive windows of `window` seconds."
function wait_for_quiet(limit; window=5.0, windows=3)
    quiet = 0
    while quiet < windows
        before = machine_times()
        Libc.systemsleep(window)
        quiet = busy_processors(before, machine_times()) <= limit ? quiet + 1 : 0
    end
    return nothing
end

"""
    timed_quietly(f; on_retry=nothing)

`@timed f()` after a collection, with the processors that the rest of the machine kept busy during
the call. With a limit in GPR_BENCH_MAX_OTHER_LOAD the call waits for a quiet machine and is repeated
while that load exceeded the limit. The calling thread computes on one processor. The load is taken
over at least one second, since the processor times of the system advance in steps of several
milliseconds. After a call that the machine left undisturbed, the next call waits for one quiet
second only. After each rejected sample, `on_retry()` can restore inputs before the next
collection, quiet check and timing interval.
"""
function timed_quietly(f; on_retry=nothing)
    limit = other_load_limit()
    while true
        GC.gc()
        if !isnothing(limit)
            LAST_CALL_WAS_QUIET[] ? wait_for_quiet(limit; window=1.0, windows=1) : wait_for_quiet(limit)
        end
        start = machine_times()
        run = @timed f()
        rest = max(0.0, 1.0 - run.time)
        rest > 0 && Libc.systemsleep(rest)
        # The call kept one processor busy for its duration, and none while this thread slept.
        load = busy_processors(start, machine_times()) - run.time / (run.time + rest)
        LAST_CALL_WAS_QUIET[] = !isnothing(limit) && load <= limit
        (isnothing(limit) || load <= limit) && return run, load
        @info "Other work on the machine disturbed a timed call, which is repeated" other_load_processors=round(load; digits=2) limit seconds=round(run.time; digits=3)
        isnothing(on_retry) || on_retry()
    end
end
const LAST_CALL_WAS_QUIET = Ref(false)

"""
Call `measure()` until `load(result)`, the processors that other work kept busy during it, is within
the limit in GPR_BENCH_MAX_OTHER_LOAD, and wait for the machine before each call. Without the
variable `measure()` runs once.
"""
function measure_quietly(measure, load)
    limit = other_load_limit()
    isnothing(limit) && return measure()
    while true
        wait_for_quiet(limit)
        result = measure()
        disturbance = load(result)
        disturbance <= limit && return result
        @info "Other work on the machine disturbed a measurement, which is repeated" other_load_processors=round(disturbance; digits=2) limit
    end
end
