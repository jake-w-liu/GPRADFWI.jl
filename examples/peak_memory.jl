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
    here = Threads.threadpool()
    other = here === :interactive ? :default : :interactive
    Threads.nthreads(other) > 0 || error("start Julia with --threads=1,1 to sample memory")
    done = Threads.Atomic{Bool}(false)
    samples = Threads.Atomic{Int}(0)
    start = resident_bytes()
    function sample()
        peak = resident_bytes()
        while !done[]
            peak = max(peak, resident_bytes())
            Threads.atomic_add!(samples, 1)
            Libc.systemsleep(interval)
            GC.safepoint()   # let a collection started by the measured call proceed
        end
        return max(peak, resident_bytes())
    end
    monitor = here === :interactive ? (Threads.@spawn :default sample()) : (Threads.@spawn :interactive sample())
    # Wait until the sampler runs on its thread before the measured call starts.
    waited = time()
    while samples[] == 0
        time() - waited < 10 || error("the memory sampler did not start")
        yield()
    end
    value = try
        f()
    finally
        done[] = true
    end
    return value, max(fetch(monitor) - start, 0)
end

# Timings of a process that moves between processors of different speed are
# not comparable. GPR_BENCH_CPUS lists logical processors, counted from zero,
# for the benchmark processes: a driver gives one of them to each process it
# starts, and the process binds its computing thread to it.

"Environment of the `k`-th process started at the same time, with its processor in GPR_BENCH_CPU."
function processor_environment(k=1)
    listed = split(get(ENV, "GPR_BENCH_CPUS", ""), ','; keepempty=false)
    isempty(listed) && return copy(ENV)
    k <= length(listed) || error("GPR_BENCH_CPUS names $(length(listed)) processors and $k processes run together")
    environment = copy(ENV)
    environment["GPR_BENCH_CPU"] = listed[k]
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
