# The memory of a call, from exact counts of allocated bytes, which do not depend on the state of the
# machine: Julia's count of the bytes that it allocates, and the bytes that compiled code outside every
# loaded module (the code that Julia and Enzyme generate) allocates with malloc and grows with realloc,
# which Julia does not count: Enzyme's records of plain numbers. A trace (icount/memtrace.c) sets debug
# registers of the measuring thread to the entries of malloc, realloc and free and keeps the live blocks
# with their sizes; the compiled code is unchanged. The parts that a solve or a gradient marks
# (GPRADFWI._count_point) release what they allocate when they end: a block of the reverse sweep frees its
# record before the next block starts, and the other parts allocate nothing. What a call allocates outside
# its parts is counted as held until the call returns. The memory that a call holds is therefore the bytes
# allocated outside its parts plus the largest allocation of one part, an upper bound of the largest memory
# in use at one time. The trace needs Windows on an x86-64 processor.
module MemoryCount

using Base.Libc: Libdl
export count_records!, held_memory

const ENTRY = Dict{Symbol,Ptr{Cvoid}}()
const TRACED = Ref{Ptr{Cvoid}}(C_NULL)

"Build the trace next to its source, unless a build at least as new as the source exists."
function build_trace(dir=joinpath(@__DIR__, "icount"); output=joinpath(dir, "memtrace.dll"))
    source = joinpath(dir, "memtrace.c")
    fresh() = isfile(output) && mtime(output) >= mtime(source)
    fresh() && return output
    Sys.iswindows() && Sys.ARCH === :x86_64 || error("the memory trace needs Windows on an x86-64 processor")
    # Processes started together each build a file of their own and move it into place.
    own = "$output.$(getpid()).tmp"
    run(`$(get(ENV, "GPR_CC", "gcc")) -O2 -shared -o $own $source -lpsapi`)
    try
        mv(own, output; force=true)
    catch
        rm(own; force=true)
        fresh() || rethrow()
    end
    return output
end

"Bytes that compiled code has allocated with malloc and realloc since the trace was installed."
traced_bytes() = ccall(TRACED[], Clonglong, ())
trace_count(name) = ccall(ENTRY[name], Clonglong, ())

# Begin the trace on this thread, with the loaded modules of the moment.
start_trace() = ccall(ENTRY[:memtrace_start], Cint, ()) == 1 || error("the memory trace did not start")
stop_trace() = ccall(ENTRY[:memtrace_stop], Cvoid, ())

@noinline probe_allocation(n) = ccall(:free, Cvoid, (Ptr{Cvoid},), ccall(:malloc, Ptr{Cvoid}, (Csize_t,), n))

"Trace the allocations of compiled code on this thread from now on (`traced_bytes`)."
function count_records!(; path=build_trace())
    library = Libdl.dlopen(path)
    for name in (:memtrace_install, :memtrace_start, :memtrace_stop, :memtrace_allocated, :memtrace_live,
                 :memtrace_calls, :memtrace_unknown_frees, :memtrace_overflow)
        ENTRY[name] = Libdl.dlsym(library, name)
    end
    TRACED[] = ENTRY[:memtrace_allocated]
    # The entries that compiled code calls: those of the C library that Julia resolves for it.
    ccall(ENTRY[:memtrace_install], Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}),
          cglobal(:malloc), cglobal(:realloc), cglobal(:free)) == 1 || error("the memory trace could not be installed")
    probe_allocation(1000)
    start_trace()
    before = traced_bytes()
    probe_allocation(1000)
    traced_bytes() - before == 1000 || error("the trace does not see the allocations of compiled code")
    return nothing
end

const TOTAL = zeros(Int64, 1)
"Bytes allocated in this process so far: Julia's count and the traced bytes of compiled code."
allocated_bytes() = (ccall(:jl_gc_get_total_bytes, Cvoid, (Ptr{Int64},), TOTAL); TOTAL[1] + traced_bytes())
const PART_START = Ref(0)
const INSIDE = Ref(0)
const LARGEST = Ref(0)
# The largest allocation of one part of each kind (kinds 1 to 64).
const BY_KIND = zeros(Int, 64)

# The point function of this process: it reads the count at both ends of a part, without allocating.
function memory_point(kind::Int, length::Int, phase::Int)
    bytes = allocated_bytes()
    if phase == 0
        PART_START[] = bytes
    else
        part = bytes - PART_START[]
        INSIDE[] += part
        LARGEST[] = max(LARGEST[], part)
        BY_KIND[kind] = max(BY_KIND[kind], part)
    end
    return nothing
end

"""
    held_memory(f; hook, transient) -> (; held, allocated, largest_part, value)

The bytes that `f()` allocates (`allocated`), and the memory that it holds: those allocated outside its
marked parts plus the largest allocation of one part. `hook` is the point pointer of the program
(`GPRADFWI._COUNT_POINT`), and `transient` the kinds of part that may allocate (the reverse-mode blocks);
a part of another kind that allocates a mebibyte or more is an error. `f` runs once first with the point function in place,
so that neither the compilation of `f` nor that of the point function is counted.
"""
const SMALL_PART_BYTES = 2^20
function held_memory(f::F; hook, transient) where {F}
    hook[] = @cfunction(memory_point, Cvoid, (Int, Int, Int))
    try
        f()
        INSIDE[] = LARGEST[] = 0
        fill!(BY_KIND, 0)
        GC.gc()
        # Restart the trace, so that it knows every module loaded so far.
        stop_trace()
        start_trace()
        before = allocated_bytes()
        value = f()
        allocated = allocated_bytes() - before
        trace_count(:memtrace_overflow) == 0 || error("the table of the memory trace is full")
        # A part of another kind may allocate a few objects while the collector runs during the call (576
        # bytes once in a 3D sweep of the native step), which cannot change a held memory of at least one
        # state; a part that allocates a mebibyte or more breaks the rule that only blocks hold memory.
        for kind in eachindex(BY_KIND)
            BY_KIND[kind] < SMALL_PART_BYTES || kind in transient ||
                error("a part of kind $kind allocates $(BY_KIND[kind]) bytes; only $(Tuple(transient)) may allocate")
        end
        return (; held=allocated - INSIDE[] + LARGEST[], allocated, largest_part=LARGEST[], value)
    finally
        hook[] = C_NULL
    end
end

end
