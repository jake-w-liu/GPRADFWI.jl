# Exact counts of the instructions that the calling thread executes in a region of a program
# (icount/icount.c). The processor raises a single-step trap after every instruction of the counted
# thread; the count depends only on the code path that the thread executes, so it is the same on a quiet
# or a busy machine. Only user-mode instructions are counted, and collections are switched off during a
# region, so that the count contains no collector work.
#
# The solves and gradients of the package mark their repeated parts, such as a time step or a block of
# steps (GPRADFWI._count_point). Within a region the counter counts everything outside the parts and the
# instances of each part in full until two consecutive ones agree (three after a first instance that
# differs, as the first step of a sweep, which does a little more work); later instances run without the
# trap and add that count. Blocks of a reverse sweep can be predicted from short blocks (calibrate_blocks!). A point stops the trap at its first statement and restarts it at its last, so that each
# point adds the same instructions in every case; `load_counter` measures that cost and every count
# subtracts it, which makes a count that of the program with the points switched off.
#
# A region must contain only code that has already run: compiling or resolving a library symbol inside a
# region would be counted (on Windows) or end the process (on Linux, where the runtime blocks the trap
# signal on those paths). `counted` therefore runs its function once before it counts. Supported: x86-64
# Windows and Linux. Counts of the same call in fresh processes agree to about 1e-4: the system places
# memory at other addresses in every process, which changes the path of a few routines, such as copies.
#
# On Windows the memory allocator of the C library and of the system places blocks at random, so that its
# own instructions differ from call to call. A call of one of its functions counts as one instruction
# there (icount_allocator in icount.c), and `allocator_calls()` gives the number of such calls in the last
# region. The allocator of the C library on Linux is deterministic and is counted like all other code.
module InstructionCount

using Base.Libc.Libdl
export load_counter, counted, counted_twice, predicting, calibrate_blocks!, block_count, affine_blocks, BLOCK_LENGTHS

const LIBRARY = Ref("")
const POINT_COST = Ref(-1)
const HOOK = Ref{Any}(nothing)
const POINT = Ref{Any}(nothing)
# The entry points of the library, resolved once by `load_counter`, so that no symbol is looked up in a region.
const ENTRIES = (:icount_install, :icount_start, :icount_stop, :icount_point, :icount_added, :icount_calls,
                 :icount_allow_skip, :icount_overflow, :icount_nparts, :icount_part, :icount_part_first, :icount_predict, :icount_trust_first,
                 (Sys.iswindows() ? (:icount_allocator, :icount_allocator_calls) : ())...)
# The allocator functions whose calls count as one instruction on Windows: the C libraries and the heap of
# the system (a forwarded export resolves to its target, so a function may appear twice).
const ALLOCATORS = (("msvcrt.dll", (:malloc, :calloc, :realloc, :free, :_aligned_malloc, :_aligned_realloc, :_aligned_free, :_msize)),
                    ("ucrtbase.dll", (:malloc, :calloc, :realloc, :free, :_aligned_malloc, :_aligned_realloc, :_aligned_free, :_msize)),
                    ("ntdll.dll", (:RtlAllocateHeap, :RtlFreeHeap, :RtlReAllocateHeap, :RtlSizeHeap)),
                    ("kernel32.dll", (:HeapAlloc, :HeapFree, :HeapReAlloc, :HeapSize)))
const ENTRY = Dict{Symbol,Ptr{Cvoid}}()
const START, STOP = Ref{Ptr{Cvoid}}(C_NULL), Ref{Ptr{Cvoid}}(C_NULL)

start() = ccall(START[], Cvoid, ())
stop() = ccall(STOP[], UInt64, ())
added() = ccall(ENTRY[:icount_added], Int64, ())
calls() = ccall(ENTRY[:icount_calls], UInt64, ())
predicting() = get(ENV, "GPR_COUNT_PREDICT", "1") != "0"
allow_skip(on::Bool) = ccall(ENTRY[:icount_allow_skip], Cint, (Cint,), on) != 0
trust_first(on::Bool) = ccall(ENTRY[:icount_trust_first], Cvoid, (Cint,), on)
"Predict parts of `kind` with at least two steps as `a + b * length` instructions, without stepping through them."
predict!(kind, a, b) = ccall(ENTRY[:icount_predict], Cint, (Int64, Int64, Int64), kind, a, b) == 1 ||
    throw(ArgumentError("cannot predict kind $kind with a = $a, b = $b"))
clear_predictions!() = (ccall(ENTRY[:icount_predict], Cint, (Int64, Int64, Int64), -1, 0, 0); nothing)
overflowed() = ccall(ENTRY[:icount_overflow], Cint, ()) != 0
nparts() = ccall(ENTRY[:icount_nparts], Cint, ())
"Calls of an allocator function in the last region (Windows), each counted as one instruction; 0 elsewhere."
allocator_calls() = Sys.iswindows() ? Int(ccall(ENTRY[:icount_allocator_calls], UInt64, ())) : 0
function part(i)
    kind, length, count, instances, skipped, state = Ref{Int64}(), Ref{Int64}(), Ref{UInt64}(), Ref{UInt64}(), Ref{UInt64}(), Ref{Cint}()
    ccall(ENTRY[:icount_part], Cvoid, (Cint, Ref{Int64}, Ref{Int64}, Ref{UInt64}, Ref{UInt64}, Ref{UInt64}, Ref{Cint}),
          i, kind, length, count, instances, skipped, state)
    first = zeros(UInt64, 3)
    ccall(ENTRY[:icount_part_first], Cvoid, (Cint, Ptr{UInt64}), i, first)
    return (; kind=kind[], length=length[], count=Int(count[]), instances=Int(instances[]), skipped=Int(skipped[]),
              state=(:none, :once, :verified, :irregular, :predicted)[state[] + 1], first=Int.(first))
end

"Path of the counter library built from icount.c in `dir`, compiled there if it is missing or older than its source."
function build_counter(dir=joinpath(@__DIR__, "icount"); output=joinpath(dir, Sys.iswindows() ? "icount.dll" : "libicount.so"))
    source = joinpath(dir, "icount.c")
    fresh() = isfile(output) && mtime(output) >= mtime(source)
    fresh() && return output
    Sys.ARCH === :x86_64 && (Sys.iswindows() || Sys.islinux()) ||
        error("the instruction counter needs an x86-64 processor with Windows or Linux")
    compiler = get(ENV, "GPR_CC", Sys.iswindows() ? "gcc" : "cc")
    flags = Sys.iswindows() ? `-O2 -shared` : `-O2 -shared -fPIC -pthread`
    # Processes started together each build a file of their own and move it into place.
    own = "$output.$(getpid()).tmp"
    run(`$compiler $flags -o $own $source`)
    try
        mv(own, output; force=true)
    catch
        rm(own; force=true)
        fresh() || rethrow()
    end
    return output
end

# The region is entered and left in this compiled function.
@noinline function region(f::F) where {F}
    local value, steps
    try
        start()
        value = f()
    finally
        steps = stop()
    end
    return Int(steps), value
end

@noinline function calibration(point::F, k) where {F}
    for _ in 1:k
        point(99, 0, 0); point(99, 0, 1)
    end
    return nothing
end

"""
    load_counter(; path=build_counter(), hook=nothing, point=nothing)

Load the counter library and install its trap handler. `hook` is the pointer reference of a program's
points (`GPRADFWI._COUNT_POINT`) and `point` its point function (`GPRADFWI._count_point`); the counter
then recognizes the parts of a region, and the cost of a point is measured here. Every entry point is
resolved here, outside any region. Reloading detaches the previous counter hook.
"""
function load_counter(; path=build_counter(), hook=nothing, point=nothing)
    previous_hook, previous_point = HOOK[], get(ENTRY, :icount_point, C_NULL)
    LIBRARY[] = path
    handle = dlopen(path)
    foreach(name -> ENTRY[name] = dlsym(handle, name), ENTRIES)
    START[], STOP[] = ENTRY[:icount_start], ENTRY[:icount_stop]
    ccall(ENTRY[:icount_install], Cint, ()) == 1 || error("could not install the single-step handler")
    if Sys.iswindows()
        for (library, names) in ALLOCATORS
            module_ = dlopen(library; throw_error=false)
            isnothing(module_) && continue
            for name in names
                entry = dlsym(module_, name; throw_error=false)
                isnothing(entry) || ccall(ENTRY[:icount_allocator], Cint, (Ptr{Cvoid},), entry) == 1 ||
                    error("too many allocator functions")
            end
        end
    end
    stop(); added(); calls(); overflowed(); nparts(); allow_skip(true); trust_first(false); clear_predictions!(); allocator_calls()
    region(() -> nothing)
    if !isnothing(previous_hook) && previous_hook[] == previous_point
        previous_hook[] = C_NULL
    end
    HOOK[], POINT[] = hook, point
    POINT_COST[] = 0
    if !isnothing(hook)
        # The instructions that a point adds: points with and without the counter, every instance counted.
        hook[] = ENTRY[:icount_point]
        f = () -> calibration(point, 1000)
        f(); hook[] = C_NULL; f()
        off, _ = region(f)
        hook[] = ENTRY[:icount_point]
        allow_skip(false)
        on, _ = region(f)
        allow_skip(true)
        n = Int(calls())
        n == 2000 && (on - off) % n == 0 || error("the cost of a point is not a whole number of instructions per call ($(on - off) in $n)")
        POINT_COST[] = (on - off) ÷ n
    end
    return path
end

"""
    counted(f; warm=true) -> (; instructions, value, parts)

The instructions that the calling thread executes in `f()`, with the points of the parts switched off.
With `warm`, `f` runs once first, uncounted, so that everything it calls is compiled; a caller whose `f`
consumes state prepared for it (the tape of a reverse pass) runs it beforehand itself and passes
`warm=false`. Collections are switched off during the counted call. `parts` lists each marked part: its
kind, its length in time steps, the count of one instance, its instances, how many of them were skipped
and whether two counted instances agreed. Set `GPR_COUNT_PREDICT=0` to step through every instance,
including repeated parts and blocks with an installed prediction.
"""
function counted(f::F; warm::Bool=true) where {F}
    POINT_COST[] >= 0 || error("load the counter with load_counter() first")
    warm && f()
    full = !predicting()
    GC.gc()
    previous_skip = full && allow_skip(false)
    previous_gc = GC.enable(false)
    steps, value = try
        region(f)
    finally
        full && allow_skip(previous_skip)
        GC.enable(previous_gc)
    end
    overflowed() && error("the region has more parts than the counter can hold")
    parts = [part(i) for i in 0:nparts()-1]
    instructions = steps + added() - Int(calls()) * POINT_COST[]
    return (; instructions, value, parts, allocator_calls=allocator_calls())
end

"""
    calibrate_blocks!(run, kind; lengths=BLOCK_LENGTHS, rtol=1e-4) -> (; intercept, slope, lengths, counts)

The parts of `kind` (blocks of a reverse sweep) whose count is an affine function of their length,
a + b * length, predicted from short blocks. `run(L)` computes the same gradient as the counted call
with blocks of L steps; each such call is counted with the first instance of every part trusted, and
the count of its block part of length L is read (`block_count`). The first two lengths give a and b;
every length must lie on the line to `rtol` (`affine_blocks`), since counts of the same call vary by
about 1e-4 between processes.
From two steps on, every step of a block adds the same instructions to within some tens; a block of one
step is not on the line. Count one-step remainders directly. For longer blocks of this kind,
later counts in the process add a + b * length.
"""
function calibrate_blocks!(run::F, kind; lengths=BLOCK_LENGTHS, rtol=1e-4) where {F}
    fit = affine_blocks(lengths, [block_count(run, kind, L) for L in lengths]; rtol)
    predict!(kind, fit.intercept, fit.slope)
    return fit
end

"The block lengths of a calibration: the first two fix the line, the third checks it."
const BLOCK_LENGTHS = (2, 4, 3)

"""
    block_count(run, kind, L) -> Int

The instructions of the first block of `L` steps of part `kind` in `run(L)`. That block is counted and
trusted, so that the later blocks of the call are skipped; no block of any kind is predicted.
"""
function block_count(run::F, kind, L) where {F}
    clear_predictions!()
    trust_first(true)
    c = try
        counted(() -> run(L))
    finally
        trust_first(false)
    end
    return only(p.count for p in c.parts if p.kind == kind && p.length == L)
end

"""
    affine_blocks(lengths, counts; rtol=1e-4) -> (; intercept, slope, lengths, counts)

The count a + bB of a block of B steps through the counts of blocks of `lengths[1]` and `lengths[2]` steps,
checked on every length to `rtol`. The counts may come from separate processes.
"""
function affine_blocks(lengths, counts; rtol=1e-4)
    length(lengths) >= 3 && allunique(lengths) && all(>=(2), lengths) && length(counts) == length(lengths) ||
        throw(ArgumentError("at least three distinct lengths of two or more steps, each with its count"))
    # The slope is rounded to whole instructions per step; the steps of a block differ by some tens.
    L1, L2 = lengths[1], lengths[2]
    slope = div(counts[2] - counts[1], L2 - L1, RoundNearest)
    intercept = counts[1] - slope * L1
    for (L, c) in zip(lengths, counts)
        abs(c - (intercept + slope * L)) <= rtol * c ||
            error("the count of a block of $L steps, $c, is not affine in its length ($(intercept + slope * L) predicted)")
    end
    return (; intercept, slope, lengths=collect(lengths), counts=collect(counts))
end

"""
    counted_twice(f; rtol=1e-5) -> (; instructions, value, parts, difference)

`counted` run twice in the same process. The second call can find Julia's memory pools in another state
than the first and take other allocation paths, so the two counts must agree to `rtol`, not exactly. The
larger count is returned with the relative difference.
"""
function counted_twice(f::F; rtol=1e-5) where {F}
    a = counted(f)
    b = counted(f)
    difference = abs(a.instructions - b.instructions) / max(a.instructions, b.instructions)
    difference <= rtol ||
        error("the instruction count of one region changed between two calls ($(a.instructions), $(b.instructions))")
    return (; (a.instructions >= b.instructions ? a : b)..., difference)
end

end
