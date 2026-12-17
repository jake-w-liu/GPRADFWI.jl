# Child process of test_instruction_count.jl: counts of executed instructions (examples/instruction_count.jl)
# and, on Windows, the trace of the memory that compiled code allocates (examples/memory_count.jl).
# Printed: one name and one integer per line.
using GPRADFWI
include(joinpath(@__DIR__, "..", "examples", "instruction_count.jl"))
using .InstructionCount

# Exercise the default first, independent of the caller's benchmark setting.
delete!(ENV, "GPR_COUNT_PREDICT")
load_counter(; hook=GPRADFWI._COUNT_POINT, point=GPRADFWI._count_point)
println("point cost ", InstructionCount.POINT_COST[])

# A loop of n identical iterations; the count must grow by the same number of instructions per iteration.
@noinline function loop(x, n)
    s = 0.0
    for i in 1:n
        s += muladd(x, i, s * 1e-3)
    end
    return s
end
# Use one compiled call for all four counts. Passing 2000 as a literal
# in a different closure changed the count by one on Linux.
@noinline count_loop(n::Int) = counted(() -> loop(1.5, n)).instructions
counts = map(count_loop, (1000, 2000, 3000, 2000))
println("loop 1000 ", counts[1]); println("loop 2000 ", counts[2]); println("loop 3000 ", counts[3])
println("loop repeat ", counts[4])

# Parts marked by points, counted with the points switched off (as in every process but a counting one),
# with every instance counted, and with the repeated instances skipped: the three counts are equal.
@noinline function parts(x, n, marked)
    s = 0.0
    for k in 1:n
        marked && GPRADFWI._count_point(98, 7, 0)
        s += loop(x + k, 50)
        marked && GPRADFWI._count_point(98, 7, 1)
    end
    return s
end
active = GPRADFWI._COUNT_POINT[]
GPRADFWI._COUNT_POINT[] = C_NULL
off = counted(() -> parts(0.5, 40, true))
GPRADFWI._COUNT_POINT[] = active
skipping = counted(() -> parts(0.5, 40, true))
InstructionCount.allow_skip(false)
full = counted(() -> parts(0.5, 40, true))
InstructionCount.allow_skip(true)
println("parts off ", off.instructions)
println("parts skipping ", skipping.instructions)
println("parts full ", full.instructions)
println("parts skipped ", only(skipping.parts).skipped)
println("parts values equal ", Int(off.value == skipping.value == full.value == parts(0.5, 40, false)))

# A bare reload must detach the old point. Reinstalling the same counter
# must also leave room for the Windows allocator entries.
load_counter()
bare = counted(() -> parts(0.5, 40, true))
println("bare parts ", length(bare.parts))
println("bare count ", bare.instructions)
for _ in 1:2
    load_counter(; hook=GPRADFWI._COUNT_POINT, point=GPRADFWI._count_point)
end

# A part whose first instance does more work, as a first step that initializes something: it is counted on
# until three consecutive instances agree, and the later instances add that count.
@noinline function first_heavier(x, n)
    s = 0.0
    for k in 1:n
        GPRADFWI._count_point(96, 1, 0)
        s += loop(x + k, k == 1 ? 80 : 40)
        GPRADFWI._count_point(96, 1, 1)
    end
    return s
end
recovered = counted(() -> first_heavier(0.5, 30))
InstructionCount.allow_skip(false)
everything = counted(() -> first_heavier(0.5, 30))
InstructionCount.allow_skip(true)
println("recovered ", recovered.instructions)
println("recovered complete ", everything.instructions)
println("recovered skipped ", only(recovered.parts).skipped)
println("recovered first excess ", only(recovered.parts).first[1] - only(recovered.parts).first[2])

# Parts whose count is affine in their length, predicted from parts of 2 and 4 steps (as the blocks
# of a reverse sweep): the prediction equals the count of every instance.
@noinline function sweep(x, L, n)
    s = 0.0
    for k in 1:n
        GPRADFWI._count_point(97, L, 0)
        s += loop(x + k, 40L)
        GPRADFWI._count_point(97, L, 1)
    end
    return s
end
calibration = calibrate_blocks!(L -> sweep(0.25, L, 3), 97)
predicted = counted(() -> sweep(0.25, 7, 5))
# A one-step remainder can follow complete blocks, as for 560 steps in blocks of 13.
# Make the remainder deliberately non-affine and compare against full stepping.
@noinline function tail(x)
    GPRADFWI._count_point(97, 1, 0)
    y = loop(x, 87)
    GPRADFWI._count_point(97, 1, 1)
    return y
end
@noinline mixed(x) = sweep(x, 7, 5) + tail(x)
with_tail = counted(() -> mixed(0.25))
# A later block does more work despite having the same step count. The
# first six equal counts cannot stand in for those later blocks. Include
# a kind with an installed prediction as well as an ordinary repeated part.
@noinline function variable_work()
    s = 0.0
    for k in 1:12
        GPRADFWI._count_point(95, 7, 0)
        s += loop(k + 0.5, k > 6 ? 300 : 8)
        GPRADFWI._count_point(95, 7, 1)
    end
    return s + mixed(0.25)
end
forced = withenv("GPR_COUNT_PREDICT" => "0") do
    counted(variable_work)
end
resumed = counted(variable_work)
println("full mode skipped ", sum(p -> p.skipped, forced.parts))
println("full mode count ", forced.instructions)
println("resumed prediction ", only(p.skipped for p in resumed.parts if p.kind == 97 && p.length == 7))
println("resumed repeats ", only(p.skipped for p in resumed.parts if p.kind == 95))
InstructionCount.clear_predictions!()
InstructionCount.allow_skip(false)
println("full mode reference ", counted(variable_work).instructions)
withenv("GPR_COUNT_PREDICT" => "0") do
    counted(variable_work)
end
println("still disabled ", sum(p -> p.skipped, counted(variable_work).parts))
complete = counted(() -> sweep(0.25, 7, 5))
println("sweep predicted ", predicted.instructions)
println("sweep complete ", complete.instructions)
println("sweep predicted parts ", sum(p -> p.state === :predicted ? p.skipped : 0, predicted.parts; init=0))
println("sweep slope ", calibration.slope)
direct = counted(() -> mixed(0.25))
InstructionCount.allow_skip(true)
println("tail predicted ", with_tail.instructions)
println("tail complete ", direct.instructions)
println("tail skipped ", only(p.skipped for p in with_tail.parts if p.length == 1))
println("long blocks skipped ", only(p.skipped for p in with_tail.parts if p.length == 7))
# A nested measurement must restore the collector's entry state.
gc_entry = GC.enable(false)
try
    counted(() -> loop(1.5, 10))
    println("restored disabled ", Int(!GC.enable(false)))
finally
    GC.enable(gc_entry)
end

if Sys.iswindows()
    # A call of the allocator counts as one instruction, and so a count that allocates repeats exactly.
    @noinline allocate(n) = ccall(:free, Cvoid, (Ptr{Cvoid},), ccall(:malloc, Ptr{Cvoid}, (Csize_t,), n))
    @noinline function allocating(n)
        for k in 1:n
            allocate(1000 + 64k)
        end
    end
    a, b = counted(() -> allocating(200)), counted(() -> allocating(200))
    println("allocating ", a.instructions); println("allocating repeat ", b.instructions)
    println("allocator calls ", a.allocator_calls)
    include(joinpath(@__DIR__, "..", "examples", "memory_count.jl"))
    MemoryCount.count_records!()
    before = MemoryCount.traced_bytes()
    allocating(10)
    println("traced bytes ", MemoryCount.traced_bytes() - before)
    println("traced live ", MemoryCount.trace_count(:memtrace_live))
    # Two block allocations can reuse space. Two non-block allocations count in full.
    @noinline function example_parts()
        for (kind, n) in ((17, 1024), (17, 2048), (21, 4096), (21, 4096))
            GPRADFWI._count_point(kind, 1, 0)
            allocate(n)
            GPRADFWI._count_point(kind, 1, 1)
        end
    end
    GPRADFWI._COUNT_POINT[] = C_NULL
    memory = MemoryCount.held_memory(example_parts; hook=GPRADFWI._COUNT_POINT, transient=(17,))
    println("reused bytes ", memory.allocated - memory.held)
    println("largest block ", memory.largest_part)
end
