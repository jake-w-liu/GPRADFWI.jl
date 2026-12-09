# Number of threads of this process left with subnormals flushed to zero. The
# solvers set that mode inside their time loops only; a thread left in it would
# read a subnormal bound such as nextfloat(0.0) as zero in later work.
function flushed_threads()
    flags = falses(Threads.maxthreadid())
    flags[Threads.threadid()] = get_zero_subnormals()
    # A static loop runs one iteration on every thread of the default pool.
    Threads.@threads :static for _ in 1:Threads.nthreads(:default)
        flags[Threads.threadid()] |= get_zero_subnormals()
    end
    # The interactive pool has no static schedule; many short tasks reach its threads.
    if Threads.nthreads(:interactive) > 0
        probes = [Threads.@spawn :interactive (Threads.threadid(), get_zero_subnormals())
                  for _ in 1:64Threads.nthreads(:interactive)]
        for (id, flag) in fetch.(probes)
            flags[id] |= flag
        end
    end
    return count(flags)
end
