# The sampler of the memory children (ad_tape_child.jl, ad_tape3d_child.jl).
function resident_bytes()
    rss = Ref{Csize_t}(0)
    ccall(:uv_resident_set_memory, Cint, (Ref{Csize_t},), rss) == 0 || error("resident memory is unavailable")
    return Int(rss[])
end

function rise_during(f)
    other = Threads.threadpool() === :interactive ? :default : :interactive
    done, started = Threads.Atomic{Bool}(false), Threads.Atomic{Bool}(false)
    GC.gc()
    start = resident_bytes()
    sampler = Threads.@spawn other begin
        peak = resident_bytes()
        started[] = true
        while !done[]
            peak = max(peak, resident_bytes())
            Libc.systemsleep(0.001)
            GC.safepoint()
        end
        max(peak, resident_bytes())
    end
    try
        while !started[]
            istaskdone(sampler) && fetch(sampler)
            yield()
        end
        f()
    finally
        done[] = true
    end
    return fetch(sampler) - start
end

