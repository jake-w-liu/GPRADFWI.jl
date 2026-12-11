using GPRADFWI, Test

# Run in each multithreaded layout of test_enzyme_shot_threads3d.jl. A caller
# may release its input arrays as soon as cancellation propagates.
@testset "Interrupted shot caller joins its workers" begin
    for enzyme in (false, true)
        started, release = Threads.Event(), Threads.Event()
        finished = Threads.Atomic{Int}(0)
        function shot(k)
            k == 1 && notify(started)
            wait(release)
            Threads.atomic_add!(finished, 1)
            return k
        end
        caller = @async try
            if enzyme
                GPRADFWI._concurrent_enzyme_shots(shot, 1:3, 3; compiled=Set{Any}([nothing]))
            else
                GPRADFWI._map_shots(shot, 3)
            end
            nothing
        catch err
            paused = lock(() -> !isempty(GPRADFWI._GC_PAUSES), GPRADFWI._GC_PAUSE_LOCK)
            (typeof(err), finished[], paused)
        end
        wait(started)
        # Both caller and controller are sticky on this thread. Yield gives
        # the caller its scheduled interrupt before the workers are released.
        schedule(caller, InterruptException(); error=true)
        yield()
        notify(release)
        @test fetch(caller) == (InterruptException, 3, false)
    end
end
