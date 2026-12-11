# Child process of test_enzyme_shot_threads3d.jl: a small 3D inversion driven
# by the Enzyme gradient on three threads, compared with the hand adjoint. The
# three threads are default threads (`--threads=3`) or, with one default
# thread, interactive threads (`--threads=1,3`).
using GPRADFWI
GPRADFWI._shot_pool()[2] == 3 || error("this script needs three threads for the shots")
println("shot pool ", GPRADFWI._shot_pool()[1])
n = (22, 20, 18)
grid = YeeGrid3D(n...; spacing=0.02, npml=4)
model(e) = DebyeModel3D(e, fill(0.005, n); strengths=(fill(2.0, n),), relaxation_times=(fill(0.3e-9, n),))
host = model(fill(4.0, n))
e = fill(4.0, n)
e[10:13, 9:12, 9:11] .= 9.0
truth = model(e)
window = falses(n)
window[8:15, 7:14, 8:13] .= true
sources = [YeePoint3D(i, j, 6, c) for (i, j, c) in ((8, 8, :Ey), (15, 13, :Ex), (11, 10, :Ey), (8, 13, :Ex))]
receivers = [YeePoint3D(i, j, 6, c) for i in 7:3:16 for j in 7:3:14 for c in (:Ex, :Ey)]
t = ((1:60) .- 0.5) .* grid.dt
a = (pi * 400e6 .* (t .- 1.5 / 400e6)) .^ 2
waves = fill(1e-3 .* (1 .- 2 .* a) .* exp.(-a), length(sources))
observed = forward3d_survey(grid, truth, sources, fill(receivers, length(sources)), waves)
# Four shots: after the two serial shots of the first gradient, every gradient runs three concurrently.
fit(kind) = run_fwi3d(grid, host, sources, receivers, waves, observed, window;
                      max_iter=3, gradient_backend=kind, verbose=false)
ad, adjoint = fit(:enzyme), fit(:adjoint)
println("misfit reduction ", last(ad.loss_data_history) / first(ad.loss_data_history))
println("model difference ", maximum(abs, ad.eps_inf_est .- adjoint.eps_inf_est))
# Unit and non-unit shot weights need two compiled versions of the Enzyme
# block: the first shot of each version runs before any concurrent batch.
weights = [1.0, 0.7, 2.0, 1.3]
mixed(kind) = run_fwi3d(grid, host, sources, receivers, waves, observed, window; shot_weights=weights,
                        max_iter=2, gradient_backend=kind, verbose=false)
println("mixed weights model difference ", maximum(abs, mixed(:enzyme).eps_inf_est .- mixed(:adjoint).eps_inf_est))
spans = Vector{NTuple{2,Float64}}(undef, 6)
GPRADFWI._concurrent_enzyme_shots(1:6, 6; variant=isodd, bytes=Returns(1)) do k
    started = time(); sleep(0.3); spans[k] = (started, time()); k
end
first_two_end = max(spans[1][2], spans[2][2])
println("warm-up before batches ", spans[1][2] <= spans[2][1] && all(spans[k][1] >= first_two_end for k in 3:6))
failed = try
    GPRADFWI._concurrent_enzyme_shots(1:4, 4) do k
        k == 3 && throw(DomainError(k, "shot 3"))
        k
    end
    "nothing"
catch err
    string(typeof(err))
end
println("failed shot raises ", failed)
# `GC.enable` acts per thread. A caller that resumes on another thread after the shots
# must still leave the collector running (a call from a spawned task, which may migrate).
pauses() = Base.gc_num().pause
collects() = (before = pauses(); GC.gc(); pauses() > before)
caller_pool = GPRADFWI._shot_pool()[1]
runs = map(1:12) do _
    fetch(Threads.@spawn caller_pool GPRADFWI._concurrent_enzyme_shots(1:3, 3) do k
        sleep(0.02); k
    end)
    collects()
end
println("collector runs after spawned calls ", all(runs))
# Two calls whose pauses overlap (the first ends first) must leave the collector running, and a
# caller in a spawned task must stay free to migrate (`@async` pins only an internal helper).
overlap = map(1:6) do _
    first_call = @async GPRADFWI._concurrent_enzyme_shots(1:3, 3) do k
        sleep(0.03); k
    end
    second_call = @async GPRADFWI._concurrent_enzyme_shots(1:3, 3) do k
        sleep(0.12); k
    end
    fetch(first_call); fetch(second_call)
    collects()
end
println("collector runs after overlapping calls ", all(overlap))
pinned = fetch(Threads.@spawn caller_pool begin
    GPRADFWI._concurrent_enzyme_shots(k -> k, 1:3, 3)
    current_task().sticky
end)
println("caller stays unpinned ", !pinned)
# With one default thread the pause must not wait for it: a task that holds the default thread
# without yielding (for at most 20 s), but reaches the safepoints that every collection needs,
# must not delay a call from an interactive task.
if Threads.nthreads(:default) == 1
    release = Threads.Atomic{Bool}(false)
    blocker = Threads.@spawn :default (started = time(); while !release[] && time() - started < 20; GC.safepoint(); end)
    elapsed = fetch(Threads.@spawn :interactive begin
        seconds = @elapsed GPRADFWI._concurrent_enzyme_shots(k -> k, 1:3, 3)
        release[] = true
        seconds
    end)
    wait(blocker)
    println("busy default thread does not delay the call ", elapsed < 10)
else
    println("busy default thread does not delay the call true")
end
# Interrupts can reach the pause while it waits for a shot and again while it waits for the
# remaining shots; the collector must stay off until every shot has ended, then run again.
pause_table() = lock(() -> copy(GPRADFWI._GC_PAUSES), GPRADFWI._GC_PAUSE_LOCK)
function waiter_of(task)
    for _ in 1:1000
        waiting = collect(task.donenotify.waitq)
        isempty(waiting) || return first(waiting)
        sleep(0.01)
    end
    error("no task waits for the first shot")
end
first_shot = Threads.Atomic{Int}(0)
shot_tasks = Dict{Int,Task}()
shot_lock = ReentrantLock()
collected_inside = Ref(true)
# (`compiled` skips the serial warm-up shot, so that all three shots run in the batch)
interrupted = @async try
    GPRADFWI._concurrent_enzyme_shots(1:3, 3; compiled=Set{Any}([nothing])) do k
        lock(() -> shot_tasks[k] = current_task(), shot_lock)
        k == 1 || (sleep(0.2); return k)
        first_shot[] = 1
        sleep(2.5)
        collected_inside[] = collects()
        return k
    end
    "no error"
catch
    "error"
end
while first_shot[] == 0
    sleep(0.01)
end
first_task = lock(() -> shot_tasks[1], shot_lock)
pause_task = waiter_of(first_task)
schedule(pause_task, InterruptException(); error=true)
sleep(0.5)
waiter_of(first_task) === pause_task && schedule(pause_task, InterruptException(); error=true)
outcome = fetch(interrupted)
first_done = istaskdone(first_task)
println("interrupted pause outlasts the shots ", outcome == "error" && first_done && !collected_inside[] &&
        isempty(pause_table()) && collects())
# An interrupt that reaches the pause while it waits for the lock of the pause table must
# not leave the collector paused.
paused, resume_now = Threads.Event(), Threads.Event()
resumer = @async begin
    thread = GPRADFWI._pause_collector()
    notify(paused)
    wait(resume_now)
    GPRADFWI._resume_collector(thread)
end
wait(paused)
lock(GPRADFWI._GC_PAUSE_LOCK)
notify(resume_now)
waits_for_lock = false
for _ in 1:1000
    global waits_for_lock = resumer in collect(GPRADFWI._GC_PAUSE_LOCK.cond_wait.waitq)
    waits_for_lock && break
    sleep(0.01)
end
waits_for_lock && schedule(resumer, InterruptException(); error=true)
yield()
unlock(GPRADFWI._GC_PAUSE_LOCK)
raised = try
    wait(resumer)
    "nothing"
catch err
    string(typeof(err.task.exception))
end
println("interrupted resume ", waits_for_lock && raised == "InterruptException" && isempty(pause_table()) && collects())
include(joinpath(@__DIR__, "flushed_threads.jl"))
println("flushed threads ", flushed_threads())
include(joinpath(@__DIR__, "shot_cancellation.jl"))
include(joinpath(@__DIR__, "shot_batch_budget.jl"))
