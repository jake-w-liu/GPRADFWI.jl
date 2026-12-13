# Child process of test_shot_threads2d.jl: a three-shot 2D inversion with the
# hand adjoint under the thread layout of this process. The results are
# printed with all their digits for comparison with a one-thread process.
using GPRADFWI
pool, threads = GPRADFWI._shot_pool()
println("shot pool ", pool, " ", threads)
nx, ny, nt = 30, 26, 150
configs = [create_config(nx=nx, ny=ny, dx=0.01, fc=600e6, npml=6, nt=nt, src_ix=ix, src_iy=8,
                         rx_iy=8, rx_ix_list=collect(8:3:23)) for ix in (9, 15, 21)]
host = (fill(4.0, nx, ny), fill(2.0, nx, ny), fill(0.3e-9, nx, ny), fill(0.004, nx, ny))
truth = copy(host[1])
truth[13:17, 14:18] .= 7.0
waves = [create_source(c) for c in configs]
observed = [run_forward!(c, truth, host[2], host[3], host[4], w) for (c, w) in zip(configs, waves)]
mask = falses(nx, ny)
mask[11:19, 12:20] .= true
fit = run_fwi_multisource(configs, observed, waves, host..., mask; max_iter=4,
                          gradient_backend=:adjoint, lambda=1e-3, verbose=false)
println("misfit reduction ", last(fit.loss_data_history) / first(fit.loss_data_history))
println("losses ", repr(fit.loss_history))
println("model ", repr(fit.eps_inf_est[mask]))
# Every shot in a batch must see the preceding batch already reduced.
total = zeros(2)
values = [1e20, 1., -1e20, 2., 4., 7., 3.]
GPRADFWI._sum_shot_gradients!(total, length(values)) do k
    @assert total[1] == ((k-1) ÷ threads)*threads
    [1.,values[k]]
end
@assert total == [7.,16.]
recomputed = run_fwi_multisource(configs, observed, waves, host..., mask; max_iter=4,
                                 gradient_backend=:adjoint, lambda=1e-3, verbose=false,
                                 keep_forward_bytes=0)
@assert recomputed.grad_norm_history == fit.grad_norm_history
@assert recomputed.eps_inf_est == fit.eps_inf_est
# With several threads every shot has its own task in the pool named above,
# and a failed shot raises its own error.
caller = current_task()
println("task pools ", join(unique(GPRADFWI._map_shots(k -> Threads.threadpool(), 3)), ' '))
println("shots on the calling task ", count(GPRADFWI._map_shots(k -> current_task() === caller, 3)))
raised = try
    GPRADFWI._map_shots(k -> k == 2 ? throw(ArgumentError("shot 2")) : k, 3)
catch err
    typeof(err)
end
println("failed shot raises ", raised)
include(joinpath(@__DIR__, "flushed_threads.jl"))
println("flushed threads ", flushed_threads())
