# Without a kernel backend, the reverse sweep of the 3D hand adjoint runs as
# loops over the interior and the CPML strips, as the native forward step
# does. It must return the gradient of the portable kernels bit for bit, and
# agree with reverse-mode AD, on grids whose layers are adjacent (n = 2p+1),
# one cell apart (n = 2p+2), absent along one axis or one cell wide.
import KernelAbstractions as KA
include("hand_adjoint3d_problems.jl")

@testset "Region loops of the 3D hand adjoint against kernels and AD" begin
    fields(r) = (r.gradient.eps_inf, r.gradient.sigma, r.gradient.strengths..., r.gradient.relaxation_times...)
    bits(x) = reinterpret(UInt64, Float64.(x))
    cases = (((9, 7, 11), (4, 3, 5), 1, :ragged, false), ((12, 9, 8), (0, 2, 3), 0, :ragged, false),
             ((10, 10, 10), (1, 1, 1), 1, :full, true), ((8, 10, 9), (3, 4, 2), 2, :full, false))
    for (dims, npml, poles, maskkind, uniform) in cases
        q = hand3d_problem(dims, npml, poles; maskkind, uniform)
        args = (q.grid, q.model, q.source, q.rx, q.w, q.obs)
        for pole_gradients in unique((false, poles > 0))
            native = gradient3d(args...; mask=q.mask, pole_gradients)
            kernels = gradient3d(args...; mask=q.mask, pole_gradients, backend=KA.CPU())
            @test native.misfit == kernels.misfit
            @test all(map((a, b) -> bits(a) == bits(b), fields(native), fields(kernels)))
            @test all(a -> norm(a) > 0, fields(native))
            ad = ad_gradient3d(args...; mask=q.mask, pole_gradients)
            @test native.misfit ≈ ad.misfit rtol=1e-13
            for (a, b) in zip(fields(native), fields(ad))
                @test norm(a - b) <= 1e-12 * norm(b)
            end
        end
    end
    q = hand3d_problem((9, 7, 11), (4, 3, 5), 1; maskkind=:ragged)
    args = (q.grid, q.model, q.source, q.rx, q.w, q.obs)
    single = gradient3d(args...; mask=q.mask, pole_gradients=true, precision=Float32)
    portable = gradient3d(args...; mask=q.mask, pole_gradients=true, precision=Float32, backend=KA.CPU())
    @test single.misfit == portable.misfit
    @test all(map((a, b) -> bits(a) == bits(b), fields(single), fields(portable)))
    # Two weighted shots of unequal length and all four properties.
    s2 = YeePoint3D(4, 3, 4, :Ex)
    target = DebyeModel3D(q.model.eps_inf .* (1 .+ 0.2 .* q.mask), q.model.sigma;
                          strengths=q.model.strengths, relaxation_times=q.model.relaxation_times)
    sources, receivers, waves = [q.source, s2], [q.rx, q.rx[1:5]], [q.w, q.w[1:30]]
    data = forward3d_survey(q.grid, target, sources, receivers, waves)
    fit(backend) = run_fwi3d(q.grid, q.model, sources, receivers, waves, data, q.mask; param_type=:material,
                             shot_weights=[0.7, 1.3], max_iter=3, verbose=false, backend)
    a, b = fit(nothing), fit(KA.CPU())
    @test a.n_iter > 0 && last(a.loss_history) < first(a.loss_history)
    @test bits(a.x) == bits(b.x) && a.loss_history == b.loss_history
    # The threaded reverse sweep of a process with four threads returns the same bits.
    child = joinpath(@__DIR__, "hand_adjoint3d_threads_child.jl")
    command(threads) = `$(Base.julia_cmd()) --startup-file=no --threads=$threads --project=$(Base.active_project()) $child`
    one, four = fetch.([@async read(command(t), String) for t in (1, 4)])
    value(output, key) = only(filter(startswith(key * " "), split(output, '\n')))
    @test value(four, "threads") == "threads 4"
    @test value(one, "misfit") == value(four, "misfit")
    @test value(one, "gradient") == value(four, "gradient")
    @test value(one, "full misfit") == value(four, "full misfit")
    @test value(one, "full gradient") == value(four, "full gradient")
    @test value(one, "flushed threads") == value(four, "flushed threads") == "flushed threads 0"
end
