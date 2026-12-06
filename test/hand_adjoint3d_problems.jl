# Small 3D problems for the tests of the native hand-adjoint reverse sweep:
# heterogeneous Debye media, receivers of all six components in the interior,
# in the layers and in a corner, one duplicate receiver.
using Random
function hand3d_problem(dims, npml, poles; maskkind=:block, uniform=false, nt=40, seed=7)
    rng = MersenneTwister(seed)
    grid = YeeGrid3D(dims...; spacing=(0.012, 0.014, 0.011), npml)
    n = size(grid)
    field(base, spread) = uniform ? base : base .* (1 .+ spread .* rand(rng, n...))
    strengths = Tuple(field(1.2 + 0.6q, 0.3) for q in 1:poles)
    times = Tuple(field((0.4 + 3q) * grid.dt, 0.3) for q in 1:poles)
    model = DebyeModel3D(field(3.3, 0.2), field(0.004, 0.5); strengths, relaxation_times=times)
    c = n .÷ 2
    mask = falses(n)
    if maskkind == :block
        mask[c[1]-1:c[1]+1, c[2]-1:c[2]+1, c[3]-1:c[3]] .= true
    elseif maskkind == :ragged
        foreach(I -> mask[I] = rand(rng) < 0.35, CartesianIndices(mask))
    else
        mask .= true
    end
    perturb(a) = a isa Number ? 1.1a : a .* (1 .+ 0.15 .* mask .* rand(rng, n...))
    truth = DebyeModel3D(perturb(model.eps_inf), perturb(model.sigma); strengths=map(perturb, model.strengths),
                         relaxation_times=model.relaxation_times)
    components = (:Ex, :Ey, :Ez, :Hx, :Hy, :Hz)
    spots = [(c[1]+1, c[2], c[3]), (2, c[2], c[3]), (c[1], 2, 2), (n[1]-1, n[2]-1, c[3]), (2, 2, 2), (c[1], c[2]+1, n[3]-1)]
    rx = [YeePoint3D(s..., components[mod1(k + m, 6)]) for (k, s) in enumerate(spots) for m in 0:1]
    push!(rx, rx[1])
    source = YeePoint3D(c[1], c[2], c[3] - 1, :Ey)
    t = ((1:nt) .- 0.5) .* grid.dt
    a = (pi * 0.05 / grid.dt .* (t .- 24grid.dt)) .^ 2
    w = 1e-5 .* (1 .- 2 .* a) .* exp.(-a)
    obs = forward3d(grid, truth, source, rx, w)
    return (; grid, model, mask, rx, source, w, obs)
end
