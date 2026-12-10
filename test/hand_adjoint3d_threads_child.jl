# Child process of test_hand_adjoint3d_regions.jl: the native 3D hand adjoint
# on a grid large enough for the threaded reverse sweep. Prints the bit
# patterns of the gradient for comparison with a one-thread process.
using GPRADFWI
include(joinpath(@__DIR__, "hand_adjoint3d_problems.jl"))
q = hand3d_problem((20, 18, 16), (4, 3, 5), 1; maskkind=:ragged, nt=40)
r = gradient3d(q.grid, q.model, q.source, q.rx, q.w, q.obs; mask=q.mask, pole_gradients=true)
println("threads ", Threads.nthreads())
println("misfit ", reinterpret(UInt64, r.misfit))
println("gradient ", hash(map(v -> reinterpret(UInt64, v), (r.gradient.eps_inf, r.gradient.sigma,
                                                            r.gradient.strengths..., r.gradient.relaxation_times...))))
# The whole grid as mask: consecutive voxels form runs of at most 1,024 cells, and
# with four threads the history of the 10,560 voxels is recorded by several tasks.
full = hand3d_problem((24, 22, 20), (4, 3, 5), 1; maskkind=:full, nt=30)
length(unique(GPRADFWI._r3_cell_runs(1:5000)[3, :])) == 2 || error("runs of whole grid lines are not divided")
f = gradient3d(full.grid, full.model, full.source, full.rx, full.w, full.obs; mask=full.mask, pole_gradients=true)
println("full misfit ", reinterpret(UInt64, f.misfit))
println("full gradient ", hash(map(v -> reinterpret(UInt64, v), (f.gradient.eps_inf, f.gradient.sigma,
                                                                 f.gradient.strengths..., f.gradient.relaxation_times...))))
include(joinpath(@__DIR__, "flushed_threads.jl"))
println("flushed threads ", flushed_threads())
