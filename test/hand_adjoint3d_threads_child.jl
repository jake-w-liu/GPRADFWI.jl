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
include(joinpath(@__DIR__, "flushed_threads.jl"))
println("flushed threads ", flushed_threads())
