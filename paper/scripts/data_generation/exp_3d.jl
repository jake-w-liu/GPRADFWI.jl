# A buried dispersive cylinder imaged from surface data with the 3D solver.
# The cylinder is oblique to the acquisition grid, so no 2D section represents it.
# Arguments:
#   gradient    ad (Enzyme, CPU), adjoint (hand-derived, CPU) or cuda (hand-derived, GPU)
#   iterations  default MAX_ITER; another cap is appended to the names of the tables
#   lambda      weight of the smoothness penalty, default 1e-3
include("common.jl")

include(joinpath(PKG, "examples", "scenes3d.jl"))

function main(mode, iterations, lambda)
    s = cylinder3d_scene()
    N, H, NT, FC = size(s.grid), s.spacing, length(s.wave), s.centre_frequency
    SURFACE, INTERFACE, ANTENNA = s.surface, s.interface, s.antenna
    ns = length(s.sources)
    waves = fill(s.wave, ns)
    observed = forward3d_survey(s.grid, s.truth, s.sources, fill(s.receivers, ns), waves)
    options = if mode == "ad"
        (; gradient_backend=:enzyme)
    elseif mode == "adjoint"
        (; gradient_backend=:adjoint)
    elseif mode == "cuda"
        (; gradient_backend=:adjoint, backend=Main.CUDA.CUDABackend())
    else
        error("choose ad, adjoint or cuda")
    end
    trace = NamedTuple[]
    record(state) = push!(trace, (; iteration=state.iteration, seconds=time() - started[]))
    started = Ref(time())
    seconds = @elapsed r = run_fwi3d(s.grid, s.host, s.sources, s.receivers, waves, observed, s.window;
        param_type=:eps_inf, max_iter=iterations, lambda, callback=record, verbose=false, options...)
    est, truth, host = r.eps_inf_est, s.truth.eps_inf, s.host.eps_inf
    label = "inversion3d_$(mode)_lambda$(lambda)" * (iterations == MAX_ITER ? "" : "_$(iterations)")
    row = (; gradient=mode, nx=N[1], ny=N[2], nz=N[3], spacing_m=H, dt_s=s.grid.dt, steps=NT, centre_frequency_hz=FC,
             shots=ns, traces_per_shot=length(s.receivers), parameters=count(s.window), target_voxels=count(s.target),
             lambda, iterations=r.n_iter, data_initial=first(r.loss_data_history), data_final=last(r.loss_data_history),
             data_reduction_pct=reduction_pct(r.loss_data_history), penalty_final=last(r.loss_reg_eps_history),
             recovery(est, truth, host, s.window)..., wall_seconds=seconds)
    write_rows(joinpath(DATA, "$(label)_summary.csv"), [row]; comment=provenance())
    write_rows(joinpath(DATA, "$(label)_history.csv"),
        [(; h..., seconds=k == 1 ? 0.0 : trace[k-1].seconds) for (k, h) in enumerate(history_rows(r))])
    write_rows(joinpath(DATA, "$(label)_model.csv"),
        [(; i=I[1], j=I[2], k=I[3], x_m=(I[1] - 0.5) * H, y_m=(I[2] - 0.5) * H, depth_m=(I[3] - SURFACE + 0.5) * H,
            eps_true=truth[I], eps_host=host[I], eps_est=est[I], target=Int(s.target[I]))
         for I in findall(s.window)];
        comment="voxel centres; first soil voxel k=$(SURFACE), lower layer from k=$(INTERFACE), antennas at k=$(ANTENNA)")
    write_rows(joinpath(DATA, "inversion3d_geometry.csv"),
        vcat([(; item="source", component=String(p.component), x_m=(p.ix - 0.5) * H, y_m=(p.iy - 0.5) * H) for p in s.sources],
             [(; item="receiver", component=String(p.component), x_m=(p.ix - 0.5) * H, y_m=(p.iy - 0.5) * H) for p in s.receivers]))
    println(row)
end

# The GPU package comes from the user's default environment and is loaded only on request.
first(ARGS) == "cuda" && @eval using CUDA
main(ARGS[1], length(ARGS) > 1 ? parse(Int, ARGS[2]) : MAX_ITER, length(ARGS) > 2 ? parse(Float64, ARGS[3]) : 1e-3)
