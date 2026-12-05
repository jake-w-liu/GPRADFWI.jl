# julia --project=. examples/analyze_joint_crosstalk.jl [reduced|primary] [output_directory]
module JointCrosstalkExample

using GPRADFWI
using LinearAlgebra
import GPRADFWI: TraceFit
module ReducedSurvey
include("revision_reduced_common.jl")
end
module PrimarySurvey
include("full_domain_problem.jl")
end

function source_band(configs, frequency)
    return map(configs) do c
        src = SourceConfig(frequency, c.source.ix, c.source.iy, 1.5 / frequency)
        cfg = FDTDConfig(c.nx, c.ny, c.dx, c.dy, c.dt, c.nt, c.cpml, src, c.rx_ix, c.rx_iy)
        w = create_source(cfg)
        w ./= norm(w)
        return cfg, w
    end
end

function generate(scope="reduced")
    if scope == "reduced"
        ctx = ReducedSurvey.build_reduced_multisource_context()
        host = ReducedSurvey.build_initial_model(ctx)
    elseif scope == "primary"
        ctx = PrimarySurvey.build_full_domain_context()
        host = PrimarySurvey.build_initial_model(ctx)
    else
        throw(ArgumentError("choose reduced or primary"))
    end
    eps_bg, deps_bg, tau_bg, sigma_bg = host
    # Isolate the two contrast amplitudes on the known support. This diagnostic
    # subspace deliberately removes target localization and spatial smoothing.
    target = ctx.eps_inf_true .!= eps_bg
    true_x = [only(unique(ctx.eps_inf_true[target])), only(unique(ctx.sigma_true[target]))]
    x0 = [only(unique(eps_bg[target])), only(unique(sigma_bg[target]))]
    lower, upper = [1.0, 0.0], [25.0, 0.1]
    scales = copy(x0)  # one fractional change of each physical host parameter
    f0 = first(ctx.configs).source.fc
    nominal = source_band(ctx.configs, f0)
    higher = source_band(ctx.configs, 1.8 * f0)
    rows = NamedTuple[]
    for (band, shots) in (("nominal", nominal), ("dual_band", vcat(nominal, higher)))
        function traces(x, deps, tau)
            eps_map, sigma = copy(eps_bg), copy(sigma_bg)
            eps_map[target] .= x[1]
            sigma[target] .= x[2]
            # Match total transmitted discrete wavelet energy between surveys.
            return reduce(vcat, [vec(run_forward!(cfg, eps_map, deps, tau, sigma, w))
                                 for (cfg, w) in shots]) ./ sqrt(length(shots))
        end
        assumed(x) = traces(x, deps_bg, tau_bg)
        # Finite differences of time traces are independent of the AD loss
        # gradient. Repeat at half step to detect truncation/roundoff.
        matched, J = TraceFit.trace_jacobian(assumed, true_x, scales, lower, upper)
        _, Jhalf = TraceFit.trace_jacobian(assumed, true_x, scales, lower, upper; h=1e-4)
        step_error = norm(Jhalf - J) / norm(Jhalf)
        step_error < 1e-5 || error("unstable joint sensitivity estimate, relative change $step_error")
        eps_col, sigma_col = eachcol(Jhalf)
        cosine = dot(eps_col, sigma_col) / (norm(eps_col) * norm(sigma_col))
        for (pole_case, observed) in (("matched", matched),
                                       ("unmodelled_target_poles",
                                        traces(true_x, ctx.deps_true, ctx.tau_true)))
            # Bias from projecting a pure pole-model discrepancy onto the
            # two-parameter tangent space at the true epsilon and sigma.
            residual = observed .- matched
            bias = scales .* (Jhalf \ residual)
            estimate, loss = TraceFit.fit_traces(assumed, observed, x0, scales,
                                                  lower, upper; max_iter=10)
            row = (survey=scope, band=band, pole_case=pole_case, n_shots=length(shots),
                   nx=ctx.nx, ny=ctx.ny, nt=first(ctx.configs).nt,
                   nominal_hz=f0, max_hz=band == "nominal" ? f0 : 1.8*f0,
                   target_cells=count(target), n_contrast_parameters=2,
                   eps_scale=scales[1], sigma_scale=scales[2],
                   eps_column_norm=norm(eps_col), sigma_column_norm=norm(sigma_col),
                   column_cosine=cosine, condition_physical=cond(Jhalf * Diagonal(1 ./ scales)),
                   condition_scaled=cond(Jhalf), jacobian_step_relative_error=step_error,
                   initial_data_loss=first(loss), final_data_loss=last(loss),
                   true_eps=true_x[1], fit_eps=estimate[1], true_sigma=true_x[2],
                   fit_sigma=estimate[2], host_sigma=x0[2],
                   true_sigma_contrast=true_x[2]-x0[2],
                   fit_sigma_contrast=estimate[2]-x0[2],
                   linearized_eps_bias=bias[1], linearized_sigma_bias=bias[2])
            push!(rows, row)
            println(row)
            flush(stdout)
        end
    end
    return rows
end

function main(args=ARGS)
    length(args) <= 2 || throw(ArgumentError("expected a survey name and optional output directory"))
    scope = isempty(args) ? "reduced" : first(args)
    out = length(args) < 2 ? get(ENV, "GPR_DATADIR", nothing) : args[2]
    rows = generate(scope)
    if out !== nothing
        mkpath(out)
        open(joinpath(out, "joint_crosstalk_$(scope).csv"), "w") do io
            println(io, join(keys(first(rows)), ','))
            foreach(row -> println(io, join(values(row), ',')), rows)
        end
    end
    return rows
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    JointCrosstalkExample.main()
end
