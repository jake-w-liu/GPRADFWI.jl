# Why the cell-by-cell conductivity has the wrong sign.
#   sweep_single | sweep_dual : the Debye pole of the target moves from the
#     host pole (fraction 0) to its true pole (fraction 1). Permittivity and
#     conductivity of the target are fitted on its true support while the
#     host pole is assumed.
#   properties | properties_noisy : the four Debye properties of the target
#     are fitted on its true support with the reverse-mode gradient.
include("common.jl")
import GPRADFWI: TraceFit
ctx = Primary.build_full_domain_context()
host = Primary.build_initial_model(ctx)
target = ctx.eps_inf_true .!= host[1]
value(m) = only(unique(m[target]))
const TRUE = map(value, (ctx.eps_inf_true, ctx.deps_true, ctx.tau_true, ctx.sigma_true))
const HOST = map(value, host)
f0 = first(ctx.configs).source.fc

function with_target(values)
    maps = map(copy, host)
    for (m, v) in zip(maps, values)
        m[target] .= v
    end
    return maps
end

function band(frequency)
    return map(ctx.configs) do c
        src = SourceConfig(frequency, c.source.ix, c.source.iy, 1.5 / frequency)
        cfg = FDTDConfig(c.nx, c.ny, c.dx, c.dy, c.dt, c.nt, c.cpml, src, c.rx_ix, c.rx_iy)
        w = create_source(cfg)
        cfg, w ./ norm(w)
    end
end

# Conductivity that gives the loss of a Debye pole at angular frequency w.
pole_loss(w, strength, tau) = w * GPRADFWI.eps0 * strength * w * tau / (1 + (w * tau)^2)

function sweep(label, shots)
    configs, waves = first.(shots), last.(shots)
    function traces(v)
        samples = packed_traces(configs, waves, with_target(v))
        samples ./= sqrt(length(shots))
        return samples
    end
    assumed(x) = traces((x[1], HOST[2], HOST[3], x[2]))
    scales, lower, upper = [HOST[1], HOST[4]], [1.0, 0.0], [25.0, 0.1]
    fractions = haskey(ENV, "GPR_SMOKE") ? [0.0, 1.0] :
                [0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    w0 = 2pi * f0
    x = [HOST[1], HOST[4]]
    rows = map(fractions) do fraction
        strength = HOST[2] + fraction * (TRUE[2] - HOST[2])
        tau = HOST[3] + fraction * (TRUE[3] - HOST[3])
        observed = traces((TRUE[1], strength, tau, TRUE[4]))
        x, loss = TraceFit.fit_traces(assumed, observed, x, scales, lower, upper; max_iter=12)
        (; bands=label, fraction, target_strength=strength, target_tau_ns=1e9tau,
           fit_eps=x[1], fit_sigma=x[2], fit_sigma_contrast=x[2] - HOST[4],
           true_sigma_contrast=TRUE[4] - HOST[4], final_loss=last(loss), first_loss=first(loss),
           pole_loss_difference=pole_loss(w0, strength, tau) - pole_loss(w0, HOST[2], HOST[3]))
    end
    write_rows(joinpath(DATA, "crosstalk_$(label).csv"), collect(rows);
               comment=provenance() * "; fit_sigma, fit_sigma_contrast, true_sigma_contrast and pole_loss_difference in S/m")
end

function properties(label, snr)
    obs = ctx.obs_datas_clean
    if !isnothing(snr)
        rng = MersenneTwister(4242)
        obs = [first(noisy(d, snr, rng)) for d in obs]
    end
    scale = [HOST...]
    lower, upper = [1.0, 0.05, 0.05e-9, 0.0], [25.0, 30.0, 2e-9, 0.08]
    function terms(x)
        m = with_target(x)
        loss = sum(k -> compute_misfit(run_forward!(ctx.configs[k], m..., ctx.src_waveforms[k]), obs[k]),
                   eachindex(obs))
        return (; total=loss, data=loss, reg_eps=0.0, reg_sigma=0.0)
    end
    path = Vector{Float64}[]
    function gradient(x)
        push!(path, copy(x))
        m = with_target(x)
        g = zeros(4)
        for k in eachindex(obs)
            parts = debye_gradient(ctx.configs[k], obs[k], ctx.src_waveforms[k], m..., target).gradient
            g .+= (sum(parts.eps_inf), sum(parts.deps), sum(parts.tau), sum(parts.sigma))
        end
        return g
    end
    seconds = @elapsed r = GPRADFWI._projected_lbfgs(terms, gradient, [HOST...], lower, upper;
        max_iter=haskey(ENV, "GPR_SMOKE") ? 2 : 80, verbose=false, scale)
    rows = [(; quantity=name, truth=TRUE[k], host=HOST[k], estimate=r.x[k]) for (k, name) in
            enumerate(("eps_inf", "strength", "tau_s", "sigma_Spm"))]
    write_rows(joinpath(DATA, "crosstalk_$(label).csv"), rows;
               comment=provenance() * "; iterations=$(length(r.loss_history)-1), loss $(first(r.loss_history)) -> $(last(r.loss_history)), noise_snr_db=$(snr), seconds=$(seconds)")
    write_rows(joinpath(DATA, "crosstalk_$(label)_path.csv"),
               [(; evaluation=k, eps_inf=p[1], strength=p[2], tau_s=p[3], sigma_Spm=p[4])
                for (k, p) in enumerate(path)]; comment=provenance())
    println(rows)
end

case = only(ARGS)
case == "sweep_single" ? sweep("single_band", band(f0)) :
# The second band is centred at 1.8 times the first (900 MHz); `1.8f0` would be the Float32 number 1.8.
case == "sweep_dual" ? sweep("dual_band", vcat(band(f0), band(1.8 * f0))) :
case == "properties" ? properties("properties", nothing) :
case == "properties_noisy" ? properties("properties_noisy", 50) : error("unknown case")
