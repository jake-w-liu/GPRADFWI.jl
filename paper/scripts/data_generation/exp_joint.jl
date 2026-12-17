# Cell-by-cell inversion of permittivity and conductivity on the primary scene.
# Arguments: case label and, optionally, a number of iterations other than
# the common budget. Pole parameters in the window are held at the host
# values, or at the true values in the cases named true_poles. In true_model_sigma the
# permittivity and the poles are fixed at their true values and the conductivity alone
# is inverted. image_eps_sigma inverts the conductivity alone in the same way, with the
# true poles and with eps_inf fixed at the image of eps_inf that true_poles_lambda0
# returned (read from its maps table in joint_runs, so that case must run first).
include("common.jl")
ctx = Primary.build_full_domain_context()
host = Primary.build_initial_model(ctx)
physical = median(host[4][ctx.param_mask]) / median(host[1][ctx.param_mask])
const CASES = Dict(
    "unscaled" => (poles=:host, sigma_scale=1.0, lambda_sigma=1e4),
    "scaled" => (poles=:host, sigma_scale=physical, lambda_sigma=1e4),
    # Match the scaled zero-smoothness case except for a quadratic penalty
    # on conductivity departures from the host. Use the same two nonzero
    # weights as the scaling comparison and the upper smoothness control.
    "scaled_damp1e4" => (poles=:host, sigma_scale=physical, lambda_sigma=0.0, damping=1e4),
    "scaled_damp1e6" => (poles=:host, sigma_scale=physical, lambda_sigma=0.0, damping=1e6),
    "scaled_lambda0" => (poles=:host, sigma_scale=physical, lambda_sigma=0.0),
    "scaled_lambda1e2" => (poles=:host, sigma_scale=physical, lambda_sigma=1e2),
    "scaled_lambda1e6" => (poles=:host, sigma_scale=physical, lambda_sigma=1e6),
    "true_poles" => (poles=:true, sigma_scale=physical, lambda_sigma=1e4),
    "true_poles_lambda0" => (poles=:true, sigma_scale=physical, lambda_sigma=0.0),
    "true_model_sigma" => (poles=:true, sigma_scale=physical, lambda_sigma=0.0, eps=:true),
    "image_eps_sigma" => (poles=:true, sigma_scale=physical, lambda_sigma=0.0, eps=:image, image="true_poles_lambda0"))
case = first(ARGS)
c = CASES[case]
damping = get(c, :damping, 0.0)
iterations = length(ARGS) > 1 ? parse(Int, ARGS[2]) : MAX_ITER
label = length(ARGS) > 1 ? "$(case)_$(iterations)" : case
poles = c.poles === :host ? (host[2], host[3]) : (ctx.deps_true, ctx.tau_true)
"The host model with the window cells of the eps_inf image in the maps table of the joint run `name`."
function eps_image(name)
    path = joinpath(DATA, "joint_runs", "joint_$(name)_maps.csv")
    lines = filter(l -> !startswith(l, '#') && !isempty(strip(l)), readlines(path))
    header = split(first(lines), ',')
    column(key) = only(findall(==(key), header))
    ci, cj, ce = column("i"), column("j"), column("eps_est")
    image, seen = copy(host[1]), falses(size(host[1]))
    for line in lines[2:end]
        f = split(line, ',')
        i, j = parse(Int, f[ci]), parse(Int, f[cj])
        ctx.param_mask[i, j] && !seen[i, j] || error("$path: cell ($i, $j) lies outside the window or repeats")
        seen[i, j] = true
        image[i, j] = parse(Float64, f[ce])
    end
    seen == ctx.param_mask || error("$path does not cover the window")
    return image
end
fixed = get(c, :eps, :host)
fixed_eps = fixed in (:true, :image)
eps_start = fixed === :true ? ctx.eps_inf_true : fixed === :image ? eps_image(c.image) : host[1]
param_type = fixed_eps ? :sigma : :both
target = ctx.param_mask .& (ctx.eps_inf_true .!= host[1])
around = ctx.param_mask .& .!target
contrast(m, bg) = mean((m .- bg)[target]) - mean((m .- bg)[around])
# The image is the one of the run: it gives, to the last bit, the eps_inf contrast of the run's table.
if fixed === :image
    lines = filter(l -> !startswith(l, '#') && !isempty(strip(l)), readlines(joinpath(DATA, "joint_runs", "joint_$(c.image).csv")))
    reported = parse(Float64, split(lines[2], ',')[only(findall(==("est_eps_contrast"), split(lines[1], ',')))])
    contrast(eps_start, host[1]) == reported || error("the image of $(c.image) does not give the eps_inf contrast of its table")
end
trace = NamedTuple[]
include("joint_record.jl")
record = joint_recorder(trace, ctx.param_mask, target, eps_start, host[1], host[4], fixed_eps)
r = run_fwi_multisource(ctx.configs, ctx.obs_datas_clean, ctx.src_waveforms,
    eps_start, poles..., host[4], ctx.param_mask; max_iter=iterations, param_type,
    gradient_backend=:checkpointed, lambda=1.0, lambda_sigma=c.lambda_sigma, eps_scale=1.0,
    lambda_damp_sigma=damping,
    sigma_scale=c.sigma_scale, verbose=false, callback=record)
row = (; case, assumed_poles=c.poles, sigma_scale=c.sigma_scale, lambda_sigma=c.lambda_sigma,
         lambda_damp_sigma=damping, final_sigma_penalty=last(r.loss_reg_sigma_history),
         iterations=r.n_iter, data_reduction_pct=reduction_pct(r.loss_data_history),
         true_sigma_contrast=contrast(ctx.sigma_true, host[4]),
         est_sigma_contrast=contrast(r.sigma_est, host[4]),
         est_sigma_target_mean=mean(r.sigma_est[target]),
         true_eps_contrast=contrast(ctx.eps_inf_true, host[1]),
         est_eps_contrast=contrast(r.eps_inf_est, host[1]),
         eps_rmse=sqrt(mean(abs2, (r.eps_inf_est .- ctx.eps_inf_true)[ctx.param_mask])),
         sigma_rmse=sqrt(mean(abs2, (r.sigma_est .- ctx.sigma_true)[ctx.param_mask])))
note = fixed === :image ? "; eps_inf fixed at the image of joint_$(c.image)" : ""
write_rows(joinpath(DATA, "joint_runs", "joint_$(label).csv"), [row];
           comment=provenance() * "; sigma_scale and the conductivity columns (sigma) in S/m" * note)
write_rows(joinpath(DATA, "joint_runs", "joint_$(label)_trace.csv"), trace; comment=provenance() * "; sigma_contrast in S/m")
write_rows(joinpath(DATA, "joint_runs", "joint_$(label)_maps.csv"),
    [(; i, j, x_m=cell_x(ctx, i), depth_m=cell_depth(ctx, j), eps_true=ctx.eps_inf_true[i, j],
        eps_est=r.eps_inf_est[i, j], sigma_true=ctx.sigma_true[i, j], sigma_est=r.sigma_est[i, j])
     for j in ctx.inv_y_lo:ctx.inv_y_hi for i in ctx.inv_x_lo:ctx.inv_x_hi]; comment=provenance() * "; sigma_true and sigma_est in S/m")
println(row)
