# Five-source, 5 mm layered-soil survey used by the primary inversion.
using GPRADFWI

function build_full_domain_context()
    domain_x = 1.0
    domain_y = 0.85
    grid_dx = 0.005
    fc_gpr = 500e6

    nx = round(Int, domain_x / grid_dx)
    ny = round(Int, domain_y / grid_dx)
    npml = 10

    rx_y = npml + 10
    rx_x_list = collect((npml + 3):4:(nx - npml - 3))

    src_x_list = [30, 65, 100, 135, 170]
    nsrc = length(src_x_list)

    configs = FDTDConfig[]
    src_waveforms = Vector{Float64}[]
    for sx in src_x_list
        cfg = create_config(
            nx=nx, ny=ny, dx=grid_dx, fc=fc_gpr, npml=npml,
            src_ix=sx, src_iy=rx_y,
            rx_iy=rx_y, rx_ix_list=rx_x_list,
        )
        push!(configs, cfg)
        push!(src_waveforms, create_source(cfg))
    end

    eps_inf_true = ones(nx, ny)
    deps_true = zeros(nx, ny)
    tau_true = zeros(nx, ny)
    sigma_true = zeros(nx, ny)

    surface_j = npml + 15
    layer1_top = surface_j
    layer1_bot = surface_j + round(Int, 0.6 / grid_dx)

    for j in layer1_top:min(layer1_bot, ny), i in 1:nx
        eps_inf_true[i, j] = 4.0
        deps_true[i, j] = 4.0
        tau_true[i, j] = 0.3e-9
        sigma_true[i, j] = 0.005
    end

    layer2_top = layer1_bot + 1
    for j in layer2_top:ny, i in 1:nx
        eps_inf_true[i, j] = 6.0
        deps_true[i, j] = 12.0
        tau_true[i, j] = 1.0e-9
        sigma_true[i, j] = 0.02
    end

    pipe_cx = nx ÷ 2
    pipe_cy = surface_j + round(Int, 0.4 / grid_dx)
    pipe_r = round(Int, 0.05 / grid_dx)

    for j in 1:ny, i in 1:nx
        if (i - pipe_cx)^2 + (j - pipe_cy)^2 <= pipe_r^2
            eps_inf_true[i, j] = 15.0
            deps_true[i, j] = 10.0
            tau_true[i, j] = 0.5e-9
            sigma_true[i, j] = 0.001
        end
    end

    inv_x_lo = pipe_cx - 25
    inv_x_hi = pipe_cx + 25
    inv_y_lo = pipe_cy - 20
    inv_y_hi = pipe_cy + 20

    param_mask = falses(nx, ny)
    for j in inv_y_lo:inv_y_hi, i in inv_x_lo:inv_x_hi
        param_mask[i, j] = true
    end

    obs_datas_clean = Matrix{Float64}[]
    for k in 1:nsrc
        od = run_forward!(configs[k], eps_inf_true, deps_true, tau_true, sigma_true, src_waveforms[k])
        push!(obs_datas_clean, od)
    end

    return (
        nx=nx,
        ny=ny,
        grid_dx=grid_dx,
        configs=configs,
        src_waveforms=src_waveforms,
        eps_inf_true=eps_inf_true,
        deps_true=deps_true,
        tau_true=tau_true,
        sigma_true=sigma_true,
        surface_j=surface_j,
        layer1_top=layer1_top,
        layer1_bot=layer1_bot,
        layer2_top=layer2_top,
        pipe_cx=pipe_cx,
        inv_x_lo=inv_x_lo,
        inv_x_hi=inv_x_hi,
        inv_y_lo=inv_y_lo,
        inv_y_hi=inv_y_hi,
        param_mask=param_mask,
        n_params=count(param_mask),
        obs_datas_clean=obs_datas_clean,
    )
end

function build_initial_model(ctx)
    nx, ny = ctx.nx, ctx.ny

    eps_inf = ones(nx, ny)
    deps = zeros(nx, ny)
    tau = zeros(nx, ny)
    sigma = zeros(nx, ny)

    for j in ctx.layer1_top:min(ctx.layer1_bot, ny), i in 1:nx
        eps_inf[i, j] = 4.0
        deps[i, j] = 4.0
        tau[i, j] = 0.3e-9
        sigma[i, j] = 0.005
    end
    for j in ctx.layer2_top:ny, i in 1:nx
        eps_inf[i, j] = 6.0
        deps[i, j] = 12.0
        tau[i, j] = 1.0e-9
        sigma[i, j] = 0.02
    end

    return eps_inf, deps, tau, sigma
end
