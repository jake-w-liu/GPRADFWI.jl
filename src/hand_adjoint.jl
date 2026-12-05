# hand_adjoint.jl -- Explicit reverse for the production Debye+CPML update.

"""
Store-all time-boundary states for the matched hand-adjoint forward solve.

Index `n + 1` contains the state after time step `n`; index 1 is the zero
initial state. CPML arrays retain the compact strip layout used by `CPMLData`.
"""
struct HandAdjointTape
    Ez::Array{Float64,3}
    Hx::Array{Float64,3}
    Hy::Array{Float64,3}
    Pz::Array{Float64,3}
    psi_ezx_x1::Array{Float64,3}
    psi_ezx_x2::Array{Float64,3}
    psi_hyx_x1::Array{Float64,3}
    psi_hyx_x2::Array{Float64,3}
    psi_ezy_y1::Array{Float64,3}
    psi_ezy_y2::Array{Float64,3}
    psi_hxy_y1::Array{Float64,3}
    psi_hxy_y2::Array{Float64,3}
end

function HandAdjointTape(config::FDTDConfig)
    _validate_config(config)
    nx, ny, nt = config.nx, config.ny, config.nt
    p = config.cpml.npml
    ns = Base.checked_add(nt, 1)
    return HandAdjointTape(
        zeros(nx, ny, ns), zeros(nx, ny, ns),
        zeros(nx, ny, ns), zeros(nx, ny, ns),
        zeros(p, ny, ns), zeros(p, ny, ns),
        zeros(p, ny, ns), zeros(p, ny, ns),
        zeros(nx, p, ns), zeros(nx, p, ns),
        zeros(nx, p, ns), zeros(nx, p, ns),
    )
end

function _wave_state_bytes(config::FDTDConfig, npoles::Int=1)
    nx, ny, p = config.nx, config.ny, config.cpml.npml
    bulk = Base.checked_mul(Base.checked_add(3, npoles), Base.checked_mul(nx, ny))
    strips = Base.checked_mul(4, Base.checked_add(Base.checked_mul(p, nx), Base.checked_mul(p, ny)))
    return Base.checked_mul(sizeof(Float64), Base.checked_add(bulk, strips))
end

"""
    hand_adjoint_store_all_bytes(config)

Payload bytes used by the twelve Float64 state histories in `HandAdjointTape`.
This excludes Julia array headers, receiver data, coefficients, and reverse
scratch arrays.
"""
function hand_adjoint_store_all_bytes(config::FDTDConfig)
    _validate_config(config)
    return Base.checked_mul(Base.checked_add(config.nt, 1), _wave_state_bytes(config))
end

"""
    run_forward_hand_tape(config, eps_inf, deps, tau, sigma, src_waveform)

Run an independent single-pole Debye TM update and retain all time-boundary
states for diagnostics and comparisons with the production step. The
right/top H-side CPML strips start at `n - npml`, whereas right/top E-side
strips start at `n - npml + 1`, as required by Yee staggering.

The soft source updates both Ez and Debye polarization so that
`P_new = c1 * P_old + c2 * E_new` remains true at the source cell.
"""
function run_forward_hand_tape(config::FDTDConfig,
                               eps_inf::Matrix{Float64},
                               deps::Matrix{Float64},
                               tau::Matrix{Float64},
                               sigma::Matrix{Float64},
                               src_waveform::Vector{Float64})
    nx, ny, nt = config.nx, config.ny, config.nt
    dx, dy, dt = config.dx, config.dy, config.dt
    p = config.cpml.npml
    si, sj = config.source.ix, config.source.iy

    _validate_forward_inputs(config, eps_inf, deps, tau, sigma, src_waveform)

    dc = _forward_coefficients(config, eps_inf, deps, tau, sigma)
    cpml = init_cpml(config)
    tape = HandAdjointTape(config)
    rec = zeros(nt, length(config.rx_ix))
    ax = dt / (mu0 * dx)
    ay = dt / (mu0 * dy)
    source_scale = 1.0 / (dx * dy)

    @inbounds for n in 1:nt
        n1 = n + 1

        # Carry the complete state. Updated entries below overwrite the copy.
        for j in 1:ny, i in 1:nx
            tape.Ez[i, j, n1] = tape.Ez[i, j, n]
            tape.Hx[i, j, n1] = tape.Hx[i, j, n]
            tape.Hy[i, j, n1] = tape.Hy[i, j, n]
            tape.Pz[i, j, n1] = tape.Pz[i, j, n]
        end
        for j in 1:ny, q in 1:p
            tape.psi_ezx_x1[q, j, n1] = tape.psi_ezx_x1[q, j, n]
            tape.psi_ezx_x2[q, j, n1] = tape.psi_ezx_x2[q, j, n]
            tape.psi_hyx_x1[q, j, n1] = tape.psi_hyx_x1[q, j, n]
            tape.psi_hyx_x2[q, j, n1] = tape.psi_hyx_x2[q, j, n]
        end
        for q in 1:p, i in 1:nx
            tape.psi_ezy_y1[i, q, n1] = tape.psi_ezy_y1[i, q, n]
            tape.psi_ezy_y2[i, q, n1] = tape.psi_ezy_y2[i, q, n]
            tape.psi_hxy_y1[i, q, n1] = tape.psi_hxy_y1[i, q, n]
            tape.psi_hxy_y2[i, q, n1] = tape.psi_hxy_y2[i, q, n]
        end

        # Hx: bottom and top CPML operate on y-directed E differences.
        for j in 1:ny-1, i in 1:nx
            dE = tape.Ez[i, j + 1, n] - tape.Ez[i, j, n]
            h = tape.Hx[i, j, n] - ay * dE / cpml.kappa_hy[j]
            if j <= p
                qnew = cpml.bh_y[j] * tape.psi_hxy_y1[i, j, n] + cpml.ch_y[j] * dE
                tape.psi_hxy_y1[i, j, n1] = qnew
                h -= ay * qnew
            end
            jj = j - (ny - p) + 1
            if 1 <= jj <= p
                qnew = cpml.bh_y[j] * tape.psi_hxy_y2[i, jj, n] + cpml.ch_y[j] * dE
                tape.psi_hxy_y2[i, jj, n1] = qnew
                h -= ay * qnew
            end
            tape.Hx[i, j, n1] = h
        end

        # Hy: left and right CPML operate on x-directed E differences.
        for j in 1:ny, i in 1:nx-1
            dE = tape.Ez[i + 1, j, n] - tape.Ez[i, j, n]
            h = tape.Hy[i, j, n] + ax * dE / cpml.kappa_hx[i]
            if i <= p
                qnew = cpml.bh_x[i] * tape.psi_hyx_x1[i, j, n] + cpml.ch_x[i] * dE
                tape.psi_hyx_x1[i, j, n1] = qnew
                h += ax * qnew
            end
            ii = i - (nx - p) + 1
            if 1 <= ii <= p
                qnew = cpml.bh_x[i] * tape.psi_hyx_x2[ii, j, n] + cpml.ch_x[i] * dE
                tape.psi_hyx_x2[ii, j, n1] = qnew
                h += ax * qnew
            end
            tape.Hy[i, j, n1] = h
        end

        # E-side CPML, combined E update, and Debye ADE.
        for j in 2:ny-1, i in 2:nx-1
            dHy = tape.Hy[i, j, n1] - tape.Hy[i - 1, j, n1]
            dHx = tape.Hx[i, j, n1] - tape.Hx[i, j - 1, n1]
            curl_h = dHy / (cpml.kappa_ex[i] * dx) -
                     dHx / (cpml.kappa_ey[j] * dy)
            curl_cpml = 0.0

            if i <= p
                qnew = cpml.be_x[i] * tape.psi_ezx_x1[i, j, n] + cpml.ce_x[i] * dHy
                tape.psi_ezx_x1[i, j, n1] = qnew
                curl_cpml += qnew / dx
            end
            ii = i - (nx - p)
            if 1 <= ii <= p
                qnew = cpml.be_x[i] * tape.psi_ezx_x2[ii, j, n] + cpml.ce_x[i] * dHy
                tape.psi_ezx_x2[ii, j, n1] = qnew
                curl_cpml += qnew / dx
            end
            if j <= p
                qnew = cpml.be_y[j] * tape.psi_ezy_y1[i, j, n] + cpml.ce_y[j] * dHx
                tape.psi_ezy_y1[i, j, n1] = qnew
                curl_cpml -= qnew / dy
            end
            jj = j - (ny - p)
            if 1 <= jj <= p
                qnew = cpml.be_y[j] * tape.psi_ezy_y2[i, jj, n] + cpml.ce_y[j] * dHx
                tape.psi_ezy_y2[i, jj, n1] = qnew
                curl_cpml -= qnew / dy
            end

            eold = tape.Ez[i, j, n]
            pold = tape.Pz[i, j, n]
            enew = dc.ca[i, j] * eold + dc.cb[i, j] * (curl_h + curl_cpml) +
                   dc.cp[i, j] * pold
            tape.Ez[i, j, n1] = enew
            tape.Pz[i, j, n1] = dc.c1[i, j] * pold + dc.c2[i, j] * enew
        end

        delta_e = dc.cb[si, sj] * src_waveform[n] * source_scale
        tape.Ez[si, sj, n1] += delta_e
        tape.Pz[si, sj, n1] += dc.c2[si, sj] * delta_e

        for r in eachindex(config.rx_ix)
            rec[n, r] = tape.Ez[config.rx_ix[r], config.rx_iy[r], n1]
        end
    end

    return _checked_wavefield(rec), tape
end

# At fixed incoming fields the discrete Ampère equation gives
# D*dEnew/dε∞ = ε₀*(Eold-Enew), D*dEnew/dσ = -dt/2*(Eold+Enew),
# with D=dt/cb. Enew includes the soft source. Neither derivative needs
# a history of the magnetic fields, polarizations, or CPML memories.
function _hand_forward_traces(config, dc, source, cells)
    state, profiles = _wave_workspace(config)
    traces = Matrix{Float64}(undef, length(cells), config.nt + 1)
    fill!(view(traces, :, 1), 0.0)
    synthetic = Matrix{Float64}(undef, config.nt, length(config.rx_ix))
    @inbounds for n in 1:config.nt
        _wave_step!(state, dc, profiles, config, source[n])
        for k in eachindex(cells)
            traces[k, n + 1] = state.Ez[cells[k]]
        end
        for r in eachindex(config.rx_ix)
            synthetic[n, r] = state.Ez[config.rx_ix[r], config.rx_iy[r]]
        end
    end
    return _checked_wavefield(synthetic), traces
end

# Transpose the constitutive, curl, and CPML updates in place. Each CPML
# recurrence is local, and the identity term in Hnew carries its own adjoint.
function _hand_reverse_step!(a, dc, cpml, config, inverse_spacings)
    nx, ny, p = config.nx, config.ny, config.cpml.npml
    idx, idy, ex, ey, hx, hy = inverse_spacings
    ax = config.dt / (mu0 * config.dx)
    ay = config.dt / (mu0 * config.dy)
    @inbounds for j in ny-1:-1:2, i in nx-1:-1:2
        lp = a.Pz[i, j]
        le = a.Ez[i, j] + dc.c2[i, j] * lp
        a.Ez[i, j] = dc.ca[i, j] * le
        a.Pz[i, j] = dc.c1[i, j] * lp + dc.cp[i, j] * le
        lc = dc.cb[i, j] * le
        dHy = lc * ex[i]
        dHx = -lc * ey[j]

        jj = j - (ny - p)
        if jj >= 1
            lq = a.psi_ezy_y2[i, jj] - lc * idy
            a.psi_ezy_y2[i, jj] = cpml.be_y[j] * lq
            dHx += cpml.ce_y[j] * lq
        end
        if j <= p
            lq = a.psi_ezy_y1[i, j] - lc * idy
            a.psi_ezy_y1[i, j] = cpml.be_y[j] * lq
            dHx += cpml.ce_y[j] * lq
        end
        ii = i - (nx - p)
        if ii >= 1
            lq = a.psi_ezx_x2[ii, j] + lc * idx
            a.psi_ezx_x2[ii, j] = cpml.be_x[i] * lq
            dHy += cpml.ce_x[i] * lq
        end
        if i <= p
            lq = a.psi_ezx_x1[i, j] + lc * idx
            a.psi_ezx_x1[i, j] = cpml.be_x[i] * lq
            dHy += cpml.ce_x[i] * lq
        end
        a.Hy[i, j] += dHy
        a.Hy[i - 1, j] -= dHy
        a.Hx[i, j] += dHx
        a.Hx[i, j - 1] -= dHx
    end

    @inbounds for j in ny:-1:1, i in nx-1:-1:1
        lam = a.Hy[i, j]
        dE = hx[i] * lam
        ii = i - (nx - p) + 1
        if ii >= 1
            lq = a.psi_hyx_x2[ii, j] + ax * lam
            a.psi_hyx_x2[ii, j] = cpml.bh_x[i] * lq
            dE += cpml.ch_x[i] * lq
        end
        if i <= p
            lq = a.psi_hyx_x1[i, j] + ax * lam
            a.psi_hyx_x1[i, j] = cpml.bh_x[i] * lq
            dE += cpml.ch_x[i] * lq
        end
        a.Ez[i + 1, j] += dE
        a.Ez[i, j] -= dE
    end

    @inbounds for j in ny-1:-1:1, i in nx:-1:1
        lam = a.Hx[i, j]
        dE = -hy[j] * lam
        jj = j - (ny - p) + 1
        if jj >= 1
            lq = a.psi_hxy_y2[i, jj] - ay * lam
            a.psi_hxy_y2[i, jj] = cpml.bh_y[j] * lq
            dE += cpml.ch_y[j] * lq
        end
        if j <= p
            lq = a.psi_hxy_y1[i, j] - ay * lam
            a.psi_hxy_y1[i, j] = cpml.bh_y[j] * lq
            dE += cpml.ch_y[j] * lq
        end
        a.Ez[i, j + 1] += dE
        a.Ez[i, j] -= dE
    end
end

function _hand_pullback(config, dc, residual, traces, cells, param_type)
    adjoint, cp = _wave_workspace(config)
    ax = config.dt / (mu0 * config.dx)
    ay = config.dt / (mu0 * config.dy)
    inverse_spacings = (inv(config.dx), inv(config.dy),
                        1.0 ./ (config.dx .* cp.kappa_ex), 1.0 ./ (config.dy .* cp.kappa_ey),
                        ax ./ cp.kappa_hx, ay ./ cp.kappa_hy)
    stride = _parameter_stride(param_type)
    gradient = zeros(stride, length(cells))
    eps_scale = eps0 / config.dt
    @inbounds for n in config.nt:-1:1
        for r in eachindex(config.rx_ix)
            adjoint.Ez[config.rx_ix[r], config.rx_iy[r]] += residual[n, r]
        end
        for k in eachindex(cells)
            i = cells[k]
            Eold, Enew = traces[k, n], traces[k, n + 1]
            weight = (adjoint.Ez[i] + dc.c2[i] * adjoint.Pz[i]) * dc.cb[i]
            if param_type !== :sigma
                gradient[1, k] += weight * eps_scale * (Eold - Enew)
            end
            if param_type !== :eps_inf
                gradient[stride, k] -= 0.5 * weight * (Eold + Enew)
            end
        end
        _hand_reverse_step!(adjoint, dc, cp, config, inverse_spacings)
    end
    return _checked_material_gradient(gradient)
end

"""
    hand_adjoint_gradient([params_flat,] config, obs, wave, eps_inf, deps, tau,
                          sigma, mask, param_type=:eps_inf; diagnostics=false, return_value=false)

Differentiate the single-pole Debye–CPML least-squares objective by explicitly
transposing the discrete time step. The gradient follows `forward_misfit` packing
for `:eps_inf`, `:sigma`, or interleaved `:both`. The default forward trajectory
stores one electric-field value per selected cell per time boundary.

`return_value=true` returns `(misfit, gradient)` as a named tuple from the same
forward solve. With `diagnostics=true` the result also includes the synthetic
data, a complete forward tape and the full gradient map (one map per parameter
for a joint gradient). This option allocates the full state history.
"""
function hand_adjoint_gradient(config::FDTDConfig, obs::Matrix{Float64},
                               wave::Vector{Float64}, eps_inf::Matrix{Float64},
                               deps::Matrix{Float64}, tau::Matrix{Float64},
                               sigma::Matrix{Float64}, mask::AbstractMatrix{Bool},
                               param_type::Symbol=:eps_inf;
                               diagnostics::Bool=false, return_value::Bool=false)
    _validate_forward_inputs(config, eps_inf, deps, tau, sigma, wave)
    _validate_param_mask(mask, config)
    stride = _parameter_stride(param_type)
    size(obs) == (config.nt, length(config.rx_ix)) ||
        throw(DimensionMismatch("observed data must match the time steps and receivers"))
    all(isfinite, obs) || throw(ArgumentError("observed data must be finite"))
    dc = _forward_coefficients(config, eps_inf, deps, tau, sigma)
    selected = findall(vec(mask))
    if diagnostics
        synthetic, tape = run_forward_hand_tape(config, eps_inf, deps, tau, sigma, wave)
        traces = reshape(tape.Ez, :, config.nt + 1)
        gradient = _hand_pullback(config, dc, synthetic .- obs, traces, axes(traces, 1), param_type)
        field(k) = reshape(gradient[k, :], config.nx, config.ny)
        gradient_map = stride == 1 ? field(1) : (eps_inf=field(1), sigma=field(2))
        diagnostics_result = (; gradient=vec(gradient[:, selected]), gradient_map,
                                synthetic, tape, store_all_bytes=hand_adjoint_store_all_bytes(config))
        return return_value ? (; diagnostics_result..., misfit=_checked_waveform_loss(compute_misfit(synthetic, obs))) :
                              diagnostics_result
    end
    synthetic, traces = _hand_forward_traces(config, dc, wave, selected)
    misfit = return_value ? _checked_waveform_loss(compute_misfit(synthetic, obs)) : 0.0
    synthetic .-= obs
    gradient = vec(_hand_pullback(config, dc, synthetic, traces, selected, param_type))
    return return_value ? (; misfit, gradient) : gradient
end

function hand_adjoint_gradient(params_flat::Vector{Float64}, config::FDTDConfig,
                               obs::Matrix{Float64}, wave::Vector{Float64},
                               eps_inf_bg::Matrix{Float64}, deps::Matrix{Float64},
                               tau::Matrix{Float64}, sigma_bg::Matrix{Float64},
                               mask::AbstractMatrix{Bool}, param_type::Symbol=:eps_inf; kwargs...)
    _validate_objective_inputs(params_flat, config, obs, wave, eps_inf_bg, deps, tau,
                               sigma_bg, mask, param_type)
    eps_inf, sigma = _unpack_material_maps(params_flat, eps_inf_bg, sigma_bg, mask, param_type)
    return hand_adjoint_gradient(config, obs, wave, eps_inf, deps, tau, sigma,
                                 mask, param_type; kwargs...)
end
