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
    _validate_forward_inputs(config, eps_inf, deps, tau, sigma, src_waveform)

    dc = _forward_coefficients(config, eps_inf, deps, tau, sigma)
    cpml = init_cpml(config)
    tape = HandAdjointTape(config)
    return _field_mode_2d(_hand_tape_traces!, config.dt, config, dc, cpml, tape, src_waveform)
end

function _hand_tape_traces!(config, dc, cpml, tape, src_waveform)
    nx, ny, nt = config.nx, config.ny, config.nt
    dx, dy, dt = config.dx, config.dy, config.dt
    p = config.cpml.npml
    si, sj = config.source.ix, config.source.iy
    rec = zeros(nt, length(config.rx_ix))
    ax = dt / (mu0 * dx)
    ay = dt / (mu0 * dy)

    @inbounds for n in 1:nt
        n1 = n + 1

        # The staggered ranges stay fixed. Each live entry is written below.
        # Unused edges and strip padding retain the tape's initial zeros.

        # Hx: bottom and top CPML operate on y-directed E differences.
        for j in 1:ny-1, i in 1:nx
            dE = tape.Ez[i, j + 1, n] - tape.Ez[i, j, n]
            h = tape.Hx[i, j, n] - (ay / cpml.kappa_hy[j]) * dE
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
            h = tape.Hy[i, j, n] + (ax / cpml.kappa_hx[i]) * dE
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
            curl_h = dHy * inv(cpml.kappa_ex[i] * dx) -
                     dHx * inv(cpml.kappa_ey[j] * dy)
            curl_cpml = 0.0

            if i <= p
                qnew = cpml.be_x[i] * tape.psi_ezx_x1[i, j, n] + cpml.ce_x[i] * dHy
                tape.psi_ezx_x1[i, j, n1] = qnew
                curl_cpml += qnew * inv(dx)
            end
            ii = i - (nx - p)
            if 1 <= ii <= p
                qnew = cpml.be_x[i] * tape.psi_ezx_x2[ii, j, n] + cpml.ce_x[i] * dHy
                tape.psi_ezx_x2[ii, j, n1] = qnew
                curl_cpml += qnew * inv(dx)
            end
            if j <= p
                qnew = cpml.be_y[j] * tape.psi_ezy_y1[i, j, n] + cpml.ce_y[j] * dHx
                tape.psi_ezy_y1[i, j, n1] = qnew
                curl_cpml -= qnew * inv(dy)
            end
            jj = j - (ny - p)
            if 1 <= jj <= p
                qnew = cpml.be_y[j] * tape.psi_ezy_y2[i, jj, n] + cpml.ce_y[j] * dHx
                tape.psi_ezy_y2[i, jj, n1] = qnew
                curl_cpml -= qnew * inv(dy)
            end

            eold = tape.Ez[i, j, n]
            pold = tape.Pz[i, j, n]
            enew = dc.ca[i, j] * eold + dc.cb[i, j] * (curl_h + curl_cpml) +
                   dc.cp[i, j] * pold
            tape.Ez[i, j, n1] = enew
            tape.Pz[i, j, n1] = dc.c1[i, j] * pold + dc.c2[i, j] * enew
        end

        delta_e = _source_increment(dc.cb[si, sj], src_waveform[n], (dx,dy))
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
#
# The selected cells are kept as runs of consecutive cells of one grid row
# (fixed second index), so that the trajectory and the gradient sums use
# contiguous memory. Column `r` of the returned matrix holds the first trace
# row, the first cell (as a linear index) and the length of run `r`. The trace
# rows follow the order of `findall(vec(mask))`.
function _hand_cell_runs(mask::AbstractMatrix{Bool})
    nx = size(mask, 1)
    runs = Int[]
    ncells = 0
    for j in axes(mask, 2)
        previous = -1
        for i in axes(mask, 1)
            mask[i, j] || continue
            ncells += 1
            if i == previous + 1
                runs[end] += 1
            else
                push!(runs, ncells, (j - 1) * nx + i, 1)
            end
            previous = i
        end
    end
    return reshape(runs, 3, :), ncells
end

# The workspace argument is evaluated in the caller's mode, as in run_forward!.
function _hand_forward_traces(config, dc, source, runs, ncells, workspace=_wave_workspace(config);
                              traces=Matrix{Float64}(undef, ncells, config.nt + 1))
    return _field_mode_2d(_hand_forward_traces!, config.dt, config, dc, source, runs, workspace, traces)
end

function _hand_forward_traces!(config, dc, source, runs, workspace, traces)
    state, profiles = workspace
    fill!(view(traces, :, 1), 0.0)
    synthetic = Matrix{Float64}(undef, config.nt, length(config.rx_ix))
    Ez = state.Ez
    @inbounds for n in 1:config.nt
        _count_point(_POINT_HAND_TRACE_2D, 1, 0)
        _wave_step!(state, dc, profiles, config, source[n], dc, _ROWS)
        for r in axes(runs, 2)
            row, cell = runs[1, r], runs[2, r]
            @_primal_simd for s in 0:runs[3, r]-1
                traces[row + s, n + 1] = Ez[cell + s]
            end
        end
        for r in eachindex(config.rx_ix)
            synthetic[n, r] = Ez[config.rx_ix[r], config.rx_iy[r]]
        end
        _count_point(_POINT_HAND_TRACE_2D, 1, 1)
    end
    return _checked_wavefield(synthetic), traces, state, profiles
end

# ── Reverse sweep ──────────────────────────────────────────────────────
#
# One reverse step transposes one forward step. With λ the adjoint of the
# state after step n, the transposed electric update is local to a cell,
#     le = λE + c2 λP,   λE ← ca le,   λP ← c1 λP + cp le,   W = cb le,
# and W, the adjoint of the discrete curl, is all that the magnetic adjoints
# and the material gradient need. The transposed curl and the transposed
# magnetic update are written in gather form. Every loop writes its arrays at
# (i, j) only and reads neighbours of other arrays:
#     λHy[i,j] ← λHy[i,j] - G[i+1,j] + G[i,j],   G =  W/(κx dx) + ce_x Qx,
#     λHx[i,j] ← λHx[i,j] - F[i,j+1] + F[i,j],   F = -W/(κy dy) + ce_y Qy,
#     λE[i,j]  ← ca le - Dy[i,j] + Dy[i-1,j] - Dx[i,j] + Dx[i,j-1],
#     Dy = ax λHy/κx + ch_x Rx,   Dx = -ay λHx/κy + ch_y Ry.
# The last line is the transposed magnetic update of step n. It is evaluated
# at the start of step n-1, fused with the local electric transpose, so that a
# step is one pass over the electric rows and one over the magnetic rows.
#
# Q and R are the adjoints of the CPML memories before their multiplication
# by the decay factor: Q = λψ_E ± W/dx and R = λψ_H ± a λH, with λψ ← b Q.
# The transposed recurrences Q ← be Q ± W/dx and R ← bh R ± a λH then have the
# shape of the forward ones, and a gather needs only current values.
#
# Each strip has one line of padding: line p+1 of a low strip and line 1 of a
# high strip belong to the first cell outside the layer, where the CPML
# coefficients vanish and κ = 1. A loop over a strip can then include the cell
# at its inner edge, whose two neighbours lie on either side of the edge. The
# terms this adds are exact zeros. Outer electric nodes keep W = 0 and Q = 0,
# which removes the absent neighbour of the outermost magnetic cells the same
# way. Low strips index a cell by its own index. A high strip along an axis
# with n nodes stores magnetic cell c at line c-(n-p-2) and electric cell c at
# line c-(n-p-1).
#
# The bulk arrays of `state` become the adjoint fields. The region sweep keeps
# two rows of W (see `_hand_reverse_rows!`), the cell-by-cell sweep all of it.
function _hand_reverse_workspace(config, state, regions)
    nx, ny, p = config.nx, config.ny, config.cpml.npml
    foreach(a -> fill!(a, 0.0), (state.Ez, state.Pz, state.Hx, state.Hy))
    return (; aE=state.Ez, aP=state.Pz, aHx=state.Hx, aHy=state.Hy, W=zeros(nx, regions ? 2 : ny),
              qx1=zeros(p + 1, ny), qx2=zeros(p + 1, ny), rx1=zeros(p + 1, ny), rx2=zeros(p + 1, ny),
              qy1=zeros(nx, p + 1), qy2=zeros(nx, p + 1), ry1=zeros(nx, p + 1), ry2=zeros(nx, p + 1))
end

function _hand_reverse_coefficients(config, cp)
    ax = config.dt / (mu0 * config.dx)
    ay = config.dt / (mu0 * config.dy)
    return (; idx=inv(config.dx), idy=inv(config.dy), ax, ay,
              ex=1.0 ./ (config.dx .* cp.kappa_ex), ey=1.0 ./ (config.dy .* cp.kappa_ey),
              hx=ax ./ cp.kappa_hx, hy=ay ./ cp.kappa_hy,
              cp.be_x, cp.ce_x, cp.bh_x, cp.ch_x, cp.be_y, cp.ce_y, cp.bh_y, cp.ch_y)
end

# Receiver channels ordered by row, column and channel. The first channel
# of each group carries the combined residual in the reverse sweep.
function _hand_receiver_groups(config)
    order = sort!(collect(eachindex(config.rx_ix)); by=r -> (config.rx_iy[r], config.rx_ix[r], r))
    gi, gj, first_channel = Int[], Int[], Int[]
    for (q, r) in enumerate(order)
        i, j = config.rx_ix[r], config.rx_iy[r]
        if isempty(gi) || gi[end] != i || gj[end] != j
            push!(gi, i)
            push!(gj, j)
            push!(first_channel, q)
        end
    end
    push!(first_channel, length(order) + 1)
    return (; order, gi, gj, first=first_channel, saved=zeros(4, length(gi)))
end

# Electric transpose of one cell. `xs` and `ys` describe the x- and y-strip
# that holds the cell and its two magnetic neighbours along that axis, or are
# `nothing` away from the strips, which removes the CPML terms at compile time.
@inline function _adj_e_cell!(f, dc, k, i, j, jw, xs, ys)
    @inbounds begin
        lam = f.aHy[i, j]
        dyc = isnothing(xs) ? k.ax * lam : k.hx[i] * lam + k.ch_x[i] * xs.r[i - xs.ro, j]
        lam = f.aHy[i - 1, j]
        dym = isnothing(xs) ? k.ax * lam : k.hx[i - 1] * lam + k.ch_x[i - 1] * xs.r[i - 1 - xs.ro, j]
        lam = f.aHx[i, j]
        dxc = isnothing(ys) ? -k.ay * lam : -ys.hc * lam + ys.cc * ys.r[i, ys.jc]
        lam = f.aHx[i, j - 1]
        dxm = isnothing(ys) ? -k.ay * lam : -ys.hm * lam + ys.cm * ys.r[i, ys.jm]
        lp = f.aP[i, j]
        le = ((((f.aE[i, j] - dyc) + dym) - dxc) + dxm) + dc.c2[i, j] * lp
        f.aE[i, j] = dc.ca[i, j] * le
        f.aP[i, j] = dc.c1[i, j] * lp + dc.cp[i, j] * le
        lc = dc.cb[i, j] * le
        f.W[i, jw] = lc
        if !isnothing(ys)
            ys.q[i, ys.jq] = ys.be * ys.q[i, ys.jq] - lc * k.idy
        end
        if !isnothing(xs)
            xs.q[i - xs.qo, j] = k.be_x[i] * xs.q[i - xs.qo, j] + lc * k.idx
        end
    end
    return nothing
end

@inline function _adj_e_row!(f, dc, k, g, j, jw, ystrip)
    nx, p = g.nx, g.p
    ys = isnothing(ystrip) ? nothing :
         @inbounds (r=ystrip.r, jc=j - ystrip.ro, jm=j - 1 - ystrip.ro, q=ystrip.q, jq=j - ystrip.qo,
                    hc=k.hy[j], hm=k.hy[j-1], cc=k.ch_y[j], cm=k.ch_y[j-1], be=k.be_y[j])
    xlo = (r=f.rx1, ro=0, q=f.qx1, qo=0)
    xhi = (r=f.rx2, ro=nx - p - 2, q=f.qx2, qo=nx - p - 1)
    @inbounds @_primal_simd for i in 2:p+1
        _adj_e_cell!(f, dc, k, i, j, jw, xlo, ys)
    end
    @inbounds @_primal_simd for i in p+2:nx-p-1
        _adj_e_cell!(f, dc, k, i, j, jw, nothing, ys)
    end
    @inbounds @_primal_simd for i in nx-p:nx-1
        _adj_e_cell!(f, dc, k, i, j, jw, xhi, ys)
    end
    return nothing
end

# Transposed x-difference of the electric update and the memory of Hy.
@inline function _adj_hy_row!(f, k, g, j, jw)
    nx, p = g.nx, g.p
    aHy, W = f.aHy, f.W
    q, r = f.qx1, f.rx1
    @inbounds @_primal_simd for i in 1:p
        v = aHy[i, j] - (W[i+1, jw] * k.ex[i+1] + k.ce_x[i+1] * q[i+1, j])
        v += W[i, jw] * k.ex[i] + k.ce_x[i] * q[i, j]
        aHy[i, j] = v
        r[i, j] = k.bh_x[i] * r[i, j] + k.ax * v
    end
    @inbounds @_primal_simd for i in p+1:nx-p-1
        aHy[i, j] = (aHy[i, j] - W[i+1, jw] * k.idx) + W[i, jw] * k.idx
    end
    q, r = f.qx2, f.rx2
    qo, ro = nx - p - 1, nx - p - 2
    @inbounds @_primal_simd for i in nx-p:nx-1
        v = aHy[i, j] - (W[i+1, jw] * k.ex[i+1] + k.ce_x[i+1] * q[i + 1 - qo, j])
        v += W[i, jw] * k.ex[i] + k.ce_x[i] * q[i - qo, j]
        aHy[i, j] = v
        r[i - ro, j] = k.bh_x[i] * r[i - ro, j] + k.ax * v
    end
    return nothing
end

# Transposed y-difference of the electric update and the memory of Hx.
@inline function _adj_hx_row!(f, k, g, j, jw, ystrip)
    nx = g.nx
    aHx, W = f.aHx, f.W
    jn = 3 - jw
    if isnothing(ystrip)
        @inbounds @_primal_simd for i in 2:nx-1
            aHx[i, j] = (aHx[i, j] - -W[i, jn] * k.idy) + -W[i, jw] * k.idy
        end
    else
        q, r = ystrip.q, ystrip.r
        jq, jr = j - ystrip.qo, j - ystrip.ro
        eyc, eyp, cec, cep, bh = @inbounds k.ey[j], k.ey[j+1], k.ce_y[j], k.ce_y[j+1], k.bh_y[j]
        @inbounds @_primal_simd for i in 2:nx-1
            v = aHx[i, j] - (-W[i, jn] * eyp + cep * q[i, jq+1])
            v += -W[i, jw] * eyc + cec * q[i, jq]
            aHx[i, j] = v
            r[i, jr] = bh * r[i, jr] - k.ay * v
        end
    end
    return nothing
end

# One reverse step as region loops. Row j of the electric pass reads rows j
# and j-1 of the magnetic adjoints of the later step, so the magnetic rows
# follow one row behind and every row is visited once while it is in cache.
# Only rows j and j-1 of W are then live: row j is kept in column 1+(j&1) of
# a two-column buffer, and the gradient sums of a row are taken before the row
# is overwritten.
function _hand_reverse_rows!(acc, f, dc, k, g, rx, residual, n)
    nx, ny, p = g.nx, g.ny, g.p
    ylo = (r=f.ry1, ro=0, q=f.qy1, qo=0)
    yhi = (r=f.ry2, ro=ny - p - 2, q=f.qy2, qo=ny - p - 1)
    W, runs = f.W, acc.runs
    t, ngroups = 1, length(rx.gi)
    run, nruns = 1, size(runs, 2)
    @inbounds while run <= nruns && runs[2, run] <= nx
        run += 1                           # row 1: outer nodes, no weight
    end
    @inbounds for i in 1:nx
        W[i, 2] = 0.0                      # row 1 of W
    end
    @inbounds for j in 2:ny-1
        jw = 1 + (j & 1)
        receivers = t <= ngroups && rx.gj[t] == j
        receivers && _hand_save_receiver_cells!(rx, f, g, t, j)
        if j <= p + 1
            _adj_e_row!(f, dc, k, g, j, jw, ylo)
        elseif j >= ny - p
            _adj_e_row!(f, dc, k, g, j, jw, yhi)
        else
            _adj_e_row!(f, dc, k, g, j, jw, nothing)
        end
        if receivers
            t = _hand_redo_receiver_cells!(rx, f, dc, k, g, t, j, jw, residual, n)
        end
        if run <= nruns && runs[2, run] <= j * nx
            run = _hand_accumulate!(acc, W, (j - jw) * nx, run, j * nx, n)
        end
        _adj_hy_row!(f, k, g, j, jw)
        if j - 1 <= p
            _adj_hx_row!(f, k, g, j - 1, 3 - jw, ylo)
        elseif j - 1 >= ny - p
            _adj_hx_row!(f, k, g, j - 1, 3 - jw, yhi)
        else
            _adj_hx_row!(f, k, g, j - 1, 3 - jw, nothing)
        end
    end
    jw = 1 + ((ny - 1) & 1)
    @inbounds for i in 1:nx
        W[i, 3 - jw] = 0.0                 # row ny of W
    end
    if p > 0
        _adj_hx_row!(f, k, g, ny - 1, jw, yhi)
    else
        _adj_hx_row!(f, k, g, ny - 1, jw, nothing)
    end
    return nothing
end

# A receiver adds its residual to the complete λE of its cell, between the
# gather and the local transpose. The row loops run without it. The cells of a
# receiver row are therefore saved before the row and evaluated again with
# the residuals, while the magnetic adjoints that they read are unchanged.
@noinline function _hand_save_receiver_cells!(rx, f, g, t, j)
    nx, ny, p = g.nx, g.ny, g.p
    @inbounds while t <= length(rx.gi) && rx.gj[t] == j
        i = rx.gi[t]
        rx.saved[1, t] = f.aE[i, j]
        rx.saved[2, t] = f.aP[i, j]
        if i <= p + 1
            rx.saved[3, t] = f.qx1[i, j]
        elseif i >= nx - p
            rx.saved[3, t] = f.qx2[i - (nx - p - 1), j]
        end
        if j <= p + 1
            rx.saved[4, t] = f.qy1[i, j]
        elseif j >= ny - p
            rx.saved[4, t] = f.qy2[i, j - (ny - p - 1)]
        end
        t += 1
    end
    return nothing
end

@noinline function _hand_redo_receiver_cells!(rx, f, dc, k, g, t, j, jw, residual, n)
    nx, ny, p = g.nx, g.ny, g.p
    @inbounds while t <= length(rx.gi) && rx.gj[t] == j
        i = rx.gi[t]
        f.aE[i, j] = rx.saved[1, t]
        f.aP[i, j] = rx.saved[2, t]
        if i <= p + 1
            f.qx1[i, j] = rx.saved[3, t]
        elseif i >= nx - p
            f.qx2[i - (nx - p - 1), j] = rx.saved[3, t]
        end
        if j <= p + 1
            f.qy1[i, j] = rx.saved[4, t]
        elseif j >= ny - p
            f.qy2[i, j - (ny - p - 1)] = rx.saved[4, t]
        end
        _adj_e_point!(f, dc, k, g, i, j, jw, residual, n, rx.order[rx.first[t]])
        t += 1
    end
    return t
end

# The same step cell by cell, with the strip of every cell decided where it is
# used. It serves the receiver cells above and grids on which the two layers
# along an axis touch (n = 2p+1), where the cell between them has a magnetic
# neighbour in each layer.
@inline function _adj_dy(f, k, g, i, j)
    @inbounds begin
        d = k.hx[i] * f.aHy[i, j]
        if i <= g.p
            d += k.ch_x[i] * f.rx1[i, j]
        elseif i >= g.nx - g.p
            d += k.ch_x[i] * f.rx2[i - (g.nx - g.p - 2), j]
        end
    end
    return d
end

@inline function _adj_dx(f, k, g, i, j)
    @inbounds begin
        d = -k.hy[j] * f.aHx[i, j]
        if j <= g.p
            d += k.ch_y[j] * f.ry1[i, j]
        elseif j >= g.ny - g.p
            d += k.ch_y[j] * f.ry2[i, j - (g.ny - g.p - 2)]
        end
    end
    return d
end

@inline function _adj_g(f, k, g, i, j)
    @inbounds begin
        d = f.W[i, j] * k.ex[i]
        if i <= g.p
            d += k.ce_x[i] * f.qx1[i, j]
        elseif i >= g.nx - g.p + 1
            d += k.ce_x[i] * f.qx2[i - (g.nx - g.p - 1), j]
        end
    end
    return d
end

@inline function _adj_f(f, k, g, i, j)
    @inbounds begin
        d = -f.W[i, j] * k.ey[j]
        if j <= g.p
            d += k.ce_y[j] * f.qy1[i, j]
        elseif j >= g.ny - g.p + 1
            d += k.ce_y[j] * f.qy2[i, j - (g.ny - g.p - 1)]
        end
    end
    return d
end

function _adj_e_point!(f, dc, k, g, i, j, jw, residual, n, r)
    nx, ny, p = g.nx, g.ny, g.p
    @inbounds begin
        le = (((f.aE[i, j] - _adj_dy(f, k, g, i, j)) + _adj_dy(f, k, g, i - 1, j)) -
              _adj_dx(f, k, g, i, j)) + _adj_dx(f, k, g, i, j - 1)
        r == 0 || (le += residual[n, r])
        lp = f.aP[i, j]
        le += dc.c2[i, j] * lp
        f.aE[i, j] = dc.ca[i, j] * le
        f.aP[i, j] = dc.c1[i, j] * lp + dc.cp[i, j] * le
        lc = dc.cb[i, j] * le
        f.W[i, jw] = lc
        if j <= p
            f.qy1[i, j] = k.be_y[j] * f.qy1[i, j] - lc * k.idy
        elseif j >= ny - p + 1
            jj = j - (ny - p - 1)
            f.qy2[i, jj] = k.be_y[j] * f.qy2[i, jj] - lc * k.idy
        end
        if i <= p
            f.qx1[i, j] = k.be_x[i] * f.qx1[i, j] + lc * k.idx
        elseif i >= nx - p + 1
            ii = i - (nx - p - 1)
            f.qx2[ii, j] = k.be_x[i] * f.qx2[ii, j] + lc * k.idx
        end
    end
    return nothing
end

function _hand_reverse_cells!(f, dc, k, g, rx, residual, n)
    nx, ny, p = g.nx, g.ny, g.p
    t, ngroups = 1, length(rx.gi)
    @inbounds for j in 2:ny-1, i in 2:nx-1
        r = 0
        if t <= ngroups && rx.gj[t] == j && rx.gi[t] == i
            r = rx.order[rx.first[t]]
            t += 1
        end
        _adj_e_point!(f, dc, k, g, i, j, j, residual, n, r)
    end
    @inbounds for j in 2:ny-1, i in 1:nx-1
        v = f.aHy[i, j]
        i <= nx - 2 && (v -= _adj_g(f, k, g, i + 1, j))
        i >= 2 && (v += _adj_g(f, k, g, i, j))
        f.aHy[i, j] = v
        if i <= p
            f.rx1[i, j] = k.bh_x[i] * f.rx1[i, j] + k.ax * v
        elseif i >= nx - p
            ii = i - (nx - p - 2)
            f.rx2[ii, j] = k.bh_x[i] * f.rx2[ii, j] + k.ax * v
        end
    end
    @inbounds for j in 1:ny-1, i in 2:nx-1
        v = f.aHx[i, j]
        j <= ny - 2 && (v -= _adj_f(f, k, g, i, j + 1))
        j >= 2 && (v += _adj_f(f, k, g, i, j))
        f.aHx[i, j] = v
        if j <= p
            f.ry1[i, j] = k.bh_y[j] * f.ry1[i, j] - k.ay * v
        elseif j >= ny - p
            jj = j - (ny - p - 2)
            f.ry2[i, jj] = k.bh_y[j] * f.ry2[i, jj] - k.ay * v
        end
    end
    return nothing
end

# Gradient sums of one reverse step over the runs from `run` on whose cells do
# not exceed `last_cell`. `W[cell - shift]` is the weight of both material
# derivatives at a cell. Returns the first run after them.
@noinline function _hand_accumulate!(acc, W, shift, run, last_cell, n)
    geps, gsig, traces, runs, eps_scale = acc.geps, acc.gsig, acc.traces, acc.runs, acc.eps_scale
    @inbounds while run <= size(runs, 2) && runs[2, run] <= last_cell
        row, cell, last = runs[1, run], runs[2, run] - shift, runs[3, run] - 1
        if !isempty(geps)
            @_primal_simd for s in 0:last
                geps[row + s] += W[cell + s] * eps_scale * (traces[row + s, n] - traces[row + s, n + 1])
            end
        end
        if !isempty(gsig)
            @_primal_simd for s in 0:last
                gsig[row + s] -= 0.5 * W[cell + s] * (traces[row + s, n] + traces[row + s, n + 1])
            end
        end
        run += 1
    end
    return run
end

function _hand_reverse_sweep!(acc, f, dc, k, g, rx, residual, nt)
    for n in nt:-1:1
        _count_point(_POINT_HAND_REVERSE_2D, 1, 0)
        if g.regions
            _hand_reverse_rows!(acc, f, dc, k, g, rx, residual, n)
        else
            _hand_reverse_cells!(f, dc, k, g, rx, residual, n)
            _hand_accumulate!(acc, f.W, 0, 1, g.nx * g.ny, n)
        end
        _count_point(_POINT_HAND_REVERSE_2D, 1, 1)
    end
    return nothing
end

# `state` is a wave workspace whose bulk arrays become the adjoint fields.
# Returns the permittivity and conductivity sums over the selected cells. The
# vector of a parameter that is not requested is empty.
function _hand_pullback(config, dc, state, profiles, residual, traces, runs, ncells, param_type)
    rx = _hand_receiver_groups(config)
    for k in eachindex(rx.gi)
        _combine_receiver_group!(residual, rx.order, rx.first[k]:rx.first[k+1]-1)
    end
    # Scale uniformly small residuals to retain precision in their products.
    # Even an ordinary residual can attenuate on its way back to the source.
    small = 0 < maximum(abs, residual) < 0x1p-450
    seed = small ? residual .* 0x1p128 : residual
    # A time step below eps0*2^-512 can make W=cb*le underflow even
    # for unit permittivity and a normal squared residual. Normalize
    # the largest interior cb without amplifying large conductivity
    # sums. The lower limit keeps eps_scale finite even for dt=2^-1074.
    shift = 0
    if config.dt < eps0 * 0x1p-512
        largest = maximum(@view dc.cb[2:end-1, 2:end-1])
        minimum_shift = max(0, exponent(eps0) - exponent(config.dt) - 1022)
        shift = clamp(-exponent(largest) - 1, minimum_shift, 1022)
    end
    eps_scale = eps0 / ldexp(config.dt, shift)
    ge, gs = _field_mode_2d(_hand_transpose, config.dt, config, dc, state, profiles, seed,
                            traces, runs, ncells, param_type, rx, eps_scale, shift)
    iszero(shift) || (gs .*= ldexp(1.0, -shift))
    if small
        ge .*= 0x1p-128
        gs .*= 0x1p-128
    end
    return ge, gs
end

function _hand_transpose(config, dc, state, profiles, residual, traces, runs, ncells, param_type, rx, eps_scale, shift)
    nx, ny, p = config.nx, config.ny, config.cpml.npml
    g = (; nx, ny, p, regions=p == 0 || min(nx, ny) >= 2p + 2)
    f = _hand_reverse_workspace(config, state, g.regions)
    k = _hand_reverse_coefficients(config, profiles)
    if !iszero(shift)
        # Scale W only. Its curl and CPML terms contain one inverse
        # spacing each. The electrical gradients undo the scale in
        # eps_scale and in the final conductivity sum, respectively.
        scale = ldexp(1.0, shift)
        dc = DebyeCoeffs(dc.c1, dc.c2, dc.ca, dc.cb .* scale, dc.cp)
        k.ex ./= scale
        k.ey ./= scale
        k = merge(k, (; idx=k.idx / scale, idy=k.idy / scale))
    end
    acc = (; geps=zeros(param_type === :sigma ? 0 : ncells),
             gsig=zeros(param_type === :eps_inf ? 0 : ncells), traces, runs, eps_scale)
    _hand_reverse_sweep!(acc, f, dc, k, g, rx, residual, config.nt)
    return acc.geps, acc.gsig
end

function _hand_pack(geps, gsig)
    isempty(gsig) && return geps
    isempty(geps) && return gsig
    gradient = Vector{Float64}(undef, 2 * length(geps))
    @inbounds for k in eachindex(geps)
        gradient[2k-1] = geps[k]
        gradient[2k] = gsig[k]
    end
    return gradient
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
    if diagnostics
        synthetic, tape = run_forward_hand_tape(config, eps_inf, deps, tau, sigma, wave)
        traces = reshape(tape.Ez, :, config.nt + 1)
        every_cell = _hand_cell_runs(trues(config.nx, config.ny))[1]
        state, profiles = _wave_workspace(config)
        sums = _hand_pullback(config, dc, state, profiles, synthetic .- obs, traces,
                              every_cell, size(traces, 1), param_type)
        every = reshape(_checked_material_gradient(_hand_pack(sums...)), stride, :)
        field(k) = reshape(every[k, :], config.nx, config.ny)
        gradient_map = stride == 1 ? field(1) : (eps_inf=field(1), sigma=field(2))
        selected = findall(vec(mask))
        diagnostics_result = (; gradient=vec(every[:, selected]), gradient_map,
                                synthetic, tape, store_all_bytes=hand_adjoint_store_all_bytes(config))
        return return_value ? (; diagnostics_result..., misfit=_checked_waveform_loss(compute_misfit(synthetic, obs))) :
                              diagnostics_result
    end
    runs, ncells = _hand_cell_runs(mask)
    synthetic, traces, state, profiles = _hand_forward_traces(config, dc, wave, runs, ncells)
    misfit = return_value ? _checked_waveform_loss(compute_misfit(synthetic, obs)) : 0.0
    synthetic .-= obs
    sums = _hand_pullback(config, dc, state, profiles, synthetic, traces, runs, ncells, param_type)
    gradient = _checked_material_gradient(_hand_pack(sums...))
    return return_value ? (; misfit, gradient) : gradient
end

# One shot of the hand adjoint in two stages. An inversion driver keeps the forward
# stage of each objective evaluation and runs only the reverse stage when the
# gradient is requested at the same point, which saves one forward solve per
# iteration. The stages run the calls of `hand_adjoint_gradient` in the same
# order, so misfit and gradient are bit-identical to it.
function _hand_shot_forward(config, obs, wave, eps_inf, deps, tau, sigma, runs, ncells;
                            traces=Matrix{Float64}(undef, ncells, config.nt + 1))
    _validate_forward_inputs(config, eps_inf, deps, tau, sigma, wave)
    dc = _forward_coefficients(config, eps_inf, deps, tau, sigma)
    return _hand_record_shot(config, obs, wave, dc, runs, ncells, _wave_workspace(config), traces)
end

function _hand_record_shot(config, obs, wave, dc, runs, ncells, workspace, traces)
    # The history is overwritten from column two; the reverse stage only reads it.
    synthetic, traces, state, profiles = _hand_forward_traces(config, dc, wave, runs, ncells, workspace; traces)
    parts = _accumulate_receiver_loss((0.0, 0.0), synthetic, obs)
    synthetic .-= obs
    return (; parts, dc, residual=synthetic, traces, state, profiles)
end

# Payload of one forward stage: the electric field of the selected cells at every
# time boundary, the wavefield with its CPML strips, the five coefficient maps and
# the residual, and the six stretching-profile vectors on each axis.
_hand_stage_bytes(config::FDTDConfig, ncells::Integer) =
    sizeof(Float64) * (ncells * (config.nt + 1) + 5 * config.nx * config.ny +
                       config.nt * length(config.rx_ix) + 6 * (config.nx + config.ny)) + _wave_state_bytes(config)

# The reverse stage overwrites the stored fields: each forward stage serves one gradient.
function _hand_shot_reverse(config, shot, runs, ncells, param_type)
    sums = _hand_pullback(config, shot.dc, shot.state, shot.profiles, shot.residual,
                          shot.traces, runs, ncells, param_type)
    return _checked_material_gradient(_hand_pack(sums...))
end

function hand_adjoint_gradient(params_flat::Vector{Float64}, config::FDTDConfig,
                               obs::Matrix{Float64}, wave::Vector{Float64},
                               eps_inf_bg::Matrix{Float64}, deps::Matrix{Float64},
                               tau::Matrix{Float64}, sigma_bg::Matrix{Float64},
                               mask::AbstractMatrix{Bool}, param_type::Symbol=:eps_inf; kwargs...)
    _validate_objective_inputs(params_flat, config, obs, wave, eps_inf_bg, deps, tau,
                               sigma_bg, mask, param_type)
    eps_inf, sigma = _unpack_material_maps(params_flat, eps_inf_bg, sigma_bg, mask, param_type;
                                           borrow_fixed=true)
    return hand_adjoint_gradient(config, obs, wave, eps_inf, deps, tau, sigma,
                                 mask, param_type; kwargs...)
end
