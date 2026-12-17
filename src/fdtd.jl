# fdtd.jl: 2D TM-mode FDTD forward solver with Debye ADE and CPML
#
using Enzyme: Enzyme, EnzymeRules

# Points at which a process that counts executed instructions (examples/instruction_count.jl) recognizes
# the repeated parts of a solve or a gradient: `kind` names the loop, `length` the number of time steps of
# the part, and `phase` its beginning (0) or its end (1). The counter sets `_COUNT_POINT` to its function;
# in every other process a point only tests that pointer. Points are not inlined, so that a point costs
# the same instructions wherever it stands, and Enzyme treats them as inactive. Points stand outside
# differentiated code, whose record a call could change. Only the reverse-mode blocks (`_POINT_*_BLOCK_*`)
# allocate inside a part, and they release what they allocate before they end (Enzyme's record of the
# block); every other part allocates nothing, so that its instructions do not depend on the state of the
# memory allocator (examples/memory_count.jl checks both).
const _COUNT_POINT = Ref{Ptr{Cvoid}}(C_NULL)
@noinline function _count_point(kind::Int, length::Int, phase::Int)
    point = _COUNT_POINT[]
    point == C_NULL || ccall(point, Cvoid, (Int, Int, Int), kind, length, phase)
    return nothing
end
EnzymeRules.inactive(::typeof(_count_point), args...) = nothing
# The loops that mark their parts, one kind each: a count stands for one code path.
const _POINT_FORWARD_2D, _POINT_HAND_TRACE_2D, _POINT_HAND_REVERSE_2D = 1, 2, 3
const _POINT_AD_STEP_2D, _POINT_AD_COPY_2D, _POINT_AD_BLOCK_2D = 4, 5, 6
const _POINT_NATIVE_STEP_2D, _POINT_NATIVE_COPY_2D, _POINT_NATIVE_BLOCK_2D = 7, 8, 9
const _POINT_FORWARD_3D, _POINT_HAND_FORWARD_3D, _POINT_HAND_REVERSE_3D = 11, 12, 13
const _POINT_AD_STEP_3D, _POINT_AD_SAVE_3D, _POINT_AD_RESTORE_3D, _POINT_AD_BLOCK_3D = 14, 15, 16, 17

# A caller can differentiate a forward solve or an individual kernel. The
# transpose of a difference adds to adjacent entries, so the independent
# iterations of the primal loop need not be independent in its reverse.
# Enzyme resolves within_autodiff during inference, before loop lowering to LLVM.
macro _primal_simd(loop)
    return esc(quote
        if Enzyme.within_autodiff()
            $loop
        else
            @simd ivdep $loop
        end
    end)
end

# Time convention: e^{+iωt}
# Field components: Ez (z-polarized), Hx, Hy (in-plane)
#
# Yee grid layout (2D):
#   Ez(i,j) lives at integer node (i, j)
#   Hx(i,j) lives at (i, j+1/2), between Ez(i,j) and Ez(i,j+1)
#   Hy(i,j) lives at (i+1/2, j), between Ez(i,j) and Ez(i+1,j)
#
# Update order per time step n:
#   1. Update Hx, Hy from Ez  (H^{n+1/2} from E^n); the same loops update the CPML ψ of H
#   2. Update Ez from Hx, Hy  (E^{n+1} from H^{n+1/2}), with the Debye ADE; the same
#      loops update the CPML ψ of E
#   3. Add source
#   4. Record receivers

@inline function _parameter_stride(param_type::Symbol)
    param_type === :eps_inf && return 1
    param_type === :sigma && return 1
    param_type === :both && return 2
    throw(ArgumentError("param_type must be :eps_inf, :sigma, or :both; got $param_type"))
end

function _validate_forward_inputs(config::FDTDConfig,
                                  eps_inf::AbstractMatrix,
                                  deps::AbstractMatrix,
                                  tau::AbstractMatrix,
                                  sigma::AbstractMatrix,
                                  src_waveform::AbstractVector)
    _validate_config(config)
    Base.require_one_based_indexing(eps_inf, deps, tau, sigma, src_waveform)
    nx, ny, nt = config.nx, config.ny, config.nt
    expected_size = (nx, ny)
    size(eps_inf) == expected_size || throw(DimensionMismatch("eps_inf must have size $expected_size; got $(size(eps_inf))"))
    size(deps) == expected_size || throw(DimensionMismatch("deps must have size $expected_size; got $(size(deps))"))
    size(tau) == expected_size || throw(DimensionMismatch("tau must have size $expected_size; got $(size(tau))"))
    size(sigma) == expected_size || throw(DimensionMismatch("sigma must have size $expected_size; got $(size(sigma))"))
    length(src_waveform) == nt || throw(DimensionMismatch("source waveform must have length $nt; got $(length(src_waveform))"))
    all(x -> isfinite(Float64(x)), src_waveform) || throw(ArgumentError("source waveform must have finite Float64 samples"))
    return nothing
end

# Evaluate a*b/(x*y) with positive x,y. Preserve the binary exponents
# until the last rounding even when a product vanishes or overflows.
function _scaled_product_ratio(a, b, x, y)
    ea = iszero(a) ? 0 : exponent(a)
    eb = iszero(b) ? 0 : exponent(b)
    ex, ey = exponent(x), exponent(y)
    numerator = ldexp(a, -ea) * ldexp(b, -eb)
    denominator = ldexp(x, -ex) * ldexp(y, -ey)
    return ldexp(numerator / denominator, ea + eb - ex - ey)
end

# Keep the ordinary source update and its rounding order unchanged.
@inline function _source_increment(cb, current, spacing)
    dx, dy = spacing isa Tuple ? spacing : (spacing, 1.0)
    numerator, area = cb * current, dx * dy
    if floatmin(Float64) <= area < Inf &&
       (iszero(current) || floatmin(Float64) <= abs(numerator) < Inf)
        return numerator / area
    end
    return _scaled_product_ratio(cb, current, dx, dy)
end

@inline function _inject_source_debye!(Ez, Pz, dcoeffs, si, sj, source_value,
                                      spacing, polarization=dcoeffs)
    delta_E = _source_increment(dcoeffs.cb[si, sj], source_value, spacing)
    Ez[si, sj] += delta_E
    Pz[si, sj] += polarization.c2[si, sj] * delta_E
    return delta_E
end

function _validate_snapshot_steps(snap_steps::AbstractVector{<:Integer}, nt::Int)
    all(1 .<= snap_steps .<= nt) || throw(ArgumentError("snapshot steps must be in 1:$nt"))
    allunique(snap_steps) || throw(ArgumentError("snapshot steps must be unique"))
    return nothing
end

function _forward_coefficients(config, eps_inf, deps, tau, sigma)
    dc = init_debye_coeffs(eps_inf, deps, tau, sigma, config.dt, config.nx, config.ny)
    _validate_single_material_cfl(config, eps_inf, deps, tau)
    return dc
end

function _checked_wavefield(samples)
    all(isfinite,samples) || throw(DomainError(extrema(samples),"recorded electromagnetic field exceeds the field precision"))
    return samples
end

function _checked_material_gradient(gradient)
    all(isfinite,gradient) || throw(DomainError(extrema(gradient),"nonfinite 2D material gradient"))
    return gradient
end

function _checked_waveform_loss(loss)
    isfinite(loss) || throw(DomainError(loss,"2D waveform loss exceeds Float64 range"))
    return loss
end

# Keep time-independent stretching profiles separate from restartable wavefields.
# Copying the latter saves exactly the four bulk fields and eight CPML strips.
function _wave_workspace(config, polarization_shape=(config.nx, config.ny))
    return _wave_arrays(_wave_storage(config, polarization_shape))
end

function _wave_storage(config, polarization_shape)
    nx, ny = config.nx, config.ny
    return init_cpml(config), zeros(nx, ny), zeros(nx, ny), zeros(nx, ny), zeros(polarization_shape)
end

function _wave_arrays(storage)
    cp, Ez, Hx, Hy, Pz = storage
    state = (; Ez, Hx, Hy, Pz,
             cp.psi_ezx_x1, cp.psi_ezx_x2, cp.psi_hyx_x1, cp.psi_hyx_x2,
             cp.psi_ezy_y1, cp.psi_ezy_y2, cp.psi_hxy_y1, cp.psi_hxy_y2)
    profiles = (; cp.be_x, cp.ce_x, cp.bh_x, cp.ch_x, cp.kappa_ex, cp.kappa_hx,
                  cp.be_y, cp.ce_y, cp.bh_y, cp.ch_y, cp.kappa_ey, cp.kappa_hy)
    return state, profiles
end

@inline function _wave_step!(state, dc, profiles, config, source_value, polarization=dc,
                             layout=_COLUMNS)
    nx, ny, dx, dy, dt = config.nx, config.ny, config.dx, config.dy, config.dt
    _update_H!(state.Hx, state.Hy, state.Ez, dt / (mu0 * dx), dt / (mu0 * dy),
               profiles, nx, ny, state, layout)
    _update_E_debye!(state.Ez, state.Hx, state.Hy, state.Pz, dc, profiles,
                     dt, dx, dy, nx, ny, state, polarization, layout)
    _inject_source_debye!(state.Ez, state.Pz, dc, config.source.ix, config.source.iy,
                          source_value, (dx, dy), polarization)
    return nothing
end

"""
    run_forward!(config, eps_inf, deps, tau, sigma, src_waveform)

Run the 2D TM-mode FDTD forward simulation. Returns recorded Ez at receivers.
The source contributes `+src_waveform[n]/(dx*dy)` to the electric update's
curl term. For a prescribed physical z-current in amperes through the source
cell, pass its negative as the waveform.

# Arguments
- `config::FDTDConfig`: simulation configuration
- `eps_inf, deps, tau, sigma`: one-based real material maps (nx × ny)
- `src_waveform`: one-based real source time series of length `config.nt`

# Returns
- `rec_data::Matrix{Float64}`: recorded Ez (nt × nrx)
"""
function run_forward!(config::FDTDConfig,
                      eps_inf::AbstractMatrix{<:Real},
                      deps::AbstractMatrix{<:Real},
                      tau::AbstractMatrix{<:Real},
                      sigma::AbstractMatrix{<:Real},
                      src_waveform::AbstractVector{<:Real})
    # The inputs are checked and the coefficients built in the caller's floating-point mode,
    # as for the misfit and the gradients: with subnormal numbers flushed, a subnormal
    # relaxation time would be read as zero and checked as another medium.
    _validate_forward_inputs(config, eps_inf, deps, tau, sigma, src_waveform)
    dc = _forward_coefficients(config, eps_inf, deps, tau, sigma)
    # CPML initialization revalidates the configuration. As in the checkpointed
    # sweep, build its profiles before enabling the time loop's floating-point mode.
    state, profiles = _wave_workspace(config)
    # Keep the constant waveform and the active coefficient maps in separate
    # arguments when Enzyme differentiates a call to the public solver.
    return _field_mode_2d(_forward_traces, config.dt, config, dc, src_waveform, state, profiles, _ROWS)
end

# `run_forward!` without the switch of the subnormal mode: `forward_misfit`
# calls this method. Enzyme differentiates its column blocks; a call outside
# Enzyme steps by rows, as the forward solver does.
function _run_forward!(config::FDTDConfig, eps_inf, deps, tau, sigma, src_waveform)
    _validate_forward_inputs(config, eps_inf, deps, tau, sigma, src_waveform)
    dc = _forward_coefficients(config, eps_inf, deps, tau, sigma)
    state, profiles = _wave_workspace(config)
    return _forward_traces(config, dc, src_waveform, state, profiles, _trace_layout())
end

# The survey, backtracking and multipole trace loops share the forward
# layout. Direct differentiation of a trace loop uses column blocks.
@inline _trace_layout() = Enzyme.within_autodiff() ? _COLUMNS : _ROWS

# The layout that an undifferentiated loop passes to a step it is given: the
# steps of the package declare the native layout, other steps take none.
_native_layout(step!) = ()
_native_layout(::typeof(_wave_step!)) = (_trace_layout(),)

# The time loop of the forward solve. It is inlined, so that the reverse pass
# of `forward_misfit` sees one function.
@inline function _forward_traces(config::FDTDConfig, dc, src_waveform, state, profiles, layout=_trace_layout())
    nrx = length(config.rx_ix)
    rec_data = Matrix{Float64}(undef, config.nt, nrx)
    @inbounds for n in 1:config.nt
        _count_point(_POINT_FORWARD_2D, 1, 0)
        _wave_step!(state, dc, profiles, config, Float64(src_waveform[n]), dc, layout)
        for r in 1:nrx
            rec_data[n, r] = state.Ez[config.rx_ix[r], config.rx_iy[r]]
        end
        _count_point(_POINT_FORWARD_2D, 1, 1)
    end

    return _checked_wavefield(rec_data)
end

# Two layouts of the CPML x-strips. `_COLUMNS` visits each strip in blocks of
# rows, column by column: Enzyme differentiates the steps that use it, and its
# record is the one this file describes. `_ROWS` visits a strip row by row,
# with unit stride and a loop free of dependences between iterations that
# vectorizes outside differentiation. The public solver and the forward
# stages of the gradients use this layout. No cell of a strip reads what
# another writes. Both layouts perform the same arithmetic at each cell.
const _COLUMNS = Val(:columns)
const _ROWS = Val(:rows)

@noinline function _magnetic_xrows!(H, Ez, memory, b, c, kappa, scale, irange, jrange, offset)
    @inbounds for j in jrange
        @_primal_simd for i in irange
            bk, ck, sk = b[i], c[i], scale / kappa[i]
            delta = Ez[i+1, j] - Ez[i, j]
            h = H[i, j] + sk * delta
            value = bk * memory[i - offset, j] + ck * delta
            memory[i - offset, j] = value
            H[i, j] = h + scale * value
        end
    end
    return nothing
end

@noinline function _electric_xrows!(Ez, Hx, Hy, Pz, dc, polarization, cp, xmem, ymem,
                                    irange, jrange, xoffset, yoffset, dx, dy)
    rdx, rdy = inv(dx), inv(dy)
    @inbounds for j in jrange
        ry_eff = isnothing(ymem) ? rdy : inv(cp.kappa_ey[j] * dy)
        bey = isnothing(ymem) ? 0.0 : cp.be_y[j]
        cey = isnothing(ymem) ? 0.0 : cp.ce_y[j]
        jj = j - yoffset
        @_primal_simd for i in irange
            rx_eff = inv(cp.kappa_ex[i] * dx)
            _electric_cell!(Ez, Hx, Hy, Pz, dc, polarization, xmem, ymem, i, j, i - xoffset, jj,
                            rx_eff, ry_eff, cp.be_x[i], cp.ce_x[i], bey, cey, rdx, rdy)
        end
    end
    return nothing
end

# A CPML boundary and the interior have different recurrences. Specializing
# each rectangular loop on an array or `nothing` removes the per-cell boundary
# branches (and the associated branch history in the compiler-generated VJP).
# Inside a strip the stretching coefficients depend on one index only. They are
# read once per grid line, with that line as the outer loop: the reverse pass
# generated by Enzyme then records them once per line instead of once per cell.
# The lines of an x-strip are columns, whose cells lie one grid row apart in
# memory. An x-strip is therefore advanced in blocks of rows (`_strip_rows`),
# so that the columns of a block are visited while the block stays in the cache
# of the processor core. On a grid that exceeds the caches, a column loop over
# all rows touches a new cache line and memory page at every cell: on 800 x 680
# cells with 40-cell layers the forward step took 6.4 to 6.5 ns per cell with
# it against 4.0 to 4.2 ns with blocks. Each block is a call that is not
# inlined: the reverse pass then keeps the record of the two-level loop, 1.79
# states per step on 200 x 170 cells, where the same blocks written as a third
# loop level record 1.90.
# The cells of a tile are independent, and two cells that share a neighbor keep
# their order, so the visiting order leaves the fields and the reverse-mode
# gradient unchanged bit for bit.
const _STRIP_BLOCK_CELLS = 256

# Rows per block of an x-strip that is `width` cells wide: about
# `_STRIP_BLOCK_CELLS` cells, whose share of the eleven arrays of an electric
# cell fits in a first-level cache of 32 kB or more.
@inline _strip_rows(width) = max(8, _STRIP_BLOCK_CELLS ÷ max(width, 1))

@noinline function _magnetic_xblock!(H, Ez, memory, b, c, kappa, scale, irange, jrange, offset)
    @inbounds for i in irange
        # scale/kappa as in the hand adjoint and the device kernels: one division per line.
        bk, ck, sk = b[i], c[i], scale / kappa[i]
        ii = i - offset
        for j in jrange
            delta = Ez[i+1, j] - Ez[i, j]
            h = H[i, j] + sk * delta
            value = bk * memory[ii, j] + ck * delta
            memory[ii, j] = value
            H[i, j] = h + scale * value
        end
    end
    return nothing
end

@inline function _magnetic_tile!(H, Ez, memory, b, c, kappa, scale, ::Val{X},
                                irange, jrange, offset, ::Val{L}=_COLUMNS) where {X,L}
    if isnothing(memory)
        @inbounds for j in jrange, i in irange
            delta = X ? Ez[i+1, j] - Ez[i, j] : Ez[i, j+1] - Ez[i, j]
            H[i, j] += scale * delta  # kappa is unity in the interior
        end
    elseif X && L === :rows
        _magnetic_xrows!(H, Ez, memory, b, c, kappa, scale, irange, jrange, offset)
    elseif X
        rows = _strip_rows(length(irange))
        for block in 0:(cld(length(jrange), rows) - 1)
            j0 = first(jrange) + block * rows
            _magnetic_xblock!(H, Ez, memory, b, c, kappa, scale, irange,
                              j0:min(j0 + rows - 1, last(jrange)), offset)
        end
    else
        @inbounds for j in jrange
            bk, ck, sk = b[j], c[j], scale / kappa[j]
            jj = j - offset
            for i in irange
                delta = Ez[i, j+1] - Ez[i, j]
                h = H[i, j] + sk * delta
                value = bk * memory[i, jj] + ck * delta
                memory[i, jj] = value
                H[i, j] = h + scale * value
            end
        end
    end
    return nothing
end

"""Advance the two staggered magnetic fields and their CPML memory strips."""
function _update_H!(Hx, Hy, Ez, ax, ay, cp, nx, ny, psi=cp, layout=_COLUMNS)
    p = size(psi.psi_hxy_y1, 2)
    if iszero(p)
        _magnetic_tile!(Hx, Ez, nothing, cp.bh_y, cp.ch_y, cp.kappa_hy, -ay,
                        Val(false), 1:nx, 1:(ny-1), 0)
        _magnetic_tile!(Hy, Ez, nothing, cp.bh_x, cp.ch_x, cp.kappa_hx, ax,
                        Val(true), 1:(nx-1), 1:ny, 0)
        return nothing
    end
    # The last high-side H cell is n-1, hence the strip starts at n-p.
    _magnetic_tile!(Hx, Ez, psi.psi_hxy_y1, cp.bh_y, cp.ch_y, cp.kappa_hy, -ay,
                    Val(false), 1:nx, 1:p, 0)
    _magnetic_tile!(Hx, Ez, nothing, cp.bh_y, cp.ch_y, cp.kappa_hy, -ay,
                    Val(false), 1:nx, (p+1):(ny-p-1), 0)
    _magnetic_tile!(Hx, Ez, psi.psi_hxy_y2, cp.bh_y, cp.ch_y, cp.kappa_hy, -ay,
                    Val(false), 1:nx, (ny-p):(ny-1), ny-p-1)
    _magnetic_tile!(Hy, Ez, psi.psi_hyx_x1, cp.bh_x, cp.ch_x, cp.kappa_hx, ax,
                    Val(true), 1:p, 1:ny, 0, layout)
    _magnetic_tile!(Hy, Ez, nothing, cp.bh_x, cp.ch_x, cp.kappa_hx, ax,
                    Val(true), (p+1):(nx-p-1), 1:ny, 0)
    _magnetic_tile!(Hy, Ez, psi.psi_hyx_x2, cp.bh_x, cp.ch_x, cp.kappa_hx, ax,
                    Val(true), (nx-p):(nx-1), 1:ny, nx-p-1, layout)
    return nothing
end

@inline function _debye_cell!(Ez, Pz::Matrix{Float64}, dc, polarization, i, j, curl)
    @inbounds begin
        pold = Pz[i, j]
        enew = dc.ca[i, j] * Ez[i, j] + dc.cb[i, j] * curl + dc.cp[i, j] * pold
        Ez[i, j] = enew
        Pz[i, j] = polarization.c1[i, j] * pold + polarization.c2[i, j] * enew
    end
    return nothing
end

# One electric cell. The inverse effective spacings 1/(kappa*dx), 1/(kappa*dy)
# and the CPML coefficients are constants of the cell's grid line, supplied by
# the tile; a `nothing` strip removes its terms when the loop is compiled.
# Multiplying by inverses, as the hand adjoint and the device kernels do, keeps
# divisions out of the cell loop.
@inline function _electric_cell!(Ez, Hx, Hy, Pz, dc, polarization, xmem, ymem, i, j, ii, jj,
                                 rx_eff, ry_eff, bex, cex, bey, cey, rdx, rdy)
    @inbounds begin
        dHy = Hy[i, j] - Hy[i-1, j]
        dHx = Hx[i, j] - Hx[i, j-1]
        curl = dHy * rx_eff - dHx * ry_eff
        correction = 0.0
        if !isnothing(xmem)
            value = bex * xmem[ii, j] + cex * dHy
            xmem[ii, j] = value
            correction += value * rdx
        end
        if !isnothing(ymem)
            value = bey * ymem[i, jj] + cey * dHx
            ymem[i, jj] = value
            correction -= value * rdy
        end
        _debye_cell!(Ez, Pz, dc, polarization, i, j, curl + correction)
    end
    return nothing
end

# One block of rows of an x-strip, column by column (see `_magnetic_tile!`).
@noinline function _electric_xblock!(Ez, Hx, Hy, Pz, dc, polarization, cp, xmem, ymem,
                                     irange, jrange, xoffset, yoffset, dx, dy)
    rdx, rdy = inv(dx), inv(dy)
    @inbounds for i in irange
        rx_eff = inv(cp.kappa_ex[i] * dx)
        bex, cex = cp.be_x[i], cp.ce_x[i]
        ii = i - xoffset
        for j in jrange
            ry_eff = isnothing(ymem) ? rdy : inv(cp.kappa_ey[j] * dy)
            bey = isnothing(ymem) ? 0.0 : cp.be_y[j]
            cey = isnothing(ymem) ? 0.0 : cp.ce_y[j]
            _electric_cell!(Ez, Hx, Hy, Pz, dc, polarization, xmem, ymem, i, j, ii, j - yoffset,
                            rx_eff, ry_eff, bex, cex, bey, cey, rdx, rdy)
        end
    end
    return nothing
end

# Rows are the outer loop except in an x-strip, whose columns carry the x
# coefficients and are visited inside blocks of rows (see `_magnetic_tile!`).
function _electric_tile!(Ez, Hx, Hy, Pz, dc, polarization, cp, xmem, ymem,
                         irange, jrange, xoffset, yoffset, dx, dy, ::Val{L}=_COLUMNS) where L
    rdx, rdy = inv(dx), inv(dy)
    if isnothing(xmem)
        @inbounds for j in jrange
            ry_eff = isnothing(ymem) ? rdy : inv(cp.kappa_ey[j] * dy)
            bey = isnothing(ymem) ? 0.0 : cp.be_y[j]
            cey = isnothing(ymem) ? 0.0 : cp.ce_y[j]
            jj = j - yoffset
            for i in irange
                _electric_cell!(Ez, Hx, Hy, Pz, dc, polarization, nothing, ymem, i, j, i, jj,
                                rdx, ry_eff, 0.0, 0.0, bey, cey, rdx, rdy)
            end
        end
    elseif L === :rows
        _electric_xrows!(Ez, Hx, Hy, Pz, dc, polarization, cp, xmem, ymem, irange, jrange,
                         xoffset, yoffset, dx, dy)
    else
        rows = _strip_rows(length(irange))
        for block in 0:(cld(length(jrange), rows) - 1)
            j0 = first(jrange) + block * rows
            _electric_xblock!(Ez, Hx, Hy, Pz, dc, polarization, cp, xmem, ymem, irange,
                              j0:min(j0 + rows - 1, last(jrange)), xoffset, yoffset, dx, dy)
        end
    end
    return nothing
end

@inline function _electric_band!(Ez, Hx, Hy, Pz, dc, polarization, cp, psi, ymem,
                                 jrange, yoffset, nx, p, dx, dy, layout=_COLUMNS)
    _electric_tile!(Ez, Hx, Hy, Pz, dc, polarization, cp, psi.psi_ezx_x1, ymem,
                    2:p, jrange, 0, yoffset, dx, dy, layout)
    _electric_tile!(Ez, Hx, Hy, Pz, dc, polarization, cp, nothing, ymem,
                    max(2,p+1):min(nx-1,nx-p), jrange, 0, yoffset, dx, dy, layout)
    _electric_tile!(Ez, Hx, Hy, Pz, dc, polarization, cp, psi.psi_ezx_x2, ymem,
                    (nx-p+1):(nx-1), jrange, nx-p, yoffset, dx, dy, layout)
    return nothing
end

"""Advance the electric field, Debye polarization and electric CPML memories."""
function _update_E_debye!(Ez, Hx, Hy, Pz, dc, cp, dt, dx, dy, nx, ny, psi=cp,
                          polarization=dc, layout=_COLUMNS)
    p = size(psi.psi_ezx_x1, 1)
    # A width-one layer affects only H; its E coefficients lie on fixed nodes.
    if p <= 1
        _electric_tile!(Ez, Hx, Hy, Pz, dc, polarization, cp, nothing, nothing,
                        2:(nx-1), 2:(ny-1), 0, 0, dx, dy, layout)
        return nothing
    end
    _electric_band!(Ez, Hx, Hy, Pz, dc, polarization, cp, psi, psi.psi_ezy_y1,
                    2:p, 0, nx, p, dx, dy, layout)
    _electric_band!(Ez, Hx, Hy, Pz, dc, polarization, cp, psi, nothing,
                    max(2,p+1):min(ny-1,ny-p), 0, nx, p, dx, dy, layout)
    _electric_band!(Ez, Hx, Hy, Pz, dc, polarization, cp, psi, psi.psi_ezy_y2,
                    (ny-p+1):(ny-1), ny-p, nx, p, dx, dy, layout)
    return nothing
end

# ── Forward solver with field snapshots (visualization only) ──────────

"""
    run_forward_snapshots(config, eps_inf, deps, tau, sigma, src_waveform, snap_steps)

Run the 2D TM-mode FDTD forward simulation and capture Ez field snapshots
at specified time steps. This function is intended for visualization and is
not used by the AD objective.

# Arguments
- `config::FDTDConfig`: simulation configuration
- `eps_inf, deps, tau, sigma`: one-based real material maps (nx × ny)
- `src_waveform`: one-based real source time series of length `config.nt`
- `snap_steps`: unique integer time steps at which to capture Ez snapshots

# Returns
- `rec_data::Matrix{Float64}`: recorded Ez at receivers (nt × nrx)
- `snapshots::Vector{Matrix{Float64}}`: Ez snapshots in order of snap_steps (each nx × ny)
"""
function run_forward_snapshots(config::FDTDConfig,
                               eps_inf::AbstractMatrix{<:Real},
                               deps::AbstractMatrix{<:Real},
                               tau::AbstractMatrix{<:Real},
                               sigma::AbstractMatrix{<:Real},
                               src_waveform::AbstractVector{<:Real},
                               snap_steps::AbstractVector{<:Integer})
    # Checks and coefficients in the caller's floating-point mode, as in `run_forward!`.
    _validate_forward_inputs(config, eps_inf, deps, tau, sigma, src_waveform)
    _validate_snapshot_steps(snap_steps, config.nt)
    dc = _forward_coefficients(config, eps_inf, deps, tau, sigma)
    return _field_mode_2d(_snapshot_traces, config.dt, config, dc, src_waveform, snap_steps,
                          _wave_workspace(config))
end

function _snapshot_traces(config::FDTDConfig, dc, src_waveform, snap_steps, workspace)
    state, profiles = workspace
    rec_data = Matrix{Float64}(undef, config.nt, length(config.rx_ix))
    snapshots = Vector{Matrix{Float64}}(undef, length(snap_steps))
    snap_order = Dict(s => k for (k, s) in enumerate(snap_steps))
    @inbounds for n in 1:config.nt
        _wave_step!(state, dc, profiles, config, Float64(src_waveform[n]), dc, _ROWS)
        for r in eachindex(config.rx_ix)
            rec_data[n, r] = state.Ez[config.rx_ix[r], config.rx_iy[r]]
        end
        slot = get(snap_order, n, 0)
        if slot != 0
            snapshots[slot] = copy(_checked_wavefield(state.Ez))
        end
    end

    return _checked_wavefield(rec_data), snapshots
end

# ── Differentiable forward solver for AD ──────────────────────────────

"""
    forward_misfit(params_flat, config, obs_data, src_waveform, eps_inf_bg,
                   deps_map, tau_map, sigma_bg, param_mask, param_type)

Run the forward simulation and return
`0.5 * sum(abs2, synthetic - observed)`. The concrete signature is designed
for Enzyme.jl reverse-mode AD.

`params_flat` is the vector of parameters being optimized.
`param_type` ∈ {:eps_inf, :sigma, :both} selects which parameters to invert.
`param_mask` is a BitMatrix indicating which cells are inverted.
"""
function forward_misfit(params_flat::Vector{Float64},
                        config::FDTDConfig,
                        obs_data::Matrix{Float64},
                        src_waveform::Vector{Float64},
                        eps_inf_bg::Matrix{Float64},
                        deps_map::Matrix{Float64},
                        tau_map::Matrix{Float64},
                        sigma_bg::Matrix{Float64},
                        param_mask::BitMatrix,
                        param_type::Symbol)
    _validate_objective_inputs(params_flat, config, obs_data, src_waveform, eps_inf_bg,
                               deps_map, tau_map, sigma_bg, param_mask, param_type)
    eps_inf, sigma = _unpack_material_maps(params_flat, eps_inf_bg, sigma_bg, param_mask, param_type;
                                           borrow_fixed=!Enzyme.within_autodiff())
    syn_data = _run_forward!(config, eps_inf, deps_map, tau_map, sigma, src_waveform)
    return _waveform_misfit(config, syn_data, obs_data)
end

function _validate_objective_inputs(params_flat, config, obs_data, src_waveform, eps_inf_bg,
                                    deps_map, tau_map, sigma_bg, param_mask, param_type)
    param_stride = _parameter_stride(param_type)
    _validate_forward_inputs(config, eps_inf_bg, deps_map, tau_map, sigma_bg, src_waveform)
    _validate_param_mask(param_mask, config)
    Base.require_one_based_indexing(params_flat, obs_data)
    expected_obs_size = (config.nt, length(config.rx_ix))
    size(obs_data) == expected_obs_size ||
        throw(DimensionMismatch("obs_data must have size $expected_obs_size; got $(size(obs_data))"))
    all(isfinite, obs_data) || throw(ArgumentError("observed receiver traces must have finite samples"))
    expected_params = param_stride * count(param_mask)
    length(params_flat) == expected_params ||
        throw(DimensionMismatch("parameter vector must have length $expected_params for $param_type; got $(length(params_flat))"))
    return nothing
end

_copy_material_map(a::Matrix{Float64}) = copy(a)
_copy_material_map(a::AbstractMatrix{<:Real}) = Matrix{Float64}(a)

function _unpack_material_maps(params_flat, eps_inf_bg, sigma_bg, param_mask, param_type;
                               borrow_fixed=false)
    # Direct differentiation needs independent mutable storage for both
    # maps. A shot that differentiates the coefficients separately can
    # read the fixed map in place. Only the active maps are written below.
    eps_inf = borrow_fixed && param_type === :sigma ? eps_inf_bg : _copy_material_map(eps_inf_bg)
    sigma = borrow_fixed && param_type === :eps_inf ? sigma_bg : _copy_material_map(sigma_bg)
    idx = 1
    @inbounds for k in eachindex(param_mask)
        if param_mask[k]
            if param_type !== :sigma
                eps_inf[k] = params_flat[idx]
                idx += 1
            end
            if param_type !== :eps_inf
                sigma[k] = params_flat[idx]
                idx += 1
            end
        end
    end
    return eps_inf, sigma
end

# A half-square can fit even when the unscaled square overflows. Conversely,
# a group of tiny residuals can have a representable sum of squares while
# each square alone rounds to zero. Scaling by an exact power of two keeps
# these contributions until all receivers, blocks or shot groups are added.
# Below the lower cutoff, even typemax(Int) equal half-squares round to
# zero. The unscaled product retains their representable derivative r.
@inline _tiny_residual(r) = 0x1p-580 < abs(r) < 0x1p-510
@inline _half_square(r) = (0.5 * r) * r
# The derivative of a half-square is the seed times the argument. The code that Enzyme derives from
# (0.5r)r adds two products of half of r, which drops the last bit of a subnormal r unless fast-math
# merges them; this rule gives the exact product with or without fast-math.
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, func::Enzyme.Const{typeof(_half_square)},
                                      ::Type{<:Enzyme.Annotation}, r::Enzyme.Annotation{T}) where {T<:AbstractFloat}
    primal = EnzymeRules.needs_primal(config) ? func.val(r.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end
# A batch of W seeds (W > 1) comes as a tuple of W annotations and goes back as a tuple of W values.
function EnzymeRules.reverse(config::EnzymeRules.RevConfig, func::Enzyme.Const{typeof(_half_square)},
                             dret::Union{Enzyme.Active,Tuple{Vararg{Enzyme.Active}}}, tape,
                             r::Enzyme.Annotation{T}) where {T<:AbstractFloat}
    r isa Enzyme.Active || return (nothing,)
    return (dret isa Tuple ? map(d -> d.val * r.val, dret) : dret.val * r.val,)
end
function EnzymeRules.reverse(config::EnzymeRules.RevConfig, func::Enzyme.Const{typeof(_half_square)},
                             ::Type{<:Enzyme.Const}, tape, r::Enzyme.Annotation{T}) where {T<:AbstractFloat}
    r isa Enzyme.Active || return (nothing,)
    W = EnzymeRules.width(config)
    return (W == 1 ? zero(T) : ntuple(_ -> zero(T), Val(W)),)
end
@inline function _add_receiver_loss(parts, r)
    normal, tiny = parts
    if _tiny_residual(r)
        return normal, tiny + _half_square(r * 0x1p64)
    end
    return normal + _half_square(r), tiny
end
@inline _receiver_loss(parts) = parts[1] + parts[2] * 0x1p-128

# Collocated receivers contribute one cotangent to the same field. Recover
# the rounding error of both additions, including when a later term has
# greater magnitude. A zero tail leaves the exact sum in the pair (s,c).
@inline function _receiver_two_sum(s,x)
    t = s+x
    return t, abs(s)>=abs(x) ? (s-t)+x : (x-t)+s
end
@inline function _receiver_seed_step(s,c,x)
    t,e = _receiver_two_sum(s,Float64(x))
    u,tail = _receiver_two_sum(c,e)
    return t,u,tail
end

# If the correction itself rounded, or a partial sum overflowed, add this
# group again in a private accumulator. Binary64 spans powers -1074 to
# 1023. At most typemax(Int) terms need fewer than 64 extra bits.
@noinline function _exact_receiver_seed_sum(f::F,indices) where F
    total = BigFloat(0;precision=2162)
    for i in indices
        ccall((:mpfr_add_d, Base.MPFR.libmpfr), Cint,
              (Ref{BigFloat}, Ref{BigFloat}, Cdouble, Base.MPFR.MPFRRoundingMode),
              total, total, Float64(f(i)), Base.MPFR.MPFRRoundNearest)
    end
    return Float64(total, RoundNearest)
end

@inline function _receiver_seed_sum(f::F,indices) where F
    s = c = 0.
    for i in indices
        s,c,tail = _receiver_seed_step(s,c,f(i))
        iszero(tail) || return _exact_receiver_seed_sum(f,indices)
    end
    return s+c
end

# A receiver group contributes one derivative to Ez. Keep the first channel
# as its representative, matching the head of the device's receiver list.
# A strictly ordered line (the usual acquisition) needs no auxiliary storage.
function _collocated_receivers(config)
    ix, iy = config.rx_ix, config.rx_iy
    length(ix) <= 1 && return nothing
    node(r) = (iy[r], ix[r])
    ascending = node(1) < node(length(ix))
    all(r -> ascending ? node(r-1) < node(r) : node(r-1) > node(r), 2:length(ix)) && return nothing
    order = sort!(collect(eachindex(ix)); by=r -> (iy[r], ix[r], r), alg=QuickSort)
    all(k -> node(order[k-1]) != node(order[k]), 2:length(order)) && return nothing
    ranges = fill(1:0, length(order))
    a = 1
    while a <= length(order)
        b = a
        while b < length(order) && node(order[a]) == node(order[b+1])
            b += 1
        end
        ranges[order[a]] = a:b
        a = b+1
    end
    return (; order, ranges)
end
EnzymeRules.inactive(::typeof(_collocated_receivers), args...) = nothing

# Reduce two or more traces along their contiguous time axis before
# scaling the adjoint. For three or more traces, callers must rule out
# intermediate overflow before the two-sum updates overwrite the inputs.
@inline function _combine_receiver_columns!(residual,indices,a,b)
    @inbounds begin
        r,j=indices[a],indices[a+1]
        lost=false
        if b>a+1
            @simd for n in axes(residual,1)
                residual[n,r],residual[n,j]=_receiver_two_sum(residual[n,r],residual[n,j])
            end
            for t in a+2:b
                h=indices[t]
                @simd for n in axes(residual,1)
                    s,c,e=_receiver_seed_step(residual[n,r],residual[n,j],residual[n,h])
                    residual[n,r],residual[n,j],residual[n,h]=s,c,e
                    lost |= !iszero(e)
                end
            end
        end
        if lost
            # The first two columns and all retained tails still sum exactly
            # to the original group. Clear the tails before Float32 scaling.
            for n in axes(residual,1)
                residual[n,r]=_receiver_seed_sum(t->residual[n,indices[t]],a:b)
            end
            for t in a+1:b, n in axes(residual,1)
                residual[n,indices[t]]=0.
            end
        else
            @simd for n in axes(residual,1)
                residual[n,r]+=residual[n,j]
                residual[n,j]=0.
            end
        end
    end
    return nothing
end

function _combine_receiver_group!(residual, order, indices)
    length(indices) > 1 || return
    # A 2D hand gradient can be requested without a finite squared loss.
    # Leave room for at least 63 bits of growth, even for typemax(Int)
    # channels. Two channels have only a final, correctly rounded sum.
    if length(indices) > 2
        @inbounds for k in indices
            maximum(abs, @view(residual[:,order[k]])) <= 0x1p960 ||
                return _combine_wide_receiver_group!(residual, order, indices)
        end
    end
    return _combine_receiver_columns!(residual, order, first(indices), last(indices))
end

# Keep the originals until the exact fallback has read every term.
@noinline function _combine_wide_receiver_group!(residual, order, indices)
    r = order[first(indices)]
    @inbounds for n in axes(residual,1)
        residual[n,r] = _receiver_seed_sum(k -> residual[n,order[k]], indices)
    end
    @inbounds for k in first(indices)+1:last(indices)
        fill!(@view(residual[:,order[k]]), 0.)
    end
end

# Expand the group quadratic about the current field. The inactive value
# preserves every original half-square, including the scaled tiny losses.
# Only the representative channel carries the group's linear coefficient.
function _receiver_origin_and_seed(field, observed, n, r, groups)
    seed = _receiver_seed_sum(groups.ranges[r]) do k
        @inbounds field - observed[n,groups.order[k]]
    end
    return field, seed
end
EnzymeRules.inactive(::typeof(_receiver_origin_and_seed), args...) = nothing

@inline function _grouped_receiver_loss(parts, field, observed, n, r, groups)
    fixed, seed = _receiver_origin_and_seed(field, observed, n, r, groups)
    delta = field - fixed
    # A nonfinite sum already implies an overflowing loss. Preserve its
    # infinite value and slope without forming 0 * Inf.
    isfinite(seed) || return _add_receiver_loss(parts, delta + seed)
    normal, tiny = _add_receiver_loss(parts, fixed - observed[n,r])
    # Each channel contributes one unit of curvature, even at zero residual.
    return normal + delta * (seed + 0.5delta), tiny
end

function _waveform_misfit(config, synthetic, observed)
    groups = _collocated_receivers(config)
    isnothing(groups) && return compute_misfit(synthetic, observed)
    parts = (0., 0.)
    @inbounds for r in axes(observed,2), n in axes(observed,1)
        parts = _grouped_receiver_loss(parts, synthetic[n,r], observed, n, r, groups)
    end
    return _receiver_loss(parts)
end

# All values of these sample types are exactly representable in Float64.
const _ReceiverFloat = Union{Float16,Float32,Float64}
const _ReceiverCount = Union{Bool,Int8,UInt8,Int16,UInt16,Int32,UInt32}
const _ReceiverSample = Union{_ReceiverFloat,_ReceiverCount}
@inline _receiver_residual(a::_ReceiverSample,b::_ReceiverSample) = Float64(a) - Float64(b)

# Round the exact ratio once at the binary64 spacing. Integer division keeps
# the side of a midpoint even when the remainder has thousands of leading bits.
function _round_receiver_ratio(q::Rational{BigInt})
    n, d = abs(numerator(q)), denominator(q)
    iszero(n) && return 0.0
    e = ndigits(n; base=2) - ndigits(d; base=2)
    e > 1024 && return signbit(q) ? -Inf : Inf
    e < -1075 && return signbit(q) ? -0.0 : 0.0
    # The bit lengths give either floor(log2(n/d)) or its successor.
    below = e >= 0 ? n < (d << e) : (n << -e) < d
    spacing = max(e - below - 52, -1074)
    m = spacing >= 0 ? div(n, d << spacing, RoundNearest) :
                       div(n << -spacing, d, RoundNearest)
    r = ldexp(Float64(m), spacing)
    return signbit(q) ? -r : r
end
_round_receiver_ratio(n::BigInt) = Float64(n)

function _nonfinite_receiver_difference(a,b)
    isfinite(a) && return -Float64(b)
    isfinite(b) && return Float64(a)
    return Float64(a) - Float64(b)
end

# For q=n/d, every nonzero distance from q to a binary64 midpoint is at
# least 1/(d*2^1075). An even smaller x only selects the side of an exact
# tie. Bound its exponent before forming the dyadic rational. A large x
# beyond both q and binary64 instead gives a signed overflow directly.
function _exact_receiver_difference(x::Union{Float64,BigFloat}, q, reversed=false)
    if !isfinite(x) || !isfinite(q)
        r = _nonfinite_receiver_difference(x,q)
        return reversed ? -r : r
    end
    if iszero(x) && iszero(q)
        return reversed ? 0.0 : Float64(x)
    end
    if iszero(x)
        dyadic = big(0)//1
    else
        e = exponent(x)
        dbits = ndigits(denominator(q); base=2)
        max_q_exp = ndigits(numerator(q); base=2) - dbits + 1
        if e > max(1024, max_q_exp)
            return xor(signbit(x),reversed) ? -Inf : Inf
        end
        floor_exp = -1075 - dbits
        if e < floor_exp
            dyadic = (signbit(x) ? -big(1) : big(1)) // (big(1) << -floor_exp)
        else
            m, shift, sign = Base.decompose(x)
            dyadic = (sign * big(m) << max(shift,0)) // (big(1) << max(-shift,0))
        end
    end
    r = dyadic - big(q)
    return _round_receiver_ratio(reversed ? -r : r)
end

function _exact_receiver_difference(a::Union{Integer,Rational}, b::Union{Integer,Rational})
    isfinite(a) && isfinite(b) || return _nonfinite_receiver_difference(a,b)
    return _round_receiver_ratio(big(a) - big(b))
end
_receiver_residual(a::Rational,b::Union{Integer,Rational}) = _exact_receiver_difference(a,b)
_receiver_residual(a::Integer,b::Rational) = _exact_receiver_difference(a,b)

# Every binary64 rounding boundary, including those at zero and overflow,
# fits in 54 bits. MPFR's return gives the side of an inexact difference.
# A 55-bit point toward it lies in the same binary64 rounding interval.
function _rounded_receiver_difference(x::BigFloat, y::BigFloat, shift::Int=0)
    z = BigFloat(; precision=54)
    side = ccall((:mpfr_sub, Base.MPFR.libmpfr), Cint,
                 (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode),
                 z, x, y, Base.MPFR.MPFRRoundNearest)
    if !iszero(side) && isfinite(z) && !iszero(z)
        inner = BigFloat(z; precision=55)
        z = side > 0 ? prevfloat(inner) : nextfloat(inner)
    end
    if !iszero(shift)
        # Multiplication by a power of two preserves the significand, including
        # its rounding-direction bit, even at low ambient MPFR precision.
        ccall((:mpfr_mul_2si, Base.MPFR.libmpfr), Cint,
              (Ref{BigFloat}, Ref{BigFloat}, Clong, Base.MPFR.MPFRRoundingMode),
              z, z, shift, Base.MPFR.MPFRRoundNearest)
    end
    return Float64(z, RoundNearest)
end

# All counts from -2^53 through 2^53 are exact in binary64.
# The Enzyme rule differentiates the sample without differentiating integer arithmetic.
const _WideCount = Union{Int64,UInt64,Int128,UInt128,BigInt}
const _ExactFloat64Count = Int64(1) << 53
function _wide_residual(x::Float64, n::_WideCount, reversed=false)
    if -_ExactFloat64Count <= n <= _ExactFloat64Count
        return reversed ? Float64(n) - x : x - Float64(n)
    end
    if isinteger(x)
        difference = BigInt(x) - n
        return Float64(reversed ? -difference : difference)
    end
    return _exact_receiver_difference(x,n,reversed)
end
EnzymeRules.@easy_rule(_wide_residual(x::Float64,n::_WideCount,reversed::Bool),
                       (ifelse(reversed,-1.0,1.0),@Constant,@Constant))
@inline _receiver_residual(a::_ReceiverFloat,b::_WideCount) = _wide_residual(Float64(a),b)
@inline _receiver_residual(a::_WideCount,b::_ReceiverFloat) = _wide_residual(Float64(b),a,true)

function _rational_residual(x::Float64, q::Rational, reversed::Bool)
    if isone(denominator(q))
        n = numerator(q)
        return reversed ? _receiver_residual(n,x) : _receiver_residual(x,n)
    end
    return _exact_receiver_difference(x,q,reversed)
end
EnzymeRules.@easy_rule(_rational_residual(x::Float64,q::Rational,reversed::Bool),
                       (ifelse(reversed,-1.0,1.0),@Constant,@Constant))
_receiver_residual(a::_ReceiverFloat,b::Rational) = _rational_residual(Float64(a),b,false)
_receiver_residual(a::Rational,b::_ReceiverFloat) = _rational_residual(Float64(b),a,true)
_receiver_residual(a::BigFloat,b::Union{Integer,Rational}) = _exact_receiver_difference(a,b)
_receiver_residual(a::Union{Integer,Rational},b::BigFloat) = _exact_receiver_difference(b,a,true)
_receiver_residual(a::BigFloat,b::BigFloat) = _rounded_receiver_difference(a,b)
_receiver_residual(a::BigFloat,b::_ReceiverFloat) = _rounded_receiver_difference(a,BigFloat(Float64(b); precision=53))
_receiver_residual(a::_ReceiverFloat,b::BigFloat) = _rounded_receiver_difference(BigFloat(Float64(a); precision=53),b)
EnzymeRules.@easy_rule(_receiver_residual(a::BigFloat,b::_ReceiverFloat), (1,-1))
EnzymeRules.@easy_rule(_receiver_residual(a::_ReceiverFloat,b::BigFloat), (1,-1))

# Other Real sample types use their arbitrary-precision arithmetic.
function _floating_residual(a, b)
    return setprecision(BigFloat, max(precision(BigFloat), 128)) do
        Float64(big(a) - big(b))
    end
end
_receiver_residual(a::Real,b::Real) = _floating_residual(a, b)

function _accumulate_receiver_loss(parts, synthetic, observed)
    axes(synthetic) == axes(observed) ||
        throw(DimensionMismatch("synthetic and observed data must have identical axes"))
    for j in axes(observed, 2), i in axes(observed, 1)
        r = _receiver_residual(synthetic[i,j],observed[i,j])
        parts = _add_receiver_loss(parts, r)
    end
    return parts
end

# With multiple default threads Enzyme emits atomic additions in the
# reverse sweep, even for a single shot. See bench/threads_primary.csv
# in the article data. With --threads=1,N and N > 1, distribute shots
# across the interactive threads. Otherwise use the default pool.
_shot_pool() = Threads.nthreads(:default) == 1 && Threads.nthreads(:interactive) > 1 ?
               (:interactive, Threads.nthreads(:interactive)) : (:default, Threads.nthreads(:default))

# `f(k)` for k = 1:n, in this order. With several threads the calls run on
# separate tasks, so every call must own the arrays that it writes. Code
# generated by Enzyme must not run here (see `_concurrent_enzyme_shots`).
function _map_shots(f::F, n::Integer) where {F}
    pool, threads = _shot_pool()
    (threads == 1 || n < 2) && return [f(k) for k in 1:n]
    return _fetch_shots([Threads.@spawn pool f(k) for k in 1:n])
end

# The results of `tasks` in order. Every task ends before the error of the
# first failed one is raised, as itself and not inside the wrapper that
# `fetch` adds, so a failing shot raises the same error on any thread layout.
function _fetch_shots(tasks)
    failure = nothing
    for task in tasks
        while true
            try
                wait(task)
                break
            catch err
                if err isa TaskFailedException
                    isnothing(failure) && (failure = Some(task.exception))
                    break
                end
                # A caller can release or mutate the shot inputs once its
                # interrupt propagates. Join this task and all its siblings first.
                err isa InterruptException || rethrow()
                isnothing(failure) && (failure = Some(err))
            end
        end
    end
    isnothing(failure) || throw(something(failure))
    return map(fetch, tasks)
end

function _native_survey_misfit(forward, x, configs, observations, waves, eps_bg, physics,
                              sigma_bg, mask, kind)
    eps_inf, sigma = _unpack_material_maps(x, eps_bg, sigma_bg, mask, kind; borrow_fixed=true)
    n = length(configs)
    key = _native_grid_key(first(configs))
    losses = if n > 1 && all(c -> _native_grid_key(c) == key, configs)
        # Coefficients are read-only. Each worker owns its fields and consumes
        # each gather before the next shot. Reduce in the original shot order.
        dc = _device_coefficients(first(configs), eps_inf, physics..., sigma, first(waves))
        deps, tau = length(physics) == 2 ? physics :
                    (view(physics[1].deps,:,:,1), view(physics[1].tau,:,:,1))
        for k in 2:n
            _validate_forward_inputs(configs[k], eps_inf, deps, tau, sigma, waves[k])
        end
        parts_by_shot = Vector{Tuple{Float64,Float64}}(undef,n)
        workers = min(n, _shot_pool()[2])
        _map_shots(workers) do j
            ids = ((j-1)*n ÷ workers+1):(j*n ÷ workers)
            _native_shots!(configs, waves, ids, dc) do k, synthetic
                parts_by_shot[k] = _accumulate_receiver_loss((0.0,0.0), synthetic, observations[k])
            end
        end
        parts_by_shot
    else
        _map_shots(n) do k
            synthetic = forward(configs[k], eps_inf, physics..., sigma, waves[k])
            _accumulate_receiver_loss((0.0,0.0), synthetic, observations[k])
        end
    end
    parts = (0.0, 0.0)
    for shot_parts in losses
        parts = map(+, parts, shot_parts)
    end
    return _receiver_loss(parts)
end

"""
    compute_misfit(syn_data, obs_data)

Return the half-squared Euclidean residual,
`0.5 * sum(abs2, syn_data - obs_data)`.
"""
function compute_misfit(syn_data::AbstractMatrix{<:Real}, obs_data::AbstractMatrix{<:Real})
    return _receiver_loss(_accumulate_receiver_loss((0.0,0.0),syn_data,obs_data))
end
