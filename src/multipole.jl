# multipole.jl - Multi-pole Debye ADE extension for the 2D TM FDTD solver
#
# This file is intended to be included inside the GPRADFWI module. Pole maps
# use (nx, ny, npoles) storage so the time-stepping loops have fixed, dense
# indexing and allocate no temporary arrays.

"""
    MultiPoleDebyeMedium(deps, tau)

Validated multi-pole Debye material maps. `deps[i,j,p]` is the relative
permittivity strength and `tau[i,j,p]` is the relaxation time in seconds for
pole `p` at cell `(i,j)`. Active poles require `deps >= 0` and `tau > 0`;
zero-strength poles may use any nonnegative `tau`.
"""
struct MultiPoleDebyeMedium
    deps::Array{Float64,3}
    tau::Array{Float64,3}

    function MultiPoleDebyeMedium(deps::Array{Float64,3}, tau::Array{Float64,3})
        size(deps) == size(tau) || throw(DimensionMismatch("deps and tau must have identical shapes"))
        size(deps, 3) > 0 || throw(ArgumentError("at least one Debye pole is required"))

        for k in eachindex(deps, tau)
            de = deps[k]
            ta = tau[k]
            isfinite(de) || throw(ArgumentError("deps must contain only finite values"))
            isfinite(ta) || throw(ArgumentError("tau must contain only finite values"))
            de >= 0.0 || throw(ArgumentError("Debye strengths must be nonnegative"))
            ta >= 0.0 || throw(ArgumentError("relaxation times must be nonnegative"))
            de == 0.0 || ta > 0.0 || throw(ArgumentError("every active pole must have tau > 0"))
        end

        return new(deps, tau)
    end
end

function MultiPoleDebyeMedium(deps::AbstractArray{<:Real,3},
                              tau::AbstractArray{<:Real,3})
    return MultiPoleDebyeMedium(Array{Float64,3}(deps), Array{Float64,3}(tau))
end

"""
    MultiPoleDebyeCoeffs

Precomputed coefficients for
`P_p^(n+1) = c1_p P_p^n + c2_p E^(n+1)` and the combined electric-field
update. `cp_p P_p^n` is the feedback contribution from pole `p`.
"""
struct MultiPoleDebyeCoeffs
    c1::Array{Float64,3}
    c2::Array{Float64,3}
    ca::Matrix{Float64}
    cb::Matrix{Float64}
    cp::Array{Float64,3}
end

"""
    init_multipole_coeffs(eps_inf, medium, sigma, dt, nx, ny)

Precompute the semi-implicit multi-pole Debye coefficients. Each interior
cell must have a finite, positive Float64 curl coefficient. The resulting
update is the direct multi-pole generalization of `init_debye_coeffs`:

```
(eps0*eps_inf + sum(c2_p) + sigma*dt/2) Enew =
    (eps0*eps_inf - sigma*dt/2) Eold + dt*curl(H) +
    sum((1-c1_p) Pold_p).
```
"""
function init_multipole_coeffs(eps_inf::AbstractMatrix{<:Real},
                               medium::MultiPoleDebyeMedium,
                               sigma::AbstractMatrix{<:Real},
                               dt::Float64,
                               nx::Int,
                               ny::Int)
    Base.require_one_based_indexing(eps_inf, sigma)
    expected_size = (nx, ny)
    size(eps_inf) == expected_size || throw(DimensionMismatch("eps_inf must have size $expected_size; got $(size(eps_inf))"))
    size(sigma) == expected_size || throw(DimensionMismatch("sigma must have size $expected_size; got $(size(sigma))"))
    (size(medium.deps, 1), size(medium.deps, 2)) == expected_size || throw(DimensionMismatch("pole maps must have first two dimensions $expected_size; got $(size(medium.deps))"))
    isfinite(dt) && dt > 0.0 || throw(ArgumentError("dt must be finite and positive"))

    for k in eachindex(eps_inf, sigma)
        ei = Float64(eps_inf[k])
        sg = Float64(sigma[k])
        isfinite(ei) && ei > 0.0 || throw(DomainError(ei, "eps_inf must be finite and positive"))
        isfinite(sg) && sg >= 0.0 || throw(DomainError(sg, "sigma must be finite and nonnegative"))
    end
    for k in eachindex(medium.deps, medium.tau)
        de = medium.deps[k]
        ta = medium.tau[k]
        isfinite(de) && de >= 0.0 || throw(DomainError(de, "Debye strengths must be finite and nonnegative"))
        isfinite(ta) && ta >= 0.0 || throw(DomainError(ta, "relaxation times must be finite and nonnegative"))
        de == 0.0 || ta > 0.0 || throw(DomainError(ta, "every active pole must have tau > 0"))
    end

    npoles = size(medium.deps, 3)
    c1 = Array{Float64,3}(undef, nx, ny, npoles)
    c2 = Array{Float64,3}(undef, nx, ny, npoles)
    cp = Array{Float64,3}(undef, nx, ny, npoles)
    # Accumulate the pole drives in ca until its final value is needed.
    ca = zeros(nx, ny)
    cb = Matrix{Float64}(undef, nx, ny)

    @inbounds for p in 1:npoles, j in 1:ny, i in 1:nx
        de = medium.deps[i, j, p]
        ta = medium.tau[i, j, p]
        if de == 0.0
            c1[i, j, p] = 0.0
            c2[i, j, p] = 0.0
            cp[i, j, p] = 0.0
        else
            if dt <= ta
                half_denom = ta + 0.5 * dt
                if _ordinary_pole_time(ta) && dt >= floatmin(Float64)
                    relaxation = dt / half_denom
                    c1[i, j, p] = 1.0 - relaxation
                else
                    c1[i, j, p], relaxation = _normalized_pole(dt, ta)
                end
                strength = eps0 * de
                c2[i, j, p] = if strength >= floatmin(Float64) && relaxation >= floatmin(Float64)
                    strength * relaxation
                else
                    _resolved_drive(de, dt, ta, relaxation)
                end
            else
                c1[i, j, p] = _stiff_debye_retention(dt, ta)
                relaxation = 1.0 - c1[i, j, p]
                c2[i, j, p] = eps0 * de * relaxation
            end
            cp[i, j, p] = relaxation
            ca[i, j] += c2[i, j, p]
        end
    end

    @inbounds for j in 1:ny, i in 1:nx
        ei, sg = Float64(eps_inf[i, j]), Float64(sigma[i, j])
        dielectric = eps0 * ei
        conduction = sg * dt / 2.0
        denom = dielectric + ca[i, j] + conduction
        shift = 0
        if !_ordinary_balance(dielectric, conduction, denom, sg)
            shift = _electric_power(ei, 0.0, sg, dt)
            for p in 1:npoles
                shift = _pole_power(medium.deps[i, j, p], medium.tau[i, j, p], dt, shift)
            end
            dielectric = _scaled_product(ei, eps0, shift)
            conduction = _scaled_product(sg, dt, shift + 1)
            drives = 0.0
            for p in 1:npoles
                drives += _scaled_drive(medium.deps[i, j, p], medium.tau[i, j, p], dt, shift)
            end
            denom = dielectric + drives + conduction
        end
        ca[i, j] = (dielectric - conduction) / denom
        cb[i, j] = _electric_coefficient(dt, denom, shift, i, j, nx, ny)
        for p in 1:npoles
            if medium.deps[i, j, p] != 0.0
                cp[i, j, p] = _pole_feedback(cp[i, j, p], dt, medium.tau[i, j, p], denom, shift)
            end
        end
    end

    return MultiPoleDebyeCoeffs(c1, c2, ca, cb, cp)
end

# The phase can be much larger than a period. Keep the product error
# through argument reduction even if the inputs fit in Float64 separately.
function _debye_increment(omega, dt)
    if omega isa Union{Float16,Float32,Float64} && dt isa Union{Float16,Float32,Float64}
        w, t = Float64(omega), Float64(dt)
        a = w * t
        if isfinite(a)
            d = expm1(-im * a)
            r = fma(w, t, -a)
            return iszero(r) ? d : d + (1 + d) * expm1(-im * r)
        end
    end
    return _wide_debye_increment(ComplexF64, omega, dt)
end

function _wide_debye_increment(evaluate, omega, dt)
    # Allow enough bits for an exact integer or binary product. For a
    # rational, also retain fractional bits beyond the integer part.
    bits(x::Integer) = ndigits(x, base=2)
    bits(x::Rational) = bits(numerator(x)) + bits(denominator(x))
    bits(x::AbstractFloat) = precision(x)
    bits(x) = precision(BigFloat)
    p = 128 + bits(omega) + bits(dt)
    if omega isa Rational || dt isa Rational
        for x in (omega, dt)
            x isa AbstractFloat && !iszero(x) && (p += max(0, exponent(x)))
        end
    end
    return setprecision(BigFloat, max(p, precision(BigFloat))) do
        evaluate(expm1(-im * (BigFloat(omega) * BigFloat(dt))))
    end
end

# The dimensionless relaxation or phase can underflow while their ratio in
# the susceptibility is of order one. Round after the complex division.
function _wide_debye_response(de, tau, omega, dt)
    return _wide_debye_increment(omega, dt) do increment
        t, h = BigFloat(tau), BigFloat(dt)
        if h <= t
            relaxation = h/(t+h/2)
            retention = (t-h/2)/(t+h/2)
        else
            retention = BigFloat(_stiff_debye_retention(dt, tau))
            relaxation = 1-retention
        end
        ComplexF64(de * relaxation / (relaxation - retention*increment))
    end
end

"""
    discrete_debye_susceptibility(deps, tau, omega, dt)

Return the complex relative susceptibility of the implemented ADE recurrence
at angular frequency `omega` under the repository's `exp(+im*omega*t)`
convention. For `z = exp(im*omega*dt)`, each pole contributes
`(c2/eps0) * z/(z-c1)`.
"""
function discrete_debye_susceptibility(deps::AbstractVector{<:Real},
                                       tau::AbstractVector{<:Real},
                                       omega::Real,
                                       dt::Real)
    length(deps) == length(tau) || throw(DimensionMismatch("deps and tau lengths differ"))
    isfinite(dt) && dt > 0.0 || throw(ArgumentError("dt must be finite and positive"))
    isfinite(omega) && omega >= 0.0 || throw(ArgumentError("omega must be finite and nonnegative"))

    # z - 1 computed from cis(theta) loses the real part near DC. Also,
    # 1 - c1 can round to zero even for finite positive relaxation times.
    inverse_z_minus_one = _debye_increment(omega, dt)
    chi = 0.0 + 0.0im
    for p in eachindex(deps, tau)
        de = Float64(deps[p])
        ta = Float64(tau[p])
        isfinite(de) && de >= 0.0 || throw(ArgumentError("Debye strengths must be finite and nonnegative"))
        isfinite(ta) && ta >= 0.0 || throw(ArgumentError("relaxation times must be finite and nonnegative"))
        if de != 0.0
            ta > 0.0 || throw(ArgumentError("every active pole must have tau > 0"))
            if dt <= ta
                half_denom = ta + 0.5 * dt
                relaxation = dt / half_denom
                retention = 1.0 - relaxation
                wide_rate = !isfinite(half_denom) || dt < floatmin(Float64) ||
                            relaxation < floatmin(Float64)
            else
                retention = _stiff_debye_retention(dt, ta)
                relaxation = 1.0 - retention
                wide_rate = false
            end
            if iszero(omega)
                chi += de
            elseif wide_rate || abs(inverse_z_minus_one) < floatmin(Float64) ||
                   (!iszero(retention) && abs(retention * imag(inverse_z_minus_one)) < floatmin(Float64))
                # A stiff pole can have normal retention and phase but a
                # subnormal product. Apply its strength before rounding the loss.
                chi += _wide_debye_response(de, ta, omega, dt)
            else
                chi += de * (relaxation / (relaxation - retention * inverse_z_minus_one))
            end
        end
    end
    return chi
end

_pole_indices(::Val{N}) where {N} = Base.OneTo(N)
_pole_indices(n::Int) = Base.OneTo(n)

function _multipole_polarization(dc)
    npoles = size(dc.c2, 3)
    # Static bounds let Enzyme unroll the two-pole recurrence without
    # recording a pole index per cell. All other counts share one kernel.
    return npoles == 2 ? (; dc.c1, dc.c2, pole_count=Val(2)) : (; dc.c1, dc.c2, pole_count=npoles)
end

@inline function _debye_cell!(Ez, Pz::Array{Float64,3}, dc, polarization, i, j, curl)
    poles = _pole_indices(polarization.pole_count)
    feedback = 0.0
    @inbounds begin
        for p in poles
            feedback += dc.cp[i, j, p] * Pz[i, j, p]
        end
        Ez[i, j] = dc.ca[i, j] * Ez[i, j] + dc.cb[i, j] * curl + feedback
        for p in poles
            Pz[i, j, p] = polarization.c1[i, j, p] * Pz[i, j, p] +
                          polarization.c2[i, j, p] * Ez[i, j]
        end
    end
    return nothing
end

@inline function _multipole_step!(state, material, profiles, config, source_value, polarization,
                                  layout=_COLUMNS)
    nx, ny, dx, dy, dt = config.nx, config.ny, config.dx, config.dy, config.dt
    _update_H!(state.Hx, state.Hy, state.Ez, dt/(mu0*dx), dt/(mu0*dy), profiles, nx, ny, state, layout)
    _update_E_debye!(state.Ez, state.Hx, state.Hy, state.Pz, material, profiles,
                     dt, dx, dy, nx, ny, state, polarization, layout)
    si, sj = config.source.ix, config.source.iy
    @inbounds begin
        delta_E = _source_increment(material.cb[si, sj], source_value, (dx, dy))
        state.Ez[si, sj] += delta_E
        for p in _pole_indices(polarization.pole_count)
            state.Pz[si, sj, p] += polarization.c2[si, sj, p] * delta_E
        end
    end
    return nothing
end
_native_layout(::typeof(_multipole_step!)) = (_trace_layout(),)

"""
    run_forward_multipole!(config, eps_inf, medium, sigma, src_waveform)

Run the 2D TM Yee-grid solver with CPML and any positive number of
Debye relaxation poles. Soft-source injection updates both `Ez` and every
polarization state, preserving the constitutive relation at the source cell.
"""
function run_forward_multipole!(config::FDTDConfig,
                                eps_inf::AbstractMatrix{<:Real},
                                medium::MultiPoleDebyeMedium,
                                sigma::AbstractMatrix{<:Real},
                                src_waveform::AbstractVector{<:Real})
    # As in `run_forward!`, build coefficients before entering the time loop.
    nx, ny, npoles = config.nx, config.ny, size(medium.deps, 3)
    _validate_forward_inputs(config, eps_inf, @view(medium.deps[:, :, 1]), @view(medium.tau[:, :, 1]),
                             sigma, src_waveform)
    dc = init_multipole_coeffs(eps_inf, medium, sigma, config.dt, nx, ny)
    _validate_material_cfl(config, minimum(@view eps_inf[2:nx-1, 2:ny-1]))
    state, profiles = _wave_workspace(config, (nx, ny, npoles))
    # Select the concrete loop before differentiation.
    if npoles == 2
        return _field_mode_2d(_multipole_traces, config.dt, config, src_waveform, state, profiles, dc, Val(2))
    end
    return _field_mode_2d(_multipole_traces, config.dt, config, src_waveform, state, profiles, dc, npoles)
end

# The time loop of `run_forward_multipole!` without the switch of the subnormal
# mode: the multipole `forward_misfit` calls it. Enzyme differentiates its
# column blocks; a call outside Enzyme steps by rows.
function _run_forward_multipole!(config::FDTDConfig, eps_inf, medium::MultiPoleDebyeMedium,
                                 sigma, src_waveform)
    nx = config.nx
    ny = config.ny
    npoles = size(medium.deps, 3)

    _validate_forward_inputs(config, eps_inf,
                             @view(medium.deps[:, :, 1]),
                             @view(medium.tau[:, :, 1]),
                             sigma, src_waveform)
    # The coefficients validate every material value first, so that an invalid
    # eps_inf is reported as such and not as a stability violation.
    dc = init_multipole_coeffs(eps_inf, medium, sigma, config.dt, nx, ny)
    _validate_material_cfl(config, minimum(@view eps_inf[2:nx-1, 2:ny-1]))
    state, profiles = _wave_workspace(config, (nx, ny, npoles))
    # Select the concrete loop specialization before entering the taped loop.
    if npoles == 2
        return _multipole_traces(config, src_waveform, state, profiles, dc, Val(2), _trace_layout())
    end
    return _multipole_traces(config, src_waveform, state, profiles, dc, npoles, _trace_layout())
end

function _multipole_traces(config, src_waveform, state, profiles, dc, pole_count, layout=_trace_layout())
    polarization = (; dc.c1, dc.c2, pole_count)
    rec_data = Matrix{Float64}(undef, config.nt, length(config.rx_ix))
    @inbounds for n in 1:config.nt
        _multipole_step!(state, dc, profiles, config, Float64(src_waveform[n]), polarization, layout)
        for r in eachindex(config.rx_ix)
            rec_data[n, r] = state.Ez[config.rx_ix[r], config.rx_iy[r]]
        end
    end

    return _checked_wavefield(rec_data)
end

"""
    multipole_forward_misfit_eps(params_flat, config, obs_data, src_waveform,
                                 eps_inf_bg, medium, sigma, param_mask)

Return `0.5 * sum(abs2, synthetic - observed)` for `eps_inf` inversion through
the complete multi-pole Debye plus CPML solver. The concrete signature is
suitable for a direct `Enzyme.autodiff` call with every argument except
`params_flat` marked constant.
"""
function multipole_forward_misfit_eps(params_flat::Vector{Float64},
                                      config::FDTDConfig,
                                      obs_data::Matrix{Float64},
                                      src_waveform::Vector{Float64},
                                      eps_inf_bg::Matrix{Float64},
                                      medium::MultiPoleDebyeMedium,
                                      sigma::Matrix{Float64},
                                      param_mask::BitMatrix)
    return forward_misfit(params_flat, config, obs_data, src_waveform, eps_inf_bg, medium,
                          sigma, param_mask, :eps_inf)
end

"""
    forward_misfit(params, config, observed, waveform, eps_bg, medium, sigma_bg, mask, kind)

Multi-pole Debye loss for `:eps_inf`, `:sigma` or interleaved `:both`. The pole
maps in `medium::MultiPoleDebyeMedium` are fixed. The packing and SI units
match the single-pole method.
"""
function forward_misfit(params::Vector{Float64}, config::FDTDConfig,
                        observed::Matrix{Float64}, waveform::Vector{Float64},
                        eps_bg::Matrix{Float64}, medium::MultiPoleDebyeMedium,
                        sigma_bg::Matrix{Float64}, mask::BitMatrix, kind::Symbol)
    _validate_objective_inputs(params, config, observed, waveform, eps_bg,
                               @view(medium.deps[:,:,1]), @view(medium.tau[:,:,1]),
                               sigma_bg, mask, kind)
    eps_inf, sigma = _unpack_material_maps(params, eps_bg, sigma_bg, mask, kind;
                                           borrow_fixed=!Enzyme.within_autodiff())
    synthetic = _run_forward_multipole!(config, eps_inf, medium, sigma, waveform)
    return _waveform_misfit(config, synthetic, observed)
end
