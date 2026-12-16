# debye.jl — Debye dispersive medium via Auxiliary Differential Equation (ADE)
#
# Single-pole Debye model:
#   ε(ω) = ε∞ + Δε / (1 + iωτ)
#
# Time-domain ADE:
#   P + τ ∂P/∂t = ε₀ Δε E
#
# Semi-implicit polarization update, with the electric drive held at E^{n+1}:
#   P^{n+1} = c1 * P^n + c2 * E^{n+1}
#   J_p^{n+1/2} = (P^{n+1} - P^n) / dt   (polarization current)
#
# Coefficients for a resolved pole (dt <= tau):
#   c1 = (2τ - dt) / (2τ + dt)
#   c2 = 2 ε₀ Δε dt / (2τ + dt)
#
# E-field update incorporating Debye, with the conduction current averaged
# over the step:
#   ε₀ε∞ (E^{n+1} - E^n) + (P^{n+1} - P^n) + σ dt (E^n + E^{n+1})/2 = dt * curl H
#
# For AD-friendliness, we avoid the D-field entirely and solve this balance
# for E^{n+1}: a direct E-field update with polarization correction.

"""
    DebyeCoeffs

Pre-computed coefficients for Debye ADE time stepping at each grid point.
"""
struct DebyeCoeffs
    c1::Matrix{Float64}     # polarization update: P^{n+1} = c1*P^n + c2*E^{n+1}
    c2::Matrix{Float64}
    # E-field update coefficients incorporating Debye + conductivity
    ca::Matrix{Float64}     # E^{n+1} multiplier for E^n
    cb::Matrix{Float64}     # E^{n+1} multiplier for curl_H, including dt
    # Polarization feedback
    cp::Matrix{Float64}     # E^{n+1} correction from P^n
end

# Normalize extreme time scales before division: its reverse derivative can
# contain the square of the denominator even when the derivative is finite.
@inline _ordinary_pole_time(tau) = sqrt(floatmin(Float64)) <= tau <= sqrt(floatmax(Float64))/2

@inline function _debye_time_ratio(dt, tau)
    if dt isa Float64 && tau isa Float64 && !_ordinary_pole_time(tau)
        shift = exponent(tau)
        return ldexp(dt, -shift)/ldexp(tau, -shift)
    end
    return dt/tau
end

# Holding Enew fixed, an ADE substep h contracts P - eps0*deps*Enew by
# (2tau-h)/(2tau+h). A negative contraction gives the discrete susceptibility
# the gain sign. Compose full substeps h=tau and one fractional remainder.
# Their exact product needs no additional field update, storage, or time loop.
@inline function _stiff_debye_retention(dt, tau)
    # (1/3)^679 already underflows to zero in Float64. The test comes before the
    # quotient: a reverse-mode derivative of this branch with respect to tau is then
    # zero, and not the product of zero with dt/tau^2, which is infinite once tau^2
    # underflows (tau below about 1e-162 s).
    dt >= 679tau && return 0.0
    ratio = _debye_time_ratio(dt, tau)
    # A wider dt can exceed 679*tau even if that product overflowed
    # in the precision of tau. Bound the count before converting to Int.
    ratio >= 679 && return 0.0
    full = floor(Int,ratio)
    fraction = ratio - full
    return (1/3)^full * ((2-fraction)/(2+fraction))
end

# Compute multiplier * dt / ((tau + dt/2) * divisor) when the relaxation
# itself is subnormal. Keep the binary exponents until the final rounding.
function _scaled_pole_ratio(multiplier, factor, dt, tau, divisor, divisor_shift=0)
    em, eh, et, ed = exponent(multiplier), exponent(dt), exponent(tau), exponent(divisor)
    numerator = (ldexp(multiplier, -em) * factor) * ldexp(dt, -eh)
    denominator = ldexp(tau, -et) * (1 + 0.5 * _debye_time_ratio(dt, tau)) * ldexp(divisor, -ed)
    return ldexp(numerator/denominator, em + eh - et - ed - divisor_shift)
end

# A resolved pole has dt/tau <= 1. This form also works when half a
# subnormal time step or the sum tau + dt/2 is outside Float64 range.
@inline function _normalized_pole(dt, tau)
    ratio = _debye_time_ratio(dt, tau)
    return (1 - 0.5ratio)/(1 + 0.5ratio), ratio/(1 + 0.5ratio)
end

@inline function _resolved_drive(de, dt, tau, relaxation)
    coupling = eps0 * relaxation
    coupling >= floatmin(Float64) && return de * coupling
    return _scaled_pole_ratio(de, eps0, dt, tau, 1.0)
end

@inline function _pole_feedback(relaxation, dt, tau, denominator, shift=0)
    if relaxation >= floatmin(Float64)
        return _balance_ratio(relaxation, denominator, shift)
    end
    return _scaled_pole_ratio(1.0, 1.0, dt, tau, denominator, shift)
end

# Ampere's balance is homogeneous in the dielectric, pole and conduction
# terms. At the exponent limits put them in common power-of-two units before
# adding. The ratios then survive even if the dimensional sum is out of range.
@inline function _balance_ratio(x, denominator, shift)
    iszero(shift) && return x/denominator
    e = exponent(x)
    return ldexp(ldexp(x, -e)/denominator, e - shift)
end

# Only interior nodes use cb. Rounding a positive coefficient to zero
# there would disconnect a node from both the curl and the source.
@inline function _electric_coefficient(dt, denominator, shift, i, j, nx, ny)
    cb = _balance_ratio(dt, denominator, shift)
    if !(0.0 < cb < Inf) && 1 < i < nx && 1 < j < ny
        throw(DomainError(cb, "electric update coefficient exceeds Float64 range"))
    end
    return cb
end

@inline function _scaled_product(x, y, shift)
    ex, ey = iszero(x) ? 0 : exponent(x), exponent(y)
    return ldexp(ldexp(x, -ex) * ldexp(y, -ey), ex + ey - shift)
end

@inline function _electric_power(ei, instantaneous, sigma, dt)
    ed = exponent(max(ei, instantaneous)) + exponent(eps0)
    return iszero(sigma) ? ed : max(ed, exponent(sigma) + exponent(dt) - 1)
end

@inline function _pole_power(de, tau, dt, electric_power)
    (iszero(de) || iszero(tau)) && return electric_power
    relative_power = dt <= tau ? exponent(dt) - exponent(tau) : 0
    return max(electric_power, exponent(eps0) + exponent(de) + relative_power)
end

@inline function _scaled_drive(de, tau, dt, shift)
    (iszero(de) || iszero(tau)) && return 0.0
    if dt <= tau
        return _scaled_pole_ratio(de, eps0, dt, tau, 1.0, shift)
    end
    return _scaled_product(de, eps0, shift) * (1.0 - _stiff_debye_retention(dt, tau))
end

@inline function _ordinary_balance(dielectric, conduction, denominator, sigma)
    return dielectric >= floatmin(Float64) && isfinite(denominator) &&
           (iszero(sigma) || conduction >= floatmin(Float64))
end

"""
    init_debye_coeffs(eps_inf, deps, tau, sigma, dt, nx, ny)

Compute Debye ADE coefficients for each grid cell. Each interior cell must
have a finite, positive Float64 curl coefficient.

The update scheme is:
1. Compute tentative D from curl H
2. Update polarization P via ADE
3. Recover E from D and P

Combining into a single E-update for AD efficiency:

  E^{n+1} = ca * E^n + cb * (∂Hy/∂x - ∂Hx/∂y) + cp * P^n

where ca, cb, cp absorb ε∞, Δε, τ, σ, and dt.
"""
function init_debye_coeffs(eps_inf::AbstractMatrix{<:Real}, deps::AbstractMatrix{<:Real},
                           tau::AbstractMatrix{<:Real}, sigma::AbstractMatrix{<:Real},
                           dt::Float64, nx::Int, ny::Int)
    Base.require_one_based_indexing(eps_inf, deps, tau, sigma)
    expected_size = (nx, ny)
    size(eps_inf) == expected_size ||
        throw(DimensionMismatch("eps_inf must have size $expected_size; got $(size(eps_inf))"))
    size(deps) == expected_size ||
        throw(DimensionMismatch("deps must have size $expected_size; got $(size(deps))"))
    size(tau) == expected_size ||
        throw(DimensionMismatch("tau must have size $expected_size; got $(size(tau))"))
    size(sigma) == expected_size ||
        throw(DimensionMismatch("sigma must have size $expected_size; got $(size(sigma))"))
    isfinite(dt) && dt > 0.0 || throw(ArgumentError("dt must be finite and positive"))
    c1 = Matrix{Float64}(undef, nx, ny)
    c2 = Matrix{Float64}(undef, nx, ny)
    ca = Matrix{Float64}(undef, nx, ny)
    cb = Matrix{Float64}(undef, nx, ny)
    cp = Matrix{Float64}(undef, nx, ny)

    for j in 1:ny, i in 1:nx
        ei  = Float64(eps_inf[i, j])
        de  = Float64(deps[i, j])
        ta  = Float64(tau[i, j])
        sg  = Float64(sigma[i, j])

        isfinite(ei) && ei > 0.0 || throw(DomainError(ei, "eps_inf must be finite and positive"))
        isfinite(de) && de >= 0.0 ||
            throw(DomainError(de, "deps must be finite and nonnegative"))
        isfinite(ta) && ta >= 0.0 || throw(DomainError(ta, "tau must be finite and nonnegative"))
        isfinite(sg) && sg >= 0.0 || throw(DomainError(sg, "sigma must be finite and nonnegative"))

        active = ta > 0.0 && de != 0.0
        if active
            # Debye dispersive cell
            if dt <= ta
                half_denom = ta + dt/2
                numerator = eps0 * de * dt
                if _ordinary_pole_time(ta) && dt >= floatmin(Float64) &&
                   floatmin(Float64) <= numerator < Inf
                    c1[i, j] = (ta - dt/2) / half_denom
                    c2[i, j] = numerator / half_denom
                    relaxation = 1.0 - c1[i, j]
                    # For a slow pole the derivative of the numerator/denominator
                    # quotient cancels. Form c1 from the small relaxation so that
                    # its time derivative also survives when c1 rounds to one.
                    if relaxation < sqrt(eps(Float64))
                        relaxation = dt/half_denom
                        c1[i, j] = 1.0 - relaxation
                    end
                else
                    c1[i, j], relaxation = _normalized_pole(dt, ta)
                    c2[i, j] = _resolved_drive(de, dt, ta, relaxation)
                end
            else
                c1[i, j] = _stiff_debye_retention(dt, ta)
                relaxation = 1.0 - c1[i, j]
                c2[i, j] = eps0 * de * relaxation
            end

        else
            c1[i, j] = 0.0
            c2[i, j] = 0.0
            relaxation = 0.0
        end

        # An instantaneous pole adds its static increment to the permittivity.
        instantaneous = iszero(ta) ? de : 0.0
        dielectric = eps0 * (ei + instantaneous)
        conduction = sg * dt / 2.0
        denom = dielectric + c2[i, j] + conduction
        shift = 0
        if !_ordinary_balance(dielectric, conduction, denom, sg)
            shift = _pole_power(de, ta, dt, _electric_power(ei, instantaneous, sg, dt))
            dielectric = _scaled_product(ei, eps0, shift) + _scaled_product(instantaneous, eps0, shift)
            conduction = _scaled_product(sg, dt, shift + 1)
            denom = dielectric + _scaled_drive(de, ta, dt, shift) + conduction
        end
        ca[i, j] = (dielectric - conduction) / denom
        cb[i, j] = _electric_coefficient(dt, denom, shift, i, j, nx, ny)
        cp[i, j] = active ? _pole_feedback(relaxation, dt, ta, denom, shift) : 0.0
    end

    return DebyeCoeffs(c1, c2, ca, cb, cp)
end
