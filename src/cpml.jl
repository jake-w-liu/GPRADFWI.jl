# cpml.jl — Convolutional Perfectly Matched Layer (CPML) for 2D TM-mode FDTD
#
# CPML stretching (normalized form used by the implementation):
#   s_i(ω) = κ_i + σ_i / (α_i + iωε₀)
# so σ_i and α_i both carry conductivity units [S/m].
# Implemented via auxiliary recursive convolution variables ψ.

"""
    CPMLData

Pre-computed CPML coefficients and auxiliary variables for 2D boundaries.
Stored separately for E-field and H-field updates on each boundary.
"""
mutable struct CPMLData
    # Coefficients for x-boundaries (applied along x)
    be_x::Vector{Float64}   # b coefficient for E update, x-direction
    ce_x::Vector{Float64}   # c coefficient for E update, x-direction
    bh_x::Vector{Float64}   # b coefficient for H update, x-direction
    ch_x::Vector{Float64}   # c coefficient for H update, x-direction
    kappa_ex::Vector{Float64}
    kappa_hx::Vector{Float64}

    # Coefficients for y-boundaries (applied along y)
    be_y::Vector{Float64}
    ce_y::Vector{Float64}
    bh_y::Vector{Float64}
    ch_y::Vector{Float64}
    kappa_ey::Vector{Float64}
    kappa_hy::Vector{Float64}

    # Auxiliary ψ fields (only in PML regions)
    # x-boundaries: ψ for ∂/∂x terms
    psi_ezx_x1::Matrix{Float64}  # left PML, for Ez update (∂Hy/∂x)
    psi_ezx_x2::Matrix{Float64}  # right PML
    psi_hyx_x1::Matrix{Float64}  # left PML, for Hy update (∂Ez/∂x)
    psi_hyx_x2::Matrix{Float64}  # right PML

    # y-boundaries: ψ for ∂/∂y terms
    psi_ezy_y1::Matrix{Float64}  # bottom PML, for Ez update (∂Hx/∂y)
    psi_ezy_y2::Matrix{Float64}  # top PML
    psi_hxy_y1::Matrix{Float64}  # bottom PML, for Hx update (∂Ez/∂y)
    psi_hxy_y2::Matrix{Float64}  # top PML
end

"""
    init_cpml(config::FDTDConfig) -> CPMLData

Initialize CPML coefficients and zero-valued auxiliary fields. From the
interior to the outer edge, σ and κ - 1 grow as the `order`th power of the
normalized depth and α decreases linearly to zero.
"""
function init_cpml(config::FDTDConfig)
    _validate_config(config)
    npml = config.cpml.npml
    nx = config.nx
    ny = config.ny
    dt = config.dt
    dx = config.dx
    dy = config.dy
    order = config.cpml.order
    kappa_max = config.cpml.kappa_max
    alpha_max = config.cpml.alpha_max
    sigma_fac = config.cpml.sigma_fac

    # Peak conductivity of the graded layers, sigma_fac*(order+1)/(2*eta0*spacing).
    # A ten-cell layer with the defaults returns less than 0.1% of a pulse (test_cpml.jl).
    sigma_opt_x = _pml_peak(sigma_fac,order,2eta0,dx)
    sigma_opt_y = _pml_peak(sigma_fac,order,2eta0,dy)

    # Pre-allocate coefficient vectors (full grid length)
    be_x  = zeros(nx); ce_x  = zeros(nx); kappa_ex = ones(nx)
    bh_x  = zeros(nx); ch_x  = zeros(nx); kappa_hx = ones(nx)
    be_y  = zeros(ny); ce_y  = zeros(ny); kappa_ey = ones(ny)
    bh_y  = zeros(ny); ch_y  = zeros(ny); kappa_hy = ones(ny)

    # Fill coefficients for x-direction PML
    for i in 1:nx
        # E-node positions (integer grid)
        de = _pml_distance_e(i, nx, npml)
        if de >= 0.0
            be_x[i], ce_x[i], kappa_ex[i] = _pml2_coefficients(de,npml,order,sigma_opt_x,kappa_max,alpha_max,dt)
        end
        # H-node positions (half-integer grid)
        dh = _pml_distance_h(i, nx, npml)
        if dh >= 0.0
            bh_x[i], ch_x[i], kappa_hx[i] = _pml2_coefficients(dh,npml,order,sigma_opt_x,kappa_max,alpha_max,dt)
        end
    end

    # Fill coefficients for y-direction PML
    for j in 1:ny
        de = _pml_distance_e(j, ny, npml)
        if de >= 0.0
            be_y[j], ce_y[j], kappa_ey[j] = _pml2_coefficients(de,npml,order,sigma_opt_y,kappa_max,alpha_max,dt)
        end
        dh = _pml_distance_h(j, ny, npml)
        if dh >= 0.0
            bh_y[j], ch_y[j], kappa_hy[j] = _pml2_coefficients(dh,npml,order,sigma_opt_y,kappa_max,alpha_max,dt)
        end
    end

    # Auxiliary ψ fields (sized for PML regions only)
    psi_ezx_x1 = zeros(npml, ny)
    psi_ezx_x2 = zeros(npml, ny)
    psi_hyx_x1 = zeros(npml, ny)
    psi_hyx_x2 = zeros(npml, ny)

    psi_ezy_y1 = zeros(nx, npml)
    psi_ezy_y2 = zeros(nx, npml)
    psi_hxy_y1 = zeros(nx, npml)
    psi_hxy_y2 = zeros(nx, npml)

    return CPMLData(
        be_x, ce_x, bh_x, ch_x, kappa_ex, kappa_hx,
        be_y, ce_y, bh_y, ch_y, kappa_ey, kappa_hy,
        psi_ezx_x1, psi_ezx_x2, psi_hyx_x1, psi_hyx_x2,
        psi_ezy_y1, psi_ezy_y2, psi_hxy_y1, psi_hxy_y2,
    )
end

"""
Normalized distance from boundary for E-nodes (integer positions).
Returns -1.0 if not in PML.
"""
function _pml_distance_e(i::Int, n::Int, npml::Int)
    npml == 0 && return -1.0
    if i <= npml
        return (npml - i + 1.0) / npml  # left/bottom PML
    elseif i > n - npml
        return (i - (n - npml)) / npml   # right/top PML
    else
        return -1.0
    end
end

"""
Normalized distance from boundary for H-nodes (half-integer positions i+0.5).
Returns -1.0 if not in PML.
"""
function _pml_distance_h(i::Int, n::Int, npml::Int)
    npml == 0 && return -1.0
    if i <= npml
        return (npml - i + 0.5) / npml
    elseif i >= n - npml
        return (i - (n - npml) + 0.5) / npml
    else
        return -1.0
    end
end

# A very large spacing or conductivity factor can overflow one product
# even when their ratio is finite. Keep the ordinary order of operations.
function _pml_peak(factor,order,scale,spacing)
    numerator = factor*(order+1.0)
    denominator = scale*spacing
    if isfinite(numerator) && floatmin(Float64) <= denominator < Inf
        return numerator/denominator
    end
    return _scaled_product_ratio(factor,order+1.0,scale,spacing)
end

# Avoid rounding the product with dt in the subnormal range before
# division by the vacuum permittivity restores its magnitude.
function _pml_exponent(s,k,alpha,dt)
    rate = s/k + alpha
    product = -rate*dt
    if abs(product) < floatmin(Float64) && !iszero(rate)
        return _scaled_product_ratio(-rate,dt,eps0,1.0)
    end
    return product/eps0
end

"""
PML profile at normalized depth d ∈ [0,1]: σ and κ - 1 graded as d^order, α as 1 - d.
"""
function _pml_profile(d::Float64, npml::Int, order::Int,
                      sigma_opt::Float64, kappa_max::Float64, alpha_max::Float64)
    # The last padded magnetic index lies beyond the physical boundary.
    d = min(d,1.0)
    grading = d^order
    sigma = sigma_opt * grading
    kappa = 1.0 + (kappa_max - 1.0) * grading
    alpha = alpha_max * (1.0 - d)  # α tapers to zero at outer edge
    isfinite(sigma) || throw(DomainError(sigma,"CPML conductivity exceeds Float64 range"))
    return sigma, kappa, alpha
end

# Equivalent to (b-1) σ/[κ(σ+κα)] when the denominator overflows.
function _pml_scaled_gain(s,k,alpha,change)
    iszero(alpha) && return change/k
    rate = s/k
    fraction = if rate >= alpha
        inv(1+alpha/rate)
    else
        ratio = rate/alpha
        ratio/(1+ratio)
    end
    return (change/k)*fraction
end

function _pml2_coefficients(d,npml,order,peak,kmax,amax,dt)
    s,k,alpha = _pml_profile(d,npml,order,peak,kmax,amax)
    exponent = _pml_exponent(s,k,alpha,dt)
    b = exp(exponent)
    iszero(s) && return b,0.0,k
    # Subtraction can lose over half the significand before b rounds to one.
    change = exponent > -sqrt(eps(Float64)) ? expm1(exponent) : b-1
    denominator = s*k+k^2*alpha
    c = isfinite(denominator) ? (s/denominator)*change : _pml_scaled_gain(s,k,alpha,change)
    return b,c,k
end
