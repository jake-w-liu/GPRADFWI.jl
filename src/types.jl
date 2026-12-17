# types.jl: Data structures for 2D TM-mode FDTD GPR simulation
#
# Time convention: e^{+iωt}
# 2D TM mode: Ez (out-of-plane), Hx, Hy (in-plane)
# Yee grid: Ez at integer nodes, H at half-integer nodes

"""
    DebyeMedium

Single-pole Debye dispersive medium parameters.

    ε(ω) = ε∞ + Δε / (1 + iωτ) + σ/(iωε₀)

Note: using e^{+iωt} convention, the denominator is (1 + iωτ).

Fields are `eps_inf` (high-frequency relative permittivity), `deps`
(relaxation strength), `tau` in seconds, and `sigma` in S/m. The keyword
constructor defaults to vacuum with zero conductivity.
"""
struct DebyeMedium
    eps_inf::Float64   # high-frequency relative permittivity
    deps::Float64      # Δε = εs - ε∞ (relaxation strength)
    tau::Float64       # relaxation time [s]
    sigma::Float64     # static conductivity [S/m]
end

function DebyeMedium(; eps_inf=1.0, deps=0.0, tau=0.0, sigma=0.0)
    return DebyeMedium(eps_inf, deps, tau, sigma)
end

"""
    CPMLParams

Convolutional PML parameters for absorbing boundaries.

`npml` is the strip width in cells, `order` is the polynomial grading order,
`kappa_max` is the maximum stretching factor, `alpha_max` is the normalized
complex-frequency shift in S/m, and `sigma_fac` scales the reference PML
conductivity. A zero-width CPML is represented by `npml=0`.
"""
struct CPMLParams
    npml::Int          # number of PML cells
    order::Int         # polynomial grading order
    kappa_max::Float64 # maximum stretching factor
    alpha_max::Float64 # maximum CFS alpha [S/m] in the normalized CPML convention
    sigma_fac::Float64 # sigma scaling factor relative to optimal
end

function CPMLParams(; npml=10, order=3, kappa_max=11.0, alpha_max=0.05, sigma_fac=1.2)
    return CPMLParams(npml, order, kappa_max, alpha_max, sigma_fac)
end

"""
    SourceConfig

GPR source configuration (Ricker wavelet point source).

Fields are the center frequency `fc` in Hz, grid indices `ix` and `iy`, and
the wavelet delay `t0` in seconds.
"""
struct SourceConfig
    fc::Float64        # center frequency [Hz]
    ix::Int            # source x-index on grid
    iy::Int            # source y-index on grid
    t0::Float64        # time delay [s] (peak of Ricker wavelet)
end

"""
    FDTDConfig

Complete configuration for 2D TM-mode FDTD simulation.

The type stores grid dimensions and spacings, the time step and step count,
CPML and source settings, and paired receiver-index vectors. Use
`create_config` for the checked convenience constructor.
"""
struct FDTDConfig
    # Grid
    nx::Int            # number of cells in x
    ny::Int            # number of cells in y
    dx::Float64        # cell size x [m]
    dy::Float64        # cell size y [m]
    dt::Float64        # time step [s]
    nt::Int            # number of time steps

    # PML
    cpml::CPMLParams

    # Source
    source::SourceConfig

    # Receivers: (ix, iy) pairs
    rx_ix::Vector{Int}
    rx_iy::Vector{Int}
end

_vacuum_cfl(dx, dy) = inv(c0 * hypot(inv(dx), inv(dy)))

function _validate_material_cfl(config::FDTDConfig, eps_min::Real)
    if !(eps_min > 0.0 && config.dt <= sqrt(Float64(eps_min)) * _vacuum_cfl(config.dx, config.dy))
        throw(DomainError(eps_min, "time step exceeds the material CFL limit on an updated electric node"))
    end
    return nothing
end

function _validate_single_material_cfl(config::FDTDConfig, eps_inf, deps, tau)
    eps_min = Inf
    for j in 2:config.ny-1, i in 2:config.nx-1
        # An instantaneous pole contributes to the wave-speed permittivity.
        effective = Float64(eps_inf[i,j]) + (tau[i,j] == 0.0 ? Float64(deps[i,j]) : 0.0)
        eps_min = min(eps_min, effective)
    end
    return _validate_material_cfl(config, eps_min)
end

# Field values ahead of a wavefront decay through the subnormal range, and
# subnormal arithmetic is many times slower on x86 processors (3D forward in
# Float32: 2.35x). The 3D processor kernels therefore flush subnormal
# results and inputs unless a coefficient is subnormal or the Float32
# transpose has to reduce its normalized seed. Each thread restores its
# previous mode after the call.
# A flushed region must not wait for other tasks:
# the thread could then run unrelated code in that mode, or the task could
# resume on another thread and restore the wrong one. Threaded steps therefore
# set the mode inside every task. Residuals, misfits and bound checks of the
# drivers keep the caller's mode, since flushed inputs would read a subnormal
# bound such as nextfloat(0.0) as zero and flushed results would lose a misfit
# below floatmin. The block objective accumulates tiny residuals in a scaled sum.
# The switch is a foreign call, so code that Enzyme differentiates must not
# contain it.
@inline function _flush_subnormals(f::F,args::Vararg{Any,N}) where {F,N}
    return _field_mode_3d(f, true, args...)
end

@inline function _field_mode_3d(f::F, flush::Bool, args::Vararg{Any,N}) where {F,N}
    previous = get_zero_subnormals()
    previous == flush || set_zero_subnormals(flush)
    try
        return f(args...)
    finally
        previous == flush || set_zero_subnormals(previous)
    end
end

# In 2D a subnormal magnetic field or polarization can drive a normal
# electric field. Keep the caller's arithmetic for both directions of
# propagation, and flush subnormal values to zero for a subnormal time step.
@inline function _field_mode_2d(f::F, dt::Float64, args::Vararg{Any,N}) where {F,N}
    return issubnormal(dt) ? _flush_subnormals(f, args...) : f(args...)
end

# Nonnegative Float64 values are ordered by their bit patterns. Bisect these
# integers to find the first positive value accepted by the forward arithmetic.
# The validated time step always admits vacuum (effective permittivity one).
function _first_stable_eps(accepts, upper::Float64)
    lo, hi = UInt64(0), reinterpret(UInt64, upper)
    while hi - lo > 1
        mid = lo + ((hi - lo) >> 1)
        if accepts(reinterpret(Float64, mid))
            hi = mid
        else
            lo = mid
        end
    end
    return reinterpret(Float64, hi)
end

# Solve for the effective permittivity before removing any instantaneous pole.
# Near cancellation, many successive eps_inf values round to the same sum.
function _eps_floor_with_pole(required, instantaneous)
    iszero(instantaneous) && return required
    instantaneous >= required && return nextfloat(0.0)
    return _first_stable_eps(e -> e + instantaneous >= required, required)
end

function _stable_eps_floor(configs, instantaneous::Float64=0.0)
    required = maximum(configs) do c
        vacuum = _vacuum_cfl(c.dx, c.dy)
        _first_stable_eps(e -> c.dt <= sqrt(e) * vacuum, 1.0)
    end
    return _eps_floor_with_pole(required, instantaneous)
end

function _validate_param_mask(mask::AbstractMatrix{Bool}, config::FDTDConfig)
    Base.require_one_based_indexing(mask)
    size(mask) == (config.nx, config.ny) ||
        throw(DimensionMismatch("parameter mask must match the simulation grid"))
    any(mask) || throw(ArgumentError("parameter mask must select at least one cell"))
    for j in 1:config.ny
        (mask[1,j] || mask[end,j]) && throw(ArgumentError("outer electric nodes are fixed"))
    end
    for i in 1:config.nx
        (mask[i,1] || mask[i,end]) && throw(ArgumentError("outer electric nodes are fixed"))
    end
    return nothing
end

function _validate_config(config::FDTDConfig)
    nx, ny = config.nx, config.ny
    nx >= 3 || throw(ArgumentError("nx must be at least 3"))
    ny >= 3 || throw(ArgumentError("ny must be at least 3"))
    isfinite(config.dx) && config.dx > 0.0 ||
        throw(ArgumentError("dx must be finite and positive"))
    isfinite(config.dy) && config.dy > 0.0 ||
        throw(ArgumentError("dy must be finite and positive"))
    isfinite(config.dt) && config.dt > 0.0 ||
        throw(ArgumentError("dt must be finite and positive"))
    config.dt <= _vacuum_cfl(config.dx, config.dy) ||
        throw(ArgumentError("dt exceeds the two-dimensional vacuum CFL limit"))
    config.nt > 0 || throw(ArgumentError("nt must be positive"))

    p = config.cpml
    (0 <= p.npml <= (min(nx, ny) - 1) ÷ 2) ||
        throw(ArgumentError("npml must be nonnegative and smaller than half the minimum grid dimension"))
    p.order >= 1 || throw(ArgumentError("CPML order must be positive"))
    isfinite(p.kappa_max) && p.kappa_max >= 1.0 ||
        throw(ArgumentError("CPML kappa_max must be finite and at least 1"))
    isfinite(p.alpha_max) && p.alpha_max >= 0.0 ||
        throw(ArgumentError("CPML alpha_max must be finite and nonnegative"))
    isfinite(p.sigma_fac) &&
        (p.npml == 0 ? p.sigma_fac >= 0.0 : p.sigma_fac > 0.0) ||
        throw(ArgumentError("CPML sigma_fac must be finite and positive when npml > 0"))

    source = config.source
    isfinite(source.fc) && source.fc > 0.0 ||
        throw(ArgumentError("source frequency must be finite and positive"))
    isfinite(source.t0) && source.t0 >= 0.0 ||
        throw(ArgumentError("source delay must be finite and nonnegative"))
    (2 <= source.ix <= nx - 1 && 2 <= source.iy <= ny - 1) ||
        throw(ArgumentError("source must lie on an updated interior E node"))

    length(config.rx_ix) == length(config.rx_iy) ||
        throw(DimensionMismatch("rx_ix and rx_iy must have equal length"))
    isempty(config.rx_ix) && throw(ArgumentError("at least one receiver is required"))
    all(i -> 2 <= i < nx, config.rx_ix) && all(j -> 2 <= j < ny, config.rx_iy) ||
        throw(ArgumentError("receivers must lie on updated interior E nodes"))
    return nothing
end

"""
    FWIResult

Output from full-waveform inversion.

The estimated material maps correspond to the final accepted iterate.
History vectors include iteration 0, so `n_iter` is one less than the length
of `loss_history`.
"""
struct FWIResult
    eps_inf_est::Matrix{Float64}
    deps_est::Matrix{Float64}
    sigma_est::Matrix{Float64}
    loss_history::Vector{Float64}
    grad_norm_history::Vector{Float64}
    loss_data_history::Vector{Float64}
    loss_reg_eps_history::Vector{Float64}
    loss_reg_sigma_history::Vector{Float64}
    step_alpha_history::Vector{Float64}
    line_search_backtracks::Vector{Int}
    n_iter::Int
end

"""
    create_config(; nx, ny, dx, fc, npml=10, src_ix, src_iy, rx_iy,
                  rx_ix_list, nt=0)

Construct an `FDTDConfig` with equal spatial spacings, a time step equal to
0.99 times the two-dimensional vacuum CFL limit, and a source delay of
`1.5 / fc`. When `nt=0`, the step count covers at least three vacuum-domain
crossing times and six source periods.

Returns a validated `FDTDConfig`.
"""
function create_config(;
    nx::Int,
    ny::Int,
    dx::Float64,
    fc::Float64,
    npml::Int = 10,
    src_ix::Int,
    src_iy::Int,
    rx_iy::Int,
    rx_ix_list::Vector{Int},
    nt::Int = 0,
)
    nx >= 3 || throw(ArgumentError("nx must be at least 3"))
    ny >= 3 || throw(ArgumentError("ny must be at least 3"))
    isfinite(dx) && dx > 0.0 || throw(ArgumentError("dx must be finite and positive"))
    isfinite(fc) && fc > 0.0 || throw(ArgumentError("fc must be finite and positive"))
    nt >= 0 || throw(ArgumentError("nt must be nonnegative; use 0 for automatic selection"))
    (0 <= npml <= (min(nx, ny) - 1) ÷ 2) ||
        throw(ArgumentError("npml must be nonnegative and smaller than half the minimum grid dimension"))
    (2 <= src_ix <= nx - 1 && 2 <= src_iy <= ny - 1) ||
        throw(ArgumentError("source must lie on an updated interior E node"))
    2 <= rx_iy < ny || throw(ArgumentError("receiver y index must be interior"))
    isempty(rx_ix_list) && throw(ArgumentError("at least one receiver is required"))
    all(i -> 2 <= i < nx, rx_ix_list) ||
        throw(ArgumentError("receiver x indices must be interior"))

    dy = dx
    # CFL condition for 2D: dt ≤ 1/(c0 * sqrt(1/dx² + 1/dy²))
    dt = 0.99 * _vacuum_cfl(dx, dy)

    # Source delay: 1.5 periods of Ricker wavelet
    t0 = 1.5 / fc

    # Round up so both advertised minimum record lengths are met.
    if nt == 0
        domain_size = max(nx * dx, ny * dy)
        nt = ceil(Int, max(3.0 * domain_size / (c0 * dt), 6.0 / (fc * dt)))
    end

    source = SourceConfig(fc, src_ix, src_iy, t0)
    cpml = CPMLParams(npml=npml)
    rx_iy_vec = fill(rx_iy, length(rx_ix_list))

    # The configuration owns its receiver list, so a caller may reuse the vector for another shot.
    config = FDTDConfig(nx, ny, dx, dy, dt, nt, cpml, source, copy(rx_ix_list), rx_iy_vec)
    _validate_config(config)
    return config
end
