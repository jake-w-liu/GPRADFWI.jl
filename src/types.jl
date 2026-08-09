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
Non-dispersive medium (Debye with deps=0, tau=0).
"""
function SimpleMedium(; eps_r=1.0, sigma=0.0)
    return DebyeMedium(eps_r, 0.0, 0.0, sigma)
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
    config.nt > 0 || throw(ArgumentError("nt must be positive"))

    p = config.cpml
    (0 <= p.npml && 2 * p.npml < min(nx, ny)) ||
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
    all(i -> 1 <= i <= nx, config.rx_ix) ||
        throw(ArgumentError("receiver x index is outside 1:$nx"))
    all(j -> 1 <= j <= ny, config.rx_iy) ||
        throw(ArgumentError("receiver y index is outside 1:$ny"))
    return nothing
end

"""
    GPRSetup

Complete GPR simulation setup including domain geometry and material model.
"""
struct GPRSetup
    config::FDTDConfig
    # Material maps (nx × ny): parameterize by eps_inf, deps, tau, sigma
    eps_inf_map::Matrix{Float64}
    deps_map::Matrix{Float64}
    tau_map::Matrix{Float64}
    sigma_map::Matrix{Float64}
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
    (0 <= npml && 2 * npml < min(nx, ny)) ||
        throw(ArgumentError("npml must be nonnegative and smaller than half the minimum grid dimension"))
    (2 <= src_ix <= nx - 1 && 2 <= src_iy <= ny - 1) ||
        throw(ArgumentError("source must lie on an updated interior E node"))
    1 <= rx_iy <= ny || throw(ArgumentError("receiver y index is outside 1:$ny"))
    isempty(rx_ix_list) && throw(ArgumentError("at least one receiver is required"))
    all(i -> 1 <= i <= nx, rx_ix_list) ||
        throw(ArgumentError("receiver x index is outside 1:$nx"))

    dy = dx
    # CFL condition for 2D: dt ≤ 1/(c0 * sqrt(1/dx² + 1/dy²))
    dt = 0.99 / (c0 * sqrt(1.0 / dx^2 + 1.0 / dy^2))

    # Source delay: 1.5 periods of Ricker wavelet
    t0 = 1.5 / fc

    # Auto time steps if not specified: enough for wave to traverse domain twice
    if nt == 0
        domain_size = max(nx * dx, ny * dy)
        nt = round(Int, 3.0 * domain_size / (c0 * dt))
        nt = max(nt, round(Int, 6.0 / (fc * dt)))  # at least 6 periods
    end

    source = SourceConfig(fc, src_ix, src_iy, t0)
    cpml = CPMLParams(npml=npml)
    rx_iy_vec = fill(rx_iy, length(rx_ix_list))

    config = FDTDConfig(nx, ny, dx, dy, dt, nt, cpml, source, rx_ix_list, rx_iy_vec)
    _validate_config(config)
    return config
end
