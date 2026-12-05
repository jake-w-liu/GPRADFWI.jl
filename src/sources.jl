# sources.jl: Source waveforms for GPR simulation
#
# Time convention: e^{+iωt}

"""
    ricker_wavelet(t, fc, t0)

Ricker wavelet (second derivative of Gaussian) centered at time `t0`
with center frequency `fc`.

    s(t) = (1 - 2π²fc²(t-t0)²) exp(-π²fc²(t-t0)²)
"""
function ricker_wavelet(t::Float64, fc::Float64, t0::Float64)
    tau = t - t0
    half_omega = π * fc
    arg = (isfinite(half_omega) ? half_omega * tau : π * (fc * tau))^2
    # Beyond this point the polynomial times the Gaussian rounds to zero.
    # Near the end of the tail, the exponential alone can underflow first.
    arg > 800.0 && return -0.0
    arg > 700.0 && return -exp(log(2.0 * arg - 1.0) - arg)
    return (1.0 - 2.0 * arg) * exp(-arg)
end

"""
    create_source(config::FDTDConfig)

Pre-compute the source time series for all time steps.
The Ricker drive is sampled at `(n - 0.5) * config.dt`, midway between
successive electric fields. The 2D solver adds the drive divided by cell
area to the right-hand side of Ampère's update. A positive sample therefore
represents impressed line current in the negative z direction. Returns a
`Vector{Float64}` of length `config.nt`.
"""
function create_source(config::FDTDConfig)
    _validate_config(config)
    src = Vector{Float64}(undef, config.nt)
    for n in 1:config.nt
        t = (n - 0.5) * config.dt  # half-step offset for Ez update
        src[n] = ricker_wavelet(t, config.source.fc, config.source.t0)
    end
    return src
end
