include("trace_fit.jl")

# Keep the original observation until the field is known. A stored rounding
# error alone cannot resolve a tie after a second rounded subtraction.
struct _InclusionSample
    high::Float64
    error::Float64
    value::Real
end
Base.isfinite(y::_InclusionSample) = isfinite(y.high) && isfinite(y.error)
function _receiver_residual(x::Float64, y::_InclusionSample)
    # Exact binary64 observations need no correction. At x == high the
    # stored error already is the correctly rounded residual.
    iszero(y.error) && return x - y.high
    x == y.high && return y.error
    return _receiver_residual(x,y.value)::Float64
end
EnzymeRules.@easy_rule(_receiver_residual(x::Float64,y::_InclusionSample), (1.0,@Constant))
@inline Base.:-(x::Float64, y::_InclusionSample) = _receiver_residual(x,y)

# All five local coefficients vary when both relaxation parameters are active.
@inline function _dispersive_step!(state, coefficients, profiles, config, sample, unused,
                                   layout=_COLUMNS)
    _wave_step!(state, coefficients, profiles, config, sample, coefficients, layout)
end
_native_layout(::typeof(_dispersive_step!)) = (_trace_layout(),)

function _debye_pullback(eps_inf, deps, tau, sigma, dt, bars)
    dc = init_debye_coeffs(eps_inf, deps, tau, sigma, dt, size(eps_inf)...)
    total = 0.0
    @inbounds for k in eachindex(eps_inf)
        total += dc.c1[k]*bars.c1[k] + dc.c2[k]*bars.c2[k] +
                 dc.ca[k]*bars.ca[k] + dc.cb[k]*bars.cb[k] + dc.cp[k]*bars.cp[k]
    end
    return total
end

"""
    debye_gradient(config, observations, waveform, eps_inf, deps, tau, sigma, mask;
                   block_size)

Differentiate a shot with respect to all four single-pole Debye parameters.
The `gradient` named tuple contains vectors in column-major mask order for
`eps_inf`, `deps`, `tau` (derivative per second), and `sigma` (per S/m).
Selected cells must have strictly positive strength and relaxation time.
Non-dispersive or instantaneous cells outside the mask may remain fixed.
Enzyme differentiates the window form of the ADE time step (see below) and
the coefficient map. For under-resolved relaxation it follows the active substep branch. At a
substep-count transition, the two one-sided time derivatives can differ.
The returned misfit, checkpoint schedule, and runtime counters follow
`checkpointed_gradient`: only the coefficients of the window are
differentiated, each window cell records its old field, curl term, old
polarization and new field, and the default `block_size` is that of
`checkpoint_schedule(config, mask; pole_gradients=true)`. An initially empty
`scratch::Vector{Any}` keeps the restart, record and shadow arrays for the next call;
a scratch serves one call at a time, and a call refuses one that another call holds.
"""
function debye_gradient(config::FDTDConfig, observed::Union{Matrix{Float64},Matrix{_InclusionSample}},
                        waveform::Vector{Float64},
                        eps_inf::Matrix{Float64}, deps::Matrix{Float64}, tau::Matrix{Float64},
                        sigma::Matrix{Float64}, mask::BitMatrix;
                        block_size::Union{Nothing,Int}=nothing, scratch=nothing)
    _validate_forward_inputs(config, eps_inf, deps, tau, sigma, waveform)
    _validate_param_mask(mask,config)
    size(observed) == (config.nt,length(config.rx_ix)) ||
        throw(DimensionMismatch("observed receiver traces do not match the shot"))
    all(isfinite,observed) || throw(ArgumentError("observed receiver traces must be finite"))
    @inbounds for k in eachindex(mask)
        if mask[k] && !(deps[k] > 0 && tau[k] > 0)
            throw(DomainError((deps[k],tau[k]), "four-parameter gradients require an active pole in each selected cell"))
        end
    end
    _claim_scratch(scratch)
    try
        schedule = checkpoint_schedule(config, mask; block_size, pole_gradients=true)
        dc = _forward_coefficients(config, eps_inf, deps, tau, sigma)
        # All five coefficients are differentiated in the window (kind :poles).
        coefficients = (; dc.ca, dc.cb, dc.cp, dc.c1, dc.c2)
        return _scaled_ad_gradient(waveform, schedule) do high_seed
            state, profiles = _ad_workspace(config, scratch)
            blocks = _ad_sweep(state, coefficients, nothing, profiles, config, waveform, observed, mask,
                               schedule, scratch; kind=Val(:poles), high_seed)
            (e,d,t,s),active,bars = _pullback_inputs(mask,(eps_inf,deps,tau,sigma),blocks.dmaterial)
            ge, gd, gt, gs = zero(e), zero(d), zero(t), zero(s)
            Enzyme.autodiff(Enzyme.Reverse, _debye_pullback, Enzyme.Active,
                            Enzyme.Duplicated(e,ge), Enzyme.Duplicated(d,gd),
                            Enzyme.Duplicated(t,gt), Enzyme.Duplicated(s,gs),
                            Enzyme.Const(config.dt), Enzyme.Const(bars))
            selected(a) = active === mask ? a[mask] : vec(a)
            gradient = (eps_inf=selected(ge), deps=selected(gd), tau=selected(gt), sigma=selected(gs))
            if blocks.shift != 0
                for g in gradient
                    g .*= ldexp(1.0, -blocks.shift)
                end
            end
            return gradient, blocks
        end
    finally
        _release_scratch(scratch)
    end
end

include("inclusion.jl")
