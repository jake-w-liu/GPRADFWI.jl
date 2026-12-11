include("trace_fit.jl")

# All five local coefficients vary when both relaxation parameters are active.
@inline function _dispersive_step!(state, coefficients, profiles, config, sample, unused)
    _wave_step!(state, coefficients, profiles, config, sample, coefficients)
end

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
Enzyme differentiates both the full ADE time step and its coefficient map.
For under-resolved relaxation it follows the active substep branch. At a
substep-count transition, the two one-sided time derivatives can differ.
The returned misfit, checkpoint schedule, and runtime counters are those of
the multipole `checkpointed_gradient`: Enzyme differentiates the production
step, and the default `block_size` is `round(sqrt(nt/1.8))` (see
[`checkpoint_schedule`](@ref)). An initially empty `scratch::Vector{Any}`
keeps the restart and shadow arrays for the next call.
"""
function debye_gradient(config::FDTDConfig, observed::Matrix{Float64}, waveform::Vector{Float64},
                        eps_inf::Matrix{Float64}, deps::Matrix{Float64}, tau::Matrix{Float64},
                        sigma::Matrix{Float64}, mask::BitMatrix;
                        block_size::Int=_default_block_size(config.nt), scratch=nothing)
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
    schedule = checkpoint_schedule(config; block_size)
    dc = _forward_coefficients(config, eps_inf, deps, tau, sigma)
    coefficients = (; dc.c1, dc.c2, dc.ca, dc.cb, dc.cp)
    state, profiles = _wave_workspace(config)
    blocks = _checkpoint_blocks(_dispersive_step!, state, coefficients, nothing, profiles,
                                config, waveform, observed, schedule, scratch)
    ge, gd, gt, gs = zero(eps_inf), zero(deps), zero(tau), zero(sigma)
    Enzyme.autodiff(Enzyme.Reverse, _debye_pullback, Enzyme.Active,
                    Enzyme.Duplicated(eps_inf,ge), Enzyme.Duplicated(deps,gd),
                    Enzyme.Duplicated(tau,gt), Enzyme.Duplicated(sigma,gs),
                    Enzyme.Const(config.dt), Enzyme.Const(blocks.dmaterial))
    gradient = (eps_inf=ge[mask], deps=gd[mask], tau=gt[mask], sigma=gs[mask])
    foreach(_checked_material_gradient,gradient)
    return (; blocks.misfit, gradient, schedule, blocks.stats)
end

include("inclusion.jl")
