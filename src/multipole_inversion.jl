function _pack_cells(a::Array{Float64,3}, cells)
    np = size(a,3)
    return reshape(reshape(a,:,np)[cells,:],length(cells),1,np)
end
_pack_cells(m::MultiPoleDebyeMedium, cells) =
    MultiPoleDebyeMedium(_pack_cells(m.deps,cells),_pack_cells(m.tau,cells))

function _multipole_material_pairing(x, eps_bg, medium, sigma_bg, mask, kind, dt, dmaterial)
    eps_inf, sigma = _unpack_material_maps(x, eps_bg, sigma_bg, mask, kind)
    dc = init_multipole_coeffs(eps_inf, medium, sigma, dt, size(eps_inf)...)
    value = 0.0
    @inbounds for i in eachindex(dc.ca)
        value += dc.ca[i]*dmaterial.ca[i] + dc.cb[i]*dmaterial.cb[i]
    end
    @inbounds for i in eachindex(dc.cp)
        value += dc.cp[i]*dmaterial.cp[i]
    end
    return value
end

"""
    checkpointed_gradient(x, config, obs, waveform, eps_bg, medium, sigma_bg, mask,
                          kind=:eps_inf; block_size, scratch, traces)

Checkpointed compiler AD for any positive number of Debye poles. Every
boundary includes all polarization fields and all CPML memories. The public
return fields and parameter packing match the single-pole overload. Gradients
are with respect to `:eps_inf`, `:sigma` or interleaved `:both` while the pole
strengths and times remain fixed. As in the single-pole method, only the
coefficients of the window are differentiated, each window cell records its old
field, curl term and old polarizations, and the default `block_size` is that of
`checkpoint_schedule(config, mask; npoles)`. `scratch` keeps restart, record and
shadow arrays for the next call; it serves one call at a time. An `nt × nreceiver`
matrix `traces` receives the receiver traces of the forward part, equal to those of
`run_forward_multipole!` bit for bit. The output matrix must have separate
storage from the inputs.
"""
function checkpointed_gradient(x::Vector{Float64}, config::FDTDConfig, obs::Matrix{Float64},
                               waveform::Vector{Float64}, eps_bg::Matrix{Float64},
                               medium::MultiPoleDebyeMedium, sigma_bg::Matrix{Float64},
                               mask::BitMatrix, kind::Symbol=:eps_inf;
                               block_size::Union{Nothing,Int}=nothing, scratch=nothing,
                               traces::Union{Nothing,Matrix{Float64}}=nothing)
    _validate_objective_inputs(x, config, obs, waveform, eps_bg, @view(medium.deps[:,:,1]),
                               @view(medium.tau[:,:,1]), sigma_bg, mask, kind)
    _validate_traces(traces, config, x, obs, waveform, eps_bg, medium.deps, medium.tau, sigma_bg)
    _claim_scratch(scratch)
    try
        nx, ny = config.nx, config.ny
        npoles = size(medium.deps, 3)
        schedule = checkpoint_schedule(config, mask; block_size, npoles)
        eps_inf, sigma = _unpack_material_maps(x, eps_bg, sigma_bg, mask, kind; borrow_fixed=true)
        # Validate the material values (in the coefficients) before the stability check.
        dc = init_multipole_coeffs(eps_inf, medium, sigma, config.dt, nx, ny)
        _validate_material_cfl(config, minimum(@view eps_inf[2:nx-1, 2:ny-1]))
        return _scaled_ad_gradient(waveform, schedule) do high_seed
            state, profiles = _ad_workspace(config, scratch, (nx, ny, npoles))
            material = (; dc.ca, dc.cb, dc.cp)
            polarization = _multipole_polarization(dc)
            blocks = _ad_sweep(state, material, polarization, profiles, config, waveform, obs, mask,
                               schedule, scratch; kind=Val(npoles), step=_multipole_step!, traces, high_seed)
            (e,m,s),active,bars = _pullback_inputs(mask,(eps_bg,medium,sigma_bg),blocks.dmaterial)
            gradient = zeros(length(x))
            Enzyme.autodiff(Enzyme.Reverse, _multipole_material_pairing, Enzyme.Active,
                            Enzyme.Duplicated(x, gradient), Enzyme.Const(e), Enzyme.Const(m),
                            Enzyme.Const(s), Enzyme.Const(active), Enzyme.Const(kind),
                            Enzyme.Const(config.dt), Enzyme.Const(bars))
            blocks.shift == 0 || (gradient .*= ldexp(1.0, -blocks.shift))
            return gradient, blocks
        end
    finally
        _release_scratch(scratch)
    end
end

"""
    run_fwi_multipole(configs, observations, waveforms, eps_init, medium, sigma, mask;
                      lower_bound=1.0, upper_bound=25.0, lambda=0.0,
                      max_iter=30, verbose=true, callback=nothing,
                      backend=nothing, precision, gradient_backend,
                      block_size=nothing, batch_size=1, keep_forward_bytes=4*2^30)

Estimate one high-frequency relative permittivity per selected cell from all
shots in a multi-pole Debye survey. Each shot can use its own source, receivers,
sampling interval and duration on the common spatial grid. Pole strengths,
relaxation times and conductivity remain fixed. The objective is the summed
half-squared waveform residual plus `lambda` times the squared differences
between adjacent selected cells. The bounded L-BFGS update uses a compiler-
generated reverse derivative of the full multi-pole forward model per shot.
The default Float64 CPU path uses block checkpointing; `gradient_backend=:enzyme`
selects a direct store-all reference. Each extreme waveform gets the same
reverse seed adjustment as in [`run_fwi_multisource`](@ref).
With a device `backend`, the default is
its explicit adjoint at the requested precision.

The named tuple contains `eps_inf_est`, the fixed `medium` and `sigma`, the
accepted physical parameter vector `x`, `n_iter`, and the same iteration
histories as `run_fwi_multisource`. Neither the initial map nor the acquisition
is modified. CPU AD processes one shot at a time. On a device, `batch_size`
limits the number of simultaneous shot trajectories.

With one shot thread and sufficient storage, the `:checkpointed` gradients run
at the start and on predicted first-trial acceptances, as in
`run_fwi_multisource`. After a rejection, first trials use forward solves
until one is accepted. On trials with gradients, the misfit comes from
the receiver traces of their forward parts, which equal those of the forward
solves bit for bit, and an accepted first trial saves one forward solve per shot.
The traces and the gradient count against `keep_forward_bytes`; with
`keep_forward_bytes=0` every objective evaluation solves the forward problems.
Neither choice changes the iterates.
"""
function run_fwi_multipole(input_configs::AbstractVector{FDTDConfig},
                           input_observations::AbstractVector{Matrix{Float64}},
                           input_waveforms::AbstractVector{Vector{Float64}},
                           input_eps_init::Matrix{Float64}, input_medium::MultiPoleDebyeMedium,
                           input_sigma::Matrix{Float64}, input_mask::BitMatrix;
                           lower_bound::Float64=1.0, upper_bound::Float64=25.0,
                           lambda::Float64=0.0, max_iter::Int=30,
                           verbose::Bool=true, callback=nothing,
                           backend=nothing, precision::Type=_field_precision(backend), batch_size::Int=1,
                           gradient_backend::Symbol=isnothing(backend) ? :checkpointed : :adjoint,
                           block_size::Union{Nothing,Int}=nothing,
                           keep_forward_bytes::Integer=4 * 2^30)
    Base.require_one_based_indexing(input_configs, input_observations, input_waveforms)
    configs, observations, waveforms =
        _inversion_survey(callback, input_configs, input_observations, input_waveforms)
    maps = (input_eps_init, input_sigma, input_mask)
    eps_init, sigma, mask = isnothing(callback) ? maps : map(copy, maps)
    medium = isnothing(callback) ? input_medium :
             MultiPoleDebyeMedium(copy(input_medium.deps), copy(input_medium.tau))
    isempty(configs) && throw(ArgumentError("at least one source is required"))
    length(observations) == length(waveforms) == length(configs) ||
        throw(DimensionMismatch("each source needs one observed gather and one waveform"))
    isfinite(lambda) && lambda >= 0 || throw(ArgumentError("lambda must be finite and nonnegative"))
    isfinite(lower_bound) && isfinite(upper_bound) && 0 < lower_bound <= upper_bound ||
        throw(ArgumentError("permittivity bounds must be finite, positive and ordered"))
    max_iter >= 0 || throw(ArgumentError("max_iter must be nonnegative"))
    keep_forward_bytes >= 0 || throw(ArgumentError("keep_forward_bytes must be nonnegative"))
    batch_size > 0 && (backend !== nothing || batch_size == 1) ||
        throw(ArgumentError("a batch size greater than one requires a kernel backend"))
    if backend === nothing && precision !== Float64
        throw(ArgumentError("the compiler AD path requires Float64"))
    end
    if backend === nothing
        gradient_backend in (:enzyme, :checkpointed) ||
            throw(ArgumentError("choose :enzyme or :checkpointed on the CPU"))
    else
        gradient_backend === :adjoint ||
            throw(ArgumentError("device inversion requires the device adjoint"))
    end
    isnothing(block_size) || (gradient_backend === :checkpointed && block_size > 0) ||
        throw(ArgumentError("a positive block_size applies only to :checkpointed AD"))
    first_config = first(configs)
    _validate_param_mask(mask, first_config)
    for (config, data, source) in zip(configs, observations, waveforms)
        (config.nx, config.ny, config.dx, config.dy) ==
            (first_config.nx, first_config.ny, first_config.dx, first_config.dy) ||
            throw(DimensionMismatch("all sources must share the same spatial grid"))
        _validate_forward_inputs(config, eps_init, @view(medium.deps[:, :, 1]),
                                 @view(medium.tau[:, :, 1]), sigma, source)
        size(data) == (config.nt, length(config.rx_ix)) ||
            throw(DimensionMismatch("observed gather must have one column per receiver and one row per step"))
        all(isfinite, data) || throw(ArgumentError("observations must be finite"))
    end

    x0 = eps_init[mask]
    all(v -> lower_bound <= v <= upper_bound, x0) ||
        throw(DomainError(x0, "initial parameters must lie within the requested bounds"))
    idx_map = iszero(lambda) ? nothing : _build_idx_map(mask)
    function survey(x, with_gradient)
        return device_survey(backend, x, configs, observations, waveforms, eps_init,
                             medium, sigma, mask, :eps_inf; precision, batch_size,
                             gradient=with_gradient)
    end
    # The checkpointed gradients of the first trials (`_ADFirstTrial`), on one thread.
    ad_trials = gradient_backend === :checkpointed && backend === nothing && _shot_pool()[2] == 1 &&
        _ad_first_trial_bytes(configs, length(x0)) <= keep_forward_bytes ? _ADFirstTrial(configs) : nothing
    scratch = Any[]  # block boundaries and shadows shared by all shots
    function data_misfit(x)
        backend === nothing || return survey(x, false).misfit
        if ad_trials !== nothing
            misfit = _ad_first_trial_misfit!(ad_trials, x, observations) do k, traces
                checkpointed_gradient(x, configs[k], observations[k], waveforms[k], eps_init, medium,
                                      sigma, mask; block_size, scratch, traces).gradient
            end
            misfit === nothing || return misfit
        end
        return _native_survey_misfit(run_forward_multipole!, x, configs, observations, waveforms,
                                     eps_init, (medium,), sigma, mask, :eps_inf)
    end
    function terms(x)
        data = data_misfit(x)
        reg = iszero(lambda) ? 0.0 : _weighted_penalty(lambda, x, idx_map, mask)
        return (total=data + reg, data=data, reg_eps=reg, reg_sigma=0.0)
    end
    function data_gradient(x)
        backend === nothing || return survey(x, true).gradient
        if ad_trials !== nothing
            stored = _ad_first_trial_gradient!(ad_trials, x)
            stored === nothing || return stored
        end
        g = zeros(length(x))
        for k in eachindex(configs)
            if gradient_backend === :checkpointed
                config = configs[k]
                g .+= checkpointed_gradient(x, config, observations[k], waveforms[k],
                                            eps_init, medium, sigma, mask; block_size, scratch).gradient
            else
                # Compiled only when this backend runs (see `_uninferred`).
                _uninferred(_add_enzyme_shot!)(g, multipole_forward_misfit_eps, x, configs[k],
                                               observations[k], waveforms[k], eps_init, medium, sigma, mask)
            end
        end
        return g
    end
    function gradient(x)
        g = data_gradient(x)
        if !iszero(lambda)
            _add_smoothness!(g, lambda, x, idx_map, mask)
        end
        return g
    end
    cfl_bound = lower_bound >= 1.0 ? lower_bound : _stable_eps_floor(configs)
    result = _projected_lbfgs(terms, gradient, x0, fill(max(lower_bound, cfl_bound), length(x0)),
                              fill(upper_bound, length(x0)); max_iter, verbose, callback)
    estimate = copy(eps_init)
    estimate[mask] = result.x
    # The result owns its maps: a caller may go on to change its own inputs.
    return (; result..., eps_inf_est=estimate,
            medium=MultiPoleDebyeMedium(copy(medium.deps), copy(medium.tau)), sigma=copy(sigma),
            n_iter=length(result.loss_history) - 1)
end
