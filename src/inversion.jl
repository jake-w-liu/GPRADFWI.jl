# inversion.jl: FWI gradient computation (AD + finite-difference) and optimization
#
# Model gradients can be computed with Enzyme, the matched discrete adjoint,
# or bounded finite differences.

using Enzyme

# Integer differences can wrap, and even a representable rational slope
# can overflow at the subtraction. Round only after forming the quotient.
function _fd_secant(fa::Union{Integer,Rational}, fb::Union{Integer,Rational}, a, b)
    Q = Rational{BigInt}
    return _round_receiver_ratio((Q(fb) - Q(fa)) / (Q(b) - Q(a)))
end

@inline function _fd_secant(fa, fb, a, b)
    df, dx = fb - fa, b - a
    if isinf(df) || isinf(dx)
        return (fb / 2 - fa / 2) / (b / 2 - a / 2)
    end
    return df / dx
end

"""
    fd_gradient(f, x; h=1e-5, lower=nothing, upper=nothing, scales=nothing)

Compute gradient of scalar function `f(x)` via central finite differences.
Reference implementation for validating AD gradients.

The interior step is `h * max(abs(x[i]), 1)` by default, or `h * scales[i]`
for supplied positive physical parameter scales. At bounds the method takes
second-order one-sided differences, or a secant when the interval contains only
two representable values. Fixed coordinates have zero projected derivative.
"""
function fd_gradient(f::Function, x::Vector{Float64}; h::Float64=1e-5,
                     lower=nothing, upper=nothing, scales=nothing)
    isfinite(h) && h > 0.0 || throw(ArgumentError("finite-difference step h must be finite and positive"))
    n = length(x)
    grad = Vector{Float64}(undef, n)
    for bound in (lower, upper)
        isnothing(bound) || axes(bound) == axes(x) ||
            throw(DimensionMismatch("finite-difference bounds must match x"))
    end
    if !isnothing(scales)
        axes(scales) == axes(x) || throw(DimensionMismatch("finite-difference scales must match x"))
        all(s -> isfinite(s) && s > 0, scales) ||
            throw(ArgumentError("finite-difference scales must be finite and positive"))
    end
    trial = copy(x)
    base = nothing
    for i in 1:n
        lo = isnothing(lower) ? -Inf : lower[i]
        hi_bound = isnothing(upper) ? Inf : upper[i]
        isfinite(x[i]) && lo <= x[i] <= hi_bound ||
            throw(DomainError(x[i], "parameter must be finite and within bounds"))
        if lo == hi_bound
            grad[i] = 0.0
            continue
        end
        hi = h * (isnothing(scales) ? max(abs(x[i]), 1.0) : scales[i])
        a, b = _fd_points(x[i], hi, lo, hi_bound)
        trial[i] = a
        fa = f(trial)
        if a < x[i] < b
            trial[i] = b
            fb = f(trial)
            left, right = x[i] - a, b - x[i]
            if left == right
                grad[i] = _fd_secant(fa, fb, a, b)
            else
                isnothing(base) && (base = f(x))
                # Linear interpolation of the two secants is exact for a
                # quadratic even when opposite ULPs at x have unequal widths.
                sl = _fd_secant(fa, base, a, x[i])
                sr = _fd_secant(base, fb, x[i], b)
                p, q, r = left <= right ? (sl, sr, left/right) : (sr, sl, right/left)
                weighted = p + r * q
                grad[i] = isfinite(weighted) ? weighted / (1 + r) :
                                              p / (1 + r) + (r / (1 + r)) * q
            end
        else
            isnothing(base) && (base = f(x))
            slope_a = _fd_secant(base, fa, x[i], a)
            grad[i] = slope_a
            if a != b
                trial[i] = b
                slope_b = _fd_secant(base, f(trial), x[i], b)
                grad[i] += (a - x[i]) / (b - a) * (slope_a - slope_b)
            end
        end
        trial[i] = x[i]
    end
    return grad
end

function _float32_fd_scales(x, configs, eps_inf, deps, tau, mask, kind)
    scales = max.(abs.(x), 1.0)
    kind === :eps_inf && return scales
    # A shot with nominal angular frequency ω has displacement-current scale
    # ω ε₀ Re[ε(ω)] in S/m. RMS frequency preserves the mean squared frequency
    # of the shots in the unweighted sum of squared receiver residuals.
    peak_frequency = maximum(c -> c.source.fc, configs)
    mean_square = sum(c -> (c.source.fc / peak_frequency)^2, configs) / length(configs)
    frequency = peak_frequency * sqrt(mean_square)
    omega_eps0 = (2pi * eps0) * frequency
    stride = _parameter_stride(kind)
    for (k, cell) in enumerate(findall(mask))
        sigma_index = stride * k
        ei = kind === :both ? x[sigma_index-1] : eps_inf[cell]
        omega_tau = 2pi * (frequency * tau[cell])
        storage_permittivity = ei + deps[cell] / (1 + omega_tau^2)
        scales[sigma_index] = max(abs(x[sigma_index]), omega_eps0 * storage_permittivity)
    end
    return scales
end

# A scalar output buffer lets Enzyme start the reverse sweep with a
# supplied cotangent without multiplying the value returned by f.
function _ad_value!(value, f, x)
    value[] = f(x)::Float64
    return nothing
end

"""
    ad_gradient(f, x; seed_exponent=0)

Compute the gradient of the scalar function `f(x)` with one Enzyme reverse-mode
call. Arrays and other inputs captured by `f` are held constant.

For a `Float64` objective, `seed_exponent=k` seeds the reverse pass with
`2^k` and rescales the gradient by `2^(-k)`. Both factors must be normal
(`-1022 ≤ k ≤ 1022`). The value of `f` is unchanged. Choose the seed from
known derivative scales. For example, try `k=128` for a quadratic waveform
loss with a drive near `1e-157`, or `k=-128` near `1e146`.

A nonfinite gradient raises `DomainError`. A finite result cannot rule out
underflow in intermediate derivatives. The default uses a unit seed and
never estimates a scale from the function value or retries the call.
"""
function ad_gradient(f::F, x::Vector{Float64}; seed_exponent::Int=0) where {F<:Function}
    -1022 <= seed_exponent <= 1022 ||
        throw(ArgumentError("seed_exponent must be between -1022 and 1022"))
    iszero(seed_exponent) ||
        return _uninferred(_seeded_ad_gradient)(f, x, seed_exponent)::Vector{Float64}
    dx = zeros(length(x))
    Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active, Enzyme.Duplicated(x, dx))
    return _finite_ad_gradient(dx)
end

# `ad_gradient` with the nonunit seed `2^seed_exponent`.
function _seeded_ad_gradient(f::F, x, seed_exponent) where {F}
    dx = zeros(length(x))
    value = Enzyme.Duplicated(Ref(0.0), Ref(ldexp(1.0, seed_exponent)))
    Enzyme.autodiff(Enzyme.Reverse, _ad_value!, Enzyme.Const, value,
                    Enzyme.Const(f), Enzyme.Duplicated(x, dx))
    dx .*= ldexp(1.0, -seed_exponent)
    return _finite_ad_gradient(dx)
end

function _finite_ad_gradient(dx)
    all(isfinite, dx) || throw(DomainError(extrema(dx), "nonfinite Enzyme gradient"))
    return dx
end

# Only the new shot may carry a nonunit seed. Use the checkpoint sweep's
# margins for products of a field and a residual in the coefficient pullback.
# The derivatives with scaled seeds are compiled when a waveform needs them.
function _add_enzyme_shot!(g, f::F, x, config, obs, wave, args::Vararg{Any,N}) where {F,N}
    peak = maximum(abs, wave)
    shift = 0 < peak < 0x1p-450 ? 128 : peak > 0x1p450 ? -128 : 0
    extra = _line_current_seed(config, peak, obs)
    extra > 0 && (shift = max(shift, extra))
    first_drive = findfirst(!iszero, wave)
    loss(z) = f(z, config, obs, wave, args...)
    # A drive can reach another cell much weaker than it left the source.
    # When reducing the seed, protect any pulse with time to propagate.
    if first_drive !== nothing && ((shift < 0 && first_drive < length(wave)) ||
                                  (shift == 0 && abs(wave[first_drive]) < 0x1p-450))
        _uninferred(_add_two_seed_shot!)(g, loss, x, shift)
    elseif iszero(shift)
        Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active, Enzyme.Duplicated(x, g),
                        Enzyme.Const(config), Enzyme.Const(obs), Enzyme.Const(wave),
                        map(Enzyme.Const, args)...)
    else
        g .+= _uninferred(_seeded_ad_gradient)(loss, x, shift)::Vector{Float64}
    end
    return g
end

# One reverse call with the seeds 2^128 and 2^shift. Each component uses the
# larger seed when finite.
function _add_two_seed_shot!(g, loss::L, x, shift) where {L}
    high, low = zeros(length(x)), zeros(length(x))
    seeds = Enzyme.BatchDuplicated(Ref(0.0), (Ref(0x1p128), Ref(ldexp(1.0, shift))))
    Enzyme.autodiff(Enzyme.Reverse, _ad_value!, Enzyme.Const, seeds, Enzyme.Const(loss),
                    Enzyme.BatchDuplicated(x, (high, low)))
    factor = ldexp(1.0, -shift)
    @. g += ifelse(isfinite(high), high * 0x1p-128, low * factor)
    return g
end

function _projected_gradient_norm(x::Vector{Float64}, grad::Vector{Float64},
                                  lower::Vector{Float64}, upper::Vector{Float64}, active=nothing)
    length(x) == length(grad) == length(lower) == length(upper) ||
        throw(DimensionMismatch("projected-gradient vectors must have equal lengths"))
    projected_norm = 0.0
    for k in eachindex(x, grad, lower, upper)
        gk = grad[k]
        blocked = (lower[k] == upper[k]) || (x[k] <= lower[k] && gk > 0.0) ||
                  (x[k] >= upper[k] && gk < 0.0)
        isnothing(active) || (active[k] = blocked)
        blocked || (projected_norm = hypot(projected_norm, gk))
    end
    return projected_norm
end

function _invoke_iterate_callback(callback, iteration::Int, x::Vector{Float64},
                                  loss_total::Float64, loss_data::Float64,
                                  loss_reg_eps::Float64, loss_reg_sigma::Float64,
                                  grad_norm::Float64, step_alpha::Float64,
                                  backtracks::Int)
    callback === nothing && return nothing
    callback((iteration=iteration,
              params=copy(x),
              loss_total=loss_total,
              loss_data=loss_data,
              loss_reg_eps=loss_reg_eps,
              loss_reg_sigma=loss_reg_sigma,
              grad_norm=grad_norm,
              step_alpha=step_alpha,
              backtracks=backtracks))
    return nothing
end

"""
    _build_idx_map(param_mask)

Build a mapping from 2D grid coordinates to flat parameter vector indices.
Returns a matrix of the same size as `param_mask`, where entry (i,j) gives
the 1-based index into the flat vector `x`, or 0 if (i,j) is not inverted.
"""
function _build_idx_map(param_mask::AbstractMatrix{Bool}, ::Type{T}=Int) where {T<:Integer}
    nx, ny = size(param_mask)
    idx_map = zeros(T, nx, ny)
    k = 0
    for j in 1:ny, i in 1:nx
        if param_mask[i, j]
            k += 1
            idx_map[i, j] = k
        end
    end
    return idx_map
end

"""
    tikhonov_penalty(x, idx_map, param_mask; stride=1, param_idx=1)

Compute the Tikhonov (first-order smoothness) penalty:
    R(m) = Σ_{adjacent (i,j),(i',j')} (m_i - m_j)²
using forward differences in both grid directions.

For multi-parameter cells (stride > 1), `param_idx` selects which parameter
within each cell to penalize (1 = first parameter, 2 = second, etc.).
The flat vector is assumed to have `stride` entries per cell, with the
`param_idx`-th entry at position `(cell_index - 1) * stride + param_idx`.
"""
function tikhonov_penalty(x::Vector{T}, idx_map::Matrix{Int},
                          param_mask::BitMatrix;
                          stride::Int=1, param_idx::Int=1) where {T<:Union{Float64,BigFloat}}
    nx, ny = size(param_mask)
    penalty = zero(T)
    for j in 1:ny, i in 1:nx
        if !param_mask[i, j]
            continue
        end
        flat_i = (idx_map[i, j] - 1) * stride + param_idx
        xi = x[flat_i]
        # Forward difference in i-direction
        if i < nx && param_mask[i+1, j]
            flat_ip = (idx_map[i+1, j] - 1) * stride + param_idx
            penalty += (x[flat_ip] - xi)^2
        end
        # Forward difference in j-direction
        if j < ny && param_mask[i, j+1]
            flat_jp = (idx_map[i, j+1] - 1) * stride + param_idx
            penalty += (x[flat_jp] - xi)^2
        end
    end
    return penalty
end

"""
    tikhonov_gradient(x, idx_map, param_mask; stride=1, param_idx=1)

Compute the gradient of the Tikhonov penalty with respect to `x`.
This is the discrete negative Laplacian (graph Laplacian) applied to the
parameter field.

For multi-parameter cells (stride > 1), see `tikhonov_penalty` for layout.
"""
function tikhonov_gradient(x::Vector{T}, idx_map::Matrix{Int},
                           param_mask::BitMatrix;
                           stride::Int=1, param_idx::Int=1) where {T<:Union{Float64,BigFloat}}
    nx, ny = size(param_mask)
    grad = zeros(T,length(x))
    for j in 1:ny, i in 1:nx
        if !param_mask[i, j]
            continue
        end
        flat_i = (idx_map[i, j] - 1) * stride + param_idx
        xi = x[flat_i]
        # Forward difference in i-direction
        if i < nx && param_mask[i+1, j]
            flat_ip = (idx_map[i+1, j] - 1) * stride + param_idx
            diff = x[flat_ip] - xi
            grad[flat_i]  -= 2.0 * diff
            grad[flat_ip] += 2.0 * diff
        end
        # Forward difference in j-direction
        if j < ny && param_mask[i, j+1]
            flat_jp = (idx_map[i, j+1] - 1) * stride + param_idx
            diff = x[flat_jp] - xi
            grad[flat_i]  -= 2.0 * diff
            grad[flat_jp] += 2.0 * diff
        end
    end
    return grad
end

# Keep the ordinary sum and its rounding. Only repeat it in a wider range
# when a square or a sum leaves Float64 before its weight is applied.
function _weighted_penalty(weight, x, idx, mask; stride=1, param_idx=1)
    value = tikhonov_penalty(x, idx, mask; stride, param_idx)
    # Each selected cell contributes at most two edges. A normal total
    # near the underflow boundary can still miss many rounded squares.
    tiny = value < 2floatmin(Float64) * (length(x) ÷ stride)
    if !isfinite(value) || (tiny && any(i -> x[i] != x[param_idx], param_idx+stride:stride:length(x)))
        return setprecision(BigFloat,max(128,precision(BigFloat))) do
            Float64(weight * tikhonov_penalty(big.(x), idx, mask; stride, param_idx))
        end
    end
    return weight * value
end

function _add_smoothness!(g, weight, x, idx, mask; stride=1, param_idx=1)
    grad = tikhonov_gradient(x, idx, mask; stride, param_idx)
    if weight < 1 && !all(isfinite, grad)
        wide = tikhonov_gradient(big.(x), idx, mask; stride, param_idx)
        g .+= Float64.(weight .* wide)
    else
        g .+= weight .* grad
    end
    return g
end

@inline function _damping(weight, difference)
    iszero(weight) && return 0.0
    square = difference^2
    return floatmin(Float64) <= square < Inf ? weight * square : (weight * difference) * difference
end

# Retain the ordinary per-coordinate order, including any smoothness term.
# Near underflow a whole update can be visible even when each term rounds to zero.
function _add_damping(initial, weight, x, x0, stride, offset)
    iszero(weight) && return initial
    indices = offset:stride:length(x)
    value = initial
    varied = false
    for k in indices
        difference = x[k] - x0[k]
        iszero(difference) && continue
        varied = true
        value += _damping(weight, difference)
    end
    if varied && value < length(indices) * floatmin(Float64)
        return setprecision(BigFloat, max(128, precision(BigFloat))) do
            norm2 = sum(k -> (BigFloat(x[k]) - BigFloat(x0[k]))^2, indices)
            Float64(initial + weight * norm2)
        end
    end
    return value
end

"""
    run_fwi(config, obs_data, src_waveform, eps_inf_init, deps_map, tau_map,
            sigma_init, param_mask; max_iter=30, param_type=:eps_inf,
            use_ad=true, verbose=true, callback=nothing, kwargs...)

Run a single-source inversion with checkpointed AD on the CPU by default.
Additional keywords, including regularization, scale and backend options, are
forwarded to [`run_fwi_multisource`](@ref). Pass `on_stop` to receive the final
stopping reason. The default objective is the data misfit.

Unlike `run_fwi_multisource`, whose defaults keep ``1 ≤ ε_∞ ≤ 25`` and
``0 ≤ σ ≤ 0.1`` S/m, `run_fwi` sets no upper bounds: ``ε_∞`` stays above the
stability floor of the time step and ``σ`` stays nonnegative. Pass
`lower_bound`, `upper_bound`, `lower_bound_sigma` and `upper_bound_sigma` to
bound the search.

# Arguments
- `config`: FDTD configuration
- `obs_data`: observed receiver data (nt × nrx)
- `src_waveform`: source waveform
- `eps_inf_init, sigma_init`: initial model guesses
- `deps_map, tau_map`: fixed Debye parameters (or zeros for non-dispersive)
- `param_mask`: BitMatrix of cells to invert
- `max_iter`: maximum L-BFGS iterations (default 30)
- `param_type`: :eps_inf, :sigma, or :both
- `use_ad`: defaults to true for the CPU Enzyme or device adjoint gradient.
  Set it to false for finite differences or select `gradient_backend` explicitly.
- `verbose`: print progress
- `callback`: optional function called at iteration 0 and after every accepted
  step with a named tuple of the current parameters and diagnostics

# Returns
- `FWIResult`: the final accepted model and its iteration histories
"""
function run_fwi(config::FDTDConfig,
                 obs_data::Matrix{Float64},
                 src_waveform::Vector{Float64},
                 eps_inf_init::Matrix{Float64},
                 deps_map::Matrix{Float64},
                 tau_map::Matrix{Float64},
                 sigma_init::Matrix{Float64},
                 param_mask::BitMatrix;
                 max_iter::Int = 30,
                 param_type::Symbol = :eps_inf,
                 use_ad::Bool = true,
                 verbose::Bool = true,
                 callback::Union{Nothing,Function} = nothing,
                 kwargs...)
    # The default must remain strictly positive in the caller's arithmetic.
    minimum_eps = get_zero_subnormals() ? floatmin(Float64) : nextfloat(0.0)
    return run_fwi_multisource([config], [obs_data], [src_waveform],
        eps_inf_init, deps_map, tau_map, sigma_init, param_mask;
        max_iter, param_type, use_ad, verbose, callback,
        lower_bound=minimum_eps, upper_bound=floatmax(Float64),
        upper_bound_sigma=floatmax(Float64), kwargs...)
end

# With `:checkpointed` gradients on one thread, the first objective evaluation after
# each gradient (and the start) is the first trial of a line search, which most
# iterations accept. That evaluation runs the AD gradients of all shots and takes the
# misfit from the receiver traces of their forward parts. The traces equal those of the
# forward solves bit for bit and are summed as in `_native_survey_misfit`, so neither the
# misfit nor the iterates change, and an accepted trial has its gradient without another
# forward solve. A rejected first trial loses its reverse sweeps: the next first trial
# then solves the forward problems, and the one after an accepted first trial runs the
# gradients again.
mutable struct _ADFirstTrial
    const x::Vector{Float64}                  # the last first trial
    const traces::Vector{Matrix{Float64}}     # its receiver traces, shot by shot
    gradient::Union{Nothing,Vector{Float64}}  # its gradient, until the next evaluation
    first::Bool                               # the next evaluation is a first trial
    eager::Bool                               # the last first trial was accepted
end
_ADFirstTrial(configs) =
    _ADFirstTrial(Float64[], [Matrix{Float64}(undef, c.nt, length(c.rx_ix)) for c in configs],
                  nothing, true, true)

# Bytes that the first trials keep: the receiver traces of all shots and one gradient.
_ad_first_trial_bytes(configs, nparams) =
    sizeof(Float64) * (nparams + sum(c -> c.nt * length(c.rx_ix), configs))

# The data misfit of `x`, or `nothing` when the caller must solve the forward problems.
# `shot_gradient(k, traces)` returns the data gradient of shot `k` and writes its
# receiver traces; `observations[k]` holds the data of shot `k`.
function _ad_first_trial_misfit!(shot_gradient, stage::_ADFirstTrial, x, observations)
    stage.gradient = nothing
    stage.first || return nothing
    stage.first = false
    resize!(stage.x, length(x)) .= x
    stage.eager || return nothing
    g = zeros(length(x))
    try
        # The shot order of the gradient call, whose sum this is bit for bit.
        for k in eachindex(observations)
            g .+= shot_gradient(k, stage.traces[k])
        end
    catch err
        # A nonfinite field, misfit or gradient: the forward solves decide the objective
        # as they do without the gradients, and the gradient call raises again.
        err isa DomainError || rethrow()
        return nothing
    end
    parts = (0.0, 0.0)
    for k in eachindex(observations)
        parts = map(+, parts, _accumulate_receiver_loss((0.0, 0.0), stage.traces[k], observations[k]))
    end
    stage.gradient = g
    return _receiver_loss(parts)
end

# The data gradient of `x` that its objective evaluation computed, or `nothing`. The next
# objective evaluation is a first trial.
function _ad_first_trial_gradient!(stage::_ADFirstTrial, x)
    stage.first = true
    stage.eager = stage.x == x
    g, stage.gradient = stage.gradient, nothing
    return stage.eager ? g : nothing
end

# Consume each shot gradient in source order. A survey can have many more
# shots than workers, and a gradient can be as large as the model.
function _sum_shot_gradients!(f::F, total, n) where {F}
    _, width = _shot_pool()
    if width == 1
        for k in 1:n
            total .+= f(k)
        end
    else
        for first_shot in 1:width:n
            count = min(width, n-first_shot+1)
            for part in _map_shots(j -> f(first_shot+j-1), count)
                total .+= part
            end
        end
    end
    return total
end

# A callback may reuse its survey for a later solve. Keep the receiver lists
# as well as the outer shot vectors independent of that storage.
function _inversion_survey(callback, configs, observations, waves)
    isnothing(callback) && return configs, observations, waves
    return map(deepcopy, configs), map(copy, observations), map(copy, waves)
end

"""
    run_fwi_multisource(configs, obs_datas, src_waveforms, eps_inf_init,
                        deps_map, tau_map, sigma_init, param_mask;
                        max_iter=50, param_type=:eps_inf, use_ad=true,
                        verbose=true, lower_bound=1.0, upper_bound=25.0,
                        lower_bound_sigma=0.0, upper_bound_sigma=0.1,
                        lambda=0.0, lambda_sigma=-1.0,
                        lambda_damp=0.0, lambda_damp_sigma=-1.0,
                        keep_forward_bytes=4*2^30, callback=nothing)

Run multi-source full-waveform inversion using L-BFGS optimization.
Each source position has its own FDTDConfig and observed data. The total misfit
is the sum over all sources, and gradients are accumulated per source. The
reverse-mode gradients process one source at a time and can retain receiver
traces for the whole survey. The `:adjoint` gradient on the processor keeps the
forward stage of every source between an objective evaluation and its gradient,
which saves one forward solve per source and iteration. A stage holds the
electric field of the selected cells at every step, the final fields, the
coefficient maps and the residual. If every shot uses the same time step,
the stages share one set of coefficient maps. The stages are kept when all sources
together need at most `keep_forward_bytes` (default 4 GiB). With
`keep_forward_bytes=0` none is kept: the peak memory is then that of one source
with one thread, and with several threads that of the shots that run at the
same time.

With one shot thread and sufficient storage, the `:checkpointed` gradient runs
at the start and on predicted first-trial acceptances. In those calls the
misfit comes from the receiver traces of its forward parts, which equal those of
the forward solves bit for bit. When the line search accepts that trial, as it
does in most iterations, its gradient is already computed, which saves one
forward solve per source and iteration. A rejected first trial costs its reverse
sweeps, and first trials then use forward solves until one is accepted.
The budget covers the Float64 traces and one summed gradient. It excludes
the copy of the trial point used for comparison and the solver workspace.
With `keep_forward_bytes=0`
every objective evaluation solves the forward problems. Neither choice changes
the iterates.

When Julia has several threads, the forward solves of an objective evaluation
and the shots of the `:adjoint` gradient run concurrently on the processor,
with results equal to those of one thread. The shots of the reverse-mode
gradients run one after another. Start Julia with `--threads=1,N` to combine
the two: Enzyme generates slower, atomic updates in a process with more than
one default thread, and the concurrent shots then use the `N` interactive
threads.

# Arguments
- `configs`: vector of FDTDConfig (one per source position)
- `obs_datas`: vector of observed data matrices (nt × nrx each)
- `src_waveforms`: vector of source waveforms
- `eps_inf_init, sigma_init`: initial model (shared across all sources)
- `deps_map, tau_map`: fixed Debye parameters
- `param_mask`: BitMatrix of cells to invert
- `max_iter`: maximum L-BFGS iterations (default 50)
- `param_type`: :eps_inf, :sigma, or :both
- `use_ad`: selects finite differences when false and the backend's default
  reverse derivative when true. An explicit `gradient_backend` takes precedence.
- `gradient_backend`: `:checkpointed` (default CPU AD), `:enzyme` (monolithic AD),
  `:adjoint`, or `:finite_difference`. The optional `block_size` selects time steps
  per replayed Enzyme block; the default is that of [`checkpointed_gradient`](@ref).
  For extreme waveforms or weak line currents per unit area on large cells,
  `:enzyme` scales each shot's reverse seed by a power of two and restores
  the physical gradient before adding it to the survey. The same Float64
  range limits as in [`checkpointed_gradient`](@ref) apply.
  A tiny leading pulse followed by a stronger drive can require two seeds
  in one reverse call. Each component uses the larger seed when finite.
  Float32 finite differences multiply `cbrt(eps(Float32))`
  by `max(1, |ε∞|)` for permittivity or `max(|σ|, ω ε₀ Re[ε(ω)])` for conductivity.
  Here `ω` is 2π times the RMS nominal source frequency and `Re[ε(ω)]` is
  `ε∞ + Δε/(1 + (ωτ)^2)`. The cube-root factor balances second-order truncation
  against field roundoff. At σ=0 the stencil uses two positive, feasible probes
  unless the conductivity is fixed.
- `backend`: KernelAbstractions backend for device propagation and the discrete adjoint.
  Objectives and parameters use Float64.
- `precision`: element type of the propagated fields, `Float32` or `Float64`. It defaults
  to Float64 on backends with double precision and Float32 on other devices; without a
  backend the fields are Float64.
- `batch_size`: maximum concurrently propagated shots on the device. One reuses
  the workspace across compatible shots with the smallest trajectory footprint.
- `keep_forward_bytes`: largest payload, in bytes, that the processor gradients keep
  for all sources together between an objective evaluation and its gradient: the
  forward stages of `:adjoint`, or the traces and gradient of `:checkpointed`
  (see above).
- `eps_scale, sigma_scale`: positive physical increments per unit optimizer coordinate.
  A `DomainError` reports a nonzero initial projected gradient that rounds to
  zero in the scaled coordinates even after removing a common scale.
- `verbose`: print progress
- `lower_bound, upper_bound`: permittivity bounds
- `lower_bound_sigma, upper_bound_sigma`: conductivity bounds in S/m
- `lambda`: permittivity Tikhonov coefficient
- `lambda_sigma`: conductivity Tikhonov coefficient; `-1.0` uses `lambda`
- `lambda_damp`: permittivity damping toward the initial model
- `lambda_damp_sigma`: conductivity damping; `-1.0` uses `lambda_damp`
- `callback`: optional function called at iteration 0 and after every accepted
  step with a named tuple of the current parameters and diagnostics.
  With a callback the solver copies the acquisition, material and mask once
  so that the caller can reuse them without changing later evaluations.
- `on_stop`: optional function called once after optimization with
  `:iteration_limit`, `:projected_gradient` or `:line_search`, indicating which
  condition ended the iteration.

# Returns
- `FWIResult`: the final accepted model and its iteration histories
"""
function run_fwi_multisource(input_configs::Vector{FDTDConfig},
                              input_obs_datas::Vector{Matrix{Float64}},
                              input_src_waveforms::Vector{Vector{Float64}},
                              input_eps_inf_init::Matrix{Float64},
                              input_deps_map::Matrix{Float64},
                              input_tau_map::Matrix{Float64},
                              input_sigma_init::Matrix{Float64},
                              input_param_mask::BitMatrix;
                              max_iter::Int = 50,
                              param_type::Symbol = :eps_inf,
                              use_ad::Bool = true,
                              verbose::Bool = true,
                              lower_bound::Float64 = 1.0,
                              upper_bound::Float64 = 25.0,
                              lower_bound_sigma::Float64 = 0.0,
                              upper_bound_sigma::Float64 = 0.1,
                              lambda::Float64 = 0.0,
                              lambda_sigma::Float64 = -1.0,
                              lambda_damp::Float64 = 0.0,
                              lambda_damp_sigma::Float64 = -1.0,
                              backend = nothing,
                              batch_size::Int = 1,
                              precision::Type = _field_precision(backend),
                              gradient_backend::Symbol = use_ad ?
                                  (isnothing(backend) ? :checkpointed : :adjoint) : :finite_difference,
                              block_size::Union{Nothing,Int} = nothing,
                              keep_forward_bytes::Integer = 4 * 2^30,
                              eps_scale::Float64 = 1.0,
                              sigma_scale::Float64 = 1.0,
                              on_stop=nothing, callback::Union{Nothing,Function} = nothing)
    configs, obs_datas, src_waveforms =
        _inversion_survey(callback, input_configs, input_obs_datas, input_src_waveforms)
    maps = (input_eps_inf_init, input_deps_map, input_tau_map, input_sigma_init, input_param_mask)
    eps_inf_init, deps_map, tau_map, sigma_init, param_mask =
        isnothing(callback) ? maps : map(copy, maps)
    gradient_backend in (:enzyme, :checkpointed, :adjoint, :finite_difference) ||
        throw(ArgumentError("unknown gradient backend: $gradient_backend"))
    isnothing(backend) || gradient_backend in (:adjoint, :finite_difference) ||
        throw(ArgumentError("device inversion supports :adjoint or :finite_difference gradients"))
    batch_size > 0 && (backend !== nothing || batch_size == 1) ||
        throw(ArgumentError("a batch size greater than one requires a kernel backend"))
    block_size === nothing || (block_size > 0 && gradient_backend === :checkpointed) ||
        throw(ArgumentError("block_size is a positive step count for :checkpointed gradients"))
    keep_forward_bytes >= 0 || throw(ArgumentError("keep_forward_bytes must be nonnegative"))
    precision in (Float32,Float64) || throw(ArgumentError("precision must be Float32 or Float64"))
    isnothing(backend) && precision !== Float64 &&
        throw(ArgumentError("use a kernel backend for Float32 propagation"))
    nsrc = length(configs)
    nsrc > 0 || throw(ArgumentError("configs must contain at least one source"))
    length(obs_datas) == nsrc || throw(DimensionMismatch("need one obs_data per source"))
    length(src_waveforms) == nsrc || throw(DimensionMismatch("need one src_waveform per source"))
    max_iter >= 0 || throw(ArgumentError("max_iter must be nonnegative"))
    param_stride = _parameter_stride(param_type)
    isfinite(lambda) && lambda >= 0.0 ||
        throw(ArgumentError("lambda must be finite and nonnegative"))
    (isfinite(lambda_sigma) && (lambda_sigma == -1.0 || lambda_sigma >= 0.0)) ||
        throw(ArgumentError("lambda_sigma must be -1 or finite and nonnegative"))
    isfinite(lambda_damp) && lambda_damp >= 0.0 ||
        throw(ArgumentError("lambda_damp must be finite and nonnegative"))
    (isfinite(lambda_damp_sigma) &&
     (lambda_damp_sigma == -1.0 || lambda_damp_sigma >= 0.0)) ||
        throw(ArgumentError("lambda_damp_sigma must be -1 or finite and nonnegative"))
    # Both scales are checked, also the one that the parameter type leaves unused.
    isfinite(eps_scale) && eps_scale > 0 && isfinite(sigma_scale) && sigma_scale > 0 ||
        throw(ArgumentError("eps_scale and sigma_scale must be positive and finite"))
    isfinite(lower_bound) && isfinite(upper_bound) && 0 < lower_bound <= upper_bound ||
        throw(ArgumentError("permittivity bounds must be finite and ordered"))
    isfinite(lower_bound_sigma) && isfinite(upper_bound_sigma) &&
        0 <= lower_bound_sigma <= upper_bound_sigma ||
        throw(ArgumentError("conductivity bounds must be finite and ordered"))

    nx = configs[1].nx
    ny = configs[1].ny
    _validate_param_mask(param_mask, first(configs))
    for k in 1:nsrc
        (configs[k].nx, configs[k].ny, configs[k].dx, configs[k].dy) ==
            (nx, ny, configs[1].dx, configs[1].dy) ||
            throw(DimensionMismatch("all shots must share the material grid and its spacing"))
        _validate_forward_inputs(configs[k], eps_inf_init, deps_map, tau_map, sigma_init, src_waveforms[k])
        expected_obs_size = (configs[k].nt, length(configs[k].rx_ix))
        size(obs_datas[k]) == expected_obs_size || throw(DimensionMismatch("obs_data $k must have size $expected_obs_size; got $(size(obs_datas[k]))"))
        all(isfinite,obs_datas[k]) || throw(ArgumentError("observed receiver traces must have finite samples"))
    end

    # Pack initial parameters into flat vector
    n_cells = count(param_mask)
    x0 = Float64[]
    sizehint!(x0, param_stride * n_cells)
    for j in 1:ny, i in 1:nx
        if param_mask[i, j]
            if param_type == :eps_inf || param_type == :both
                push!(x0, eps_inf_init[i, j])
            end
            if param_type == :sigma || param_type == :both
                push!(x0, sigma_init[i, j])
            end
        end
    end

    # Multi-parameter stride and bounds
    lam_sig = lambda_sigma < 0 ? lambda : lambda_sigma  # default to lambda
    smooth = (param_type !== :sigma && lambda > 0) || (param_type !== :eps_inf && lam_sig > 0)
    idx_map = smooth ? _build_idx_map(param_mask) : nothing
    lam_d = lambda_damp
    lam_d_sig = lambda_damp_sigma < 0 ? lambda_damp : lambda_damp_sigma

    # Each bound vector is assigned once: the objective closures capture them.
    lb_vec = Vector{Float64}(undef, (param_type == :both ? 2 : 1) * n_cells)
    ub_vec = similar(lb_vec)
    if param_type == :both
        for k in 1:n_cells
            lb_vec[2*(k-1)+1] = lower_bound
            ub_vec[2*(k-1)+1] = upper_bound
            lb_vec[2*(k-1)+2] = lower_bound_sigma
            ub_vec[2*(k-1)+2] = upper_bound_sigma
        end
    else
        fill!(lb_vec, param_type == :sigma ? lower_bound_sigma : lower_bound)
        fill!(ub_vec, param_type == :sigma ? upper_bound_sigma : upper_bound)
    end
    scale = fill(param_type === :sigma ? sigma_scale : eps_scale, length(x0))
    if param_type === :both
        scale[2:2:end] .= sigma_scale
    end
    # Every validated shot meets the vacuum limit, so a unit lower bound suffices.
    if param_type !== :sigma && lower_bound < 1.0
        # All shots must be stable, including one-sided finite-difference probes.
        floor_without_pole = _stable_eps_floor(configs)
        if lower_bound < floor_without_pole
            for (k, cell) in enumerate(findall(param_mask))
                idx = (k - 1) * param_stride + 1
                instantaneous = tau_map[cell] == 0.0 ? Float64(deps_map[cell]) : 0.0
                lb_vec[idx] = max(lb_vec[idx], _eps_floor_with_pole(floor_without_pole, instantaneous))
            end
        end
    end
    function survey(x, with_gradient)
        return device_survey(backend, x, configs, obs_datas, src_waveforms, eps_inf_init,
                             deps_map, tau_map, sigma_init, param_mask, param_type;
                             precision, batch_size, gradient=with_gradient)
    end
    # With the hand adjoint on the processor, the first objective evaluation after
    # each gradient (and the start) keeps the forward stage of every shot. Most
    # iterations accept that first trial, and its gradient then runs only the
    # reverse stages. Backtracking trials run plain forward solves, since the
    # history costs more than it saves when several trials are rejected.
    # Each shot owns its fields, profiles and history. The coefficient maps
    # are read-only and depend on the shot only through dt on the common grid.
    hand_cache = if gradient_backend === :adjoint && backend === nothing
        shared = all(c -> c.dt == configs[1].dt, configs)
        bytes = sum(c -> _hand_stage_bytes(c, n_cells), configs)
        shared && (bytes -= (nsrc - 1) * 5 * nx * ny * sizeof(Float64))
        if bytes <= keep_forward_bytes
            (; x=Float64[], shots=Ref{Any}(nothing), record=Ref(true), runs=_hand_cell_runs(param_mask),
               shared, configs=copy(configs), workspaces=map(_wave_workspace, configs),
               histories=Vector{Matrix{Float64}}(undef, nsrc))
        end
    end
    function hand_trial(x)
        eps_inf, sigma = _unpack_material_maps(x, eps_inf_init, sigma_init, param_mask, param_type;
                                               borrow_fixed=true)
        common = hand_cache.shared ? _forward_coefficients(hand_cache.configs[1], eps_inf, deps_map, tau_map, sigma) : nothing
        function propagate(k, record)
            # Use the configuration that sized this workspace, even when a
            # callback replaces an entry of the caller's configuration list.
            c, wave, obs = hand_cache.configs[k], src_waveforms[k], obs_datas[k]
            _validate_forward_inputs(c, eps_inf, deps_map, tau_map, sigma, wave)
            dc = common === nothing ? _forward_coefficients(c, eps_inf, deps_map, tau_map, sigma) : common
            workspace = hand_cache.workspaces[k]
            # The transpose overwrites the bulk fields, and even a rejected
            # trial leaves all eight CPML memories populated.
            foreach(a -> fill!(a, 0.0), first(workspace))
            if !record
                syn = _field_mode_2d(_forward_traces, c.dt, c, dc, wave, workspace...)
                return _accumulate_receiver_loss((0.0, 0.0), syn, obs)
            end
            runs, ncells = hand_cache.runs
            histories = hand_cache.histories
            if !isassigned(histories, k)
                histories[k] = Matrix{Float64}(undef, ncells, c.nt + 1)
            end
            return _hand_record_shot(c, obs, wave, dc, runs, ncells, workspace, histories[k])
        end
        return propagate
    end
    # The checkpointed gradients of the first trials (`_ADFirstTrial`), within the same
    # budget. With several threads the forward solves of an objective run concurrently
    # and the reverse-mode shots one after another, so the objective solves them.
    ad_trials = gradient_backend === :checkpointed && backend === nothing && _shot_pool()[2] == 1 &&
        _ad_first_trial_bytes(configs, length(x0)) <= keep_forward_bytes ? _ADFirstTrial(configs) : nothing
    scratch = Any[]  # block boundaries and shadows shared by all shots
    function data_loss(x)
        backend === nothing || return survey(x, false).misfit
        if ad_trials !== nothing
            misfit = _ad_first_trial_misfit!(ad_trials, x, obs_datas) do k, traces
                checkpointed_gradient(x, configs[k], obs_datas[k], src_waveforms[k], eps_inf_init,
                                      deps_map, tau_map, sigma_init, param_mask, param_type;
                                      block_size, scratch, traces).gradient
            end
            misfit === nothing || return misfit
        end
        if hand_cache !== nothing
            record = hand_cache.record[]
            hand_cache.record[] = false
            hand_cache.shots[] = nothing
            propagate = hand_trial(x)
            shots = _map_shots(k -> propagate(k, record), nsrc)
            parts = (0.0, 0.0)
            for shot in shots
                parts = map(+, parts, record ? shot.parts : shot)
            end
            if record
                resize!(hand_cache.x, length(x)) .= x
                hand_cache.shots[] = shots
            end
            return _receiver_loss(parts)
        end
        return _native_survey_misfit(run_forward!, x, configs, obs_datas, src_waveforms,
                                     eps_inf_init, (deps_map,tau_map), sigma_init, param_mask, param_type)
    end

    # Multi-source objective diagnostics:
    #   total = data misfit + regularization (including optional norm damping)
    function objective_terms(x)
        loss_data = data_loss(x)

        loss_reg_eps = 0.0
        loss_reg_sigma = 0.0

        # Tikhonov regularization (per-parameter for joint inversion)
        if param_type == :sigma
            if lam_sig > 0
                loss_reg_sigma += _weighted_penalty(lam_sig, x, idx_map, param_mask;
                                                              stride=param_stride, param_idx=1)
            end
        elseif lambda > 0
            loss_reg_eps += _weighted_penalty(lambda, x, idx_map, param_mask;
                                                      stride=param_stride, param_idx=1)
        end
        if param_stride > 1 && lam_sig > 0
            loss_reg_sigma += _weighted_penalty(lam_sig, x, idx_map, param_mask;
                                                         stride=param_stride, param_idx=2)
        end
        # Norm damping toward the initial value of each active property.
        if param_type !== :sigma && lam_d > 0
            loss_reg_eps = _add_damping(loss_reg_eps, lam_d, x, x0, param_stride, 1)
        end
        if param_type !== :eps_inf && lam_d_sig > 0
            loss_reg_sigma = _add_damping(loss_reg_sigma, lam_d_sig, x, x0, param_stride, param_stride)
        end

        total = loss_data + loss_reg_eps + loss_reg_sigma
        return (total=total,
                data=loss_data,
                reg_eps=loss_reg_eps,
                reg_sigma=loss_reg_sigma)
    end

    function data_gradient(x)
        if gradient_backend === :finite_difference
            if precision === Float32
                scales = _float32_fd_scales(x, configs, eps_inf_init, deps_map, tau_map,
                                            param_mask, param_type)
                return fd_gradient(data_loss, x; h=cbrt(Float64(eps(Float32))),
                                   lower=lb_vec, upper=ub_vec, scales)
            end
            return fd_gradient(data_loss, x; lower=lb_vec, upper=ub_vec)
        elseif backend !== nothing
            return survey(x, true).gradient
        end
        if ad_trials !== nothing
            stored = _ad_first_trial_gradient!(ad_trials, x)
            stored === nothing || return stored
        end
        g = zeros(length(x))
        shot(k) = (x, configs[k], obs_datas[k], src_waveforms[k], eps_inf_init, deps_map, tau_map,
                   sigma_init, param_mask, param_type)
        if gradient_backend === :adjoint
            if hand_cache !== nothing
                # The next objective evaluation is the first trial of a line search.
                hand_cache.record[] = true
                runs, ncells = hand_cache.runs
                stages = hand_cache.shots[]
                hand_cache.shots[] = nothing
                if stages !== nothing && hand_cache.x == x
                    return _sum_shot_gradients!(g, nsrc) do k
                        _hand_shot_reverse(hand_cache.configs[k], stages[k], runs, ncells, param_type)
                    end
                end
                # An accepted backtracking trial has no recorded history.
                propagate = hand_trial(x)
                return _sum_shot_gradients!(g, nsrc) do k
                    stage = propagate(k, true)
                    _hand_shot_reverse(hand_cache.configs[k], stage, runs, ncells, param_type)
                end
            end
            # The shots share only inputs that they read. Their sum keeps the shot order.
            return _sum_shot_gradients!(k -> hand_adjoint_gradient(shot(k)...), g, length(configs))
        end
        for k in eachindex(configs)
            args = shot(k)
            if gradient_backend === :enzyme
                # Compiled only when this backend runs (see `_uninferred`).
                _uninferred(_add_enzyme_shot!)(g, forward_misfit, args...)
            else
                g .+= checkpointed_gradient(args...; block_size, scratch).gradient
            end
        end
        return g
    end
    function multi_gradient(x)
        g = data_gradient(x)
        # Add Tikhonov regularization gradient (per-parameter for joint inversion)
        if param_type == :sigma
            if lam_sig > 0
                _add_smoothness!(g, lam_sig, x, idx_map, param_mask;
                                                    stride=param_stride, param_idx=1)
            end
        elseif lambda > 0
            _add_smoothness!(g, lambda, x, idx_map, param_mask;
                                               stride=param_stride, param_idx=1)
        end
        if param_stride > 1 && lam_sig > 0
            _add_smoothness!(g, lam_sig, x, idx_map, param_mask;
                                                stride=param_stride, param_idx=2)
        end
        # Norm damping gradient: 2 * lambda_damp * (x - x0)
        if lam_d > 0 || lam_d_sig > 0
            for k in 1:length(x)
                if param_type == :both
                    ld = (k % 2 == 1) ? lam_d : lam_d_sig
                elseif param_type == :sigma
                    ld = lam_d_sig
                else
                    ld = lam_d
                end
                g[k] += _quadratic_gradient(ld,x[k] - x0[k])
            end
        end
        return g
    end

    # Finish reading the caller's maps before notifying the caller of termination.
    reason = Ref{Symbol}()
    fit = _projected_lbfgs(objective_terms, multi_gradient, x0, lb_vec, ub_vec;
                           max_iter, verbose, callback, on_stop=r -> (reason[] = r), scale)
    eps_est, sigma_est = _unpack_material_maps(fit.x, eps_inf_init, sigma_init, param_mask, param_type)
    deps_est = copy(deps_map)
    isnothing(on_stop) || on_stop(reason[])
    return FWIResult(eps_est, deps_est, sigma_est, fit.loss_history, fit.grad_norm_history,
                     fit.loss_data_history, fit.loss_reg_eps_history, fit.loss_reg_sigma_history,
                     fit.step_alpha_history, fit.line_search_backtracks, length(fit.loss_history)-1)
end
