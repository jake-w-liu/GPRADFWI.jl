# Return centered points, or near and far points on one side of x. A
# repeated point denotes the only representable neighbor inside the bounds.
function _fd_points(x::Float64, step, lower, upper)
    step = Float64(step)  # Every probe is stored in the Float64 model.
    lo = max(-floatmax(Float64), Float64(lower))
    hi = min(floatmax(Float64), Float64(upper))
    lo < lower && (lo = nextfloat(lo))
    hi > upper && (hi = prevfloat(hi))
    left, right = x - step, x + step
    if lo <= left && right <= hi
        left = max(lo, min(left, prevfloat(x)))
        right = min(hi, max(right, nextfloat(x)))
        left < x < right && return left, right
    end
    edge = hi - x >= x - lo ? hi : lo
    distance = abs(edge - x)
    half = isfinite(distance) ? distance / 2 : abs(edge / 2 - x / 2)
    delta = copysign(min(step, half), edge - x)
    a = clamp(x + delta, lo, hi)
    b = clamp(muladd(2.0, delta, x), lo, hi)
    if a == x
        a = edge > x ? min(nextfloat(x), hi) : max(prevfloat(x), lo)
    end
    if a == b || b == x
        b = edge > x ? min(nextfloat(a), hi) : max(prevfloat(a), lo)
        if b == a && lo < x < hi
            return prevfloat(x), nextfloat(x)
        end
    end
    a != x || throw(ArgumentError("bounds contain no distinct floating-point probe"))
    return a, b
end

# Derivative of weight*difference^2. Keep the usual order unless doubling a
# finite weight would overflow before a small or zero difference is applied.
@inline function _quadratic_gradient(weight,difference)
    twice = 2weight
    return isfinite(twice) ? twice*difference : 2*(weight*difference)
end

# For short vectors, norm can sum unscaled squares when the largest
# square is nonzero but subnormal. Use that estimate only as a scale.
function _gradient_norm(g)
    n = norm(g)
    if 0 < n < sqrt(floatmin(Float64))
        return n * sqrt(sum(v -> abs2(v/n), g))
    end
    return n
end

# Bounds, callbacks and regularizers use physical parameters. The two-loop
# recursion operates in coordinates y = x ./ scale.
function _projected_lbfgs(terms, gradient, x0, lower, upper;
                          max_iter::Int, verbose::Bool, callback=nothing, on_stop=nothing,
                          scale=ones(length(x0)))
    axes(x0) == axes(lower) == axes(upper) == axes(scale) ||
        throw(DimensionMismatch("bounds and coordinate scales must match x0"))
    max_iter >= 0 || throw(ArgumentError("max_iter must be nonnegative"))
    all(s -> isfinite(s) && s > 0, scale) ||
        throw(ArgumentError("parameter scales must be finite and positive"))
    all(lower .<= x0 .<= upper) ||
        throw(DomainError(x0, "initial parameters must lie within the requested bounds"))
    x = copy(x0)
    f = terms(x)
    isfinite(f.total) || throw(DomainError(f.total, "initial objective must be finite"))
    g = gradient(x)
    all(isfinite, g) || throw(DomainError(g, "initial gradient must be finite"))
    history = (loss_history=Float64[], loss_data_history=Float64[],
               loss_reg_eps_history=Float64[], loss_reg_sigma_history=Float64[],
               grad_norm_history=Float64[], step_alpha_history=Float64[],
               line_search_backtracks=Int[])
    # The iterate is passed in: capturing the reassigned `x`, `f` and `g`
    # would box them and leave every later vector operation untyped.
    function record(x, f, g, iteration, alpha, backtracks)
        gnorm = _gradient_norm(g)
        push!(history.loss_history, f.total)
        push!(history.loss_data_history, f.data)
        push!(history.loss_reg_eps_history, f.reg_eps)
        push!(history.loss_reg_sigma_history, f.reg_sigma)
        push!(history.grad_norm_history, gnorm)
        push!(history.step_alpha_history, alpha)
        push!(history.line_search_backtracks, backtracks)
        _invoke_iterate_callback(callback, iteration, x, f.total, f.data, f.reg_eps,
                                 f.reg_sigma, gnorm, alpha, backtracks)
        if verbose
            @printf("  iter %3d: loss = %.6e, |grad| = %.6e\n", iteration, f.total, gnorm)
            flush(stdout)
        end
    end
    record(x, f, g, 0, NaN, 0)
    # Build curvature only on the currently free coordinates. Gradients in
    # the diagnostics retain every physical component, including active bounds.
    active = falses(length(x))
    next_active = similar(active)
    scaled_g = g .* scale
    initial_norm = _projected_gradient_norm(x, scaled_g, lower, upper, active)
    # A common factor cancels from the Polyak displacement and the two-loop
    # update. If extreme coordinate units put the initial step outside the
    # normal range, remove that factor before forming either product.
    if f.total > 0 && !isempty(scale) &&
       !(floatmin(Float64) <= (f.total / initial_norm) / initial_norm < Inf) &&
       (maximum(scale) < sqrt(floatmin(Float64)) || minimum(scale) > sqrt(floatmax(Float64)) ||
        (initial_norm < floatmin(Float64) && maximum(scale) < 1))
        scale = scale ./ maximum(scale)
        scaled_g .= g .* scale
        initial_norm = _projected_gradient_norm(x, scaled_g, lower, upper, active)
    end
    # Check a zero norm against the feasible physical gradient. With mixed
    # units, even the normalized coordinates can lose every free component.
    if iszero(initial_norm) && !iszero(_projected_gradient_norm(x, g, lower, upper))
        throw(DomainError(initial_norm, "initial projected gradient underflows in the scaled coordinates"))
    end
    isfinite(initial_norm) || throw(DomainError(initial_norm, "projected gradient exceeds the coordinate scale"))
    projected_norm = initial_norm
    @. scaled_g = ifelse(active, 0.0, scaled_g)
    # Only the first length(rho) pairs are active. A reset leaves the
    # remaining buffers available for the next accepted curvature pairs.
    s_hist = Vector{Vector{Float64}}()
    y_hist = Vector{Vector{Float64}}()
    rho = Float64[]
    trial = similar(x)
    q = similar(x)
    direction = similar(x)
    displacement = similar(x)
    a = zeros(5)
    # Curvature scale s'y/y'y of the last pair. A memory reset (a change of the
    # active bounds) keeps it, so that the next step is scaled like the last ones.
    last_gamma = NaN
    stop_reason = :iteration_limit
    for iter in 1:max_iter
        if projected_norm <= 1e-10 * initial_norm
            stop_reason = :projected_gradient
            break
        end
        copyto!(q, scaled_g)
        for j in reverse(eachindex(rho))
            a[j] = rho[j] * dot(s_hist[j], q)
            axpy!(-a[j], y_hist[j], q)
        end
        if !isempty(rho)
            last_pair = length(rho)
            sy = dot(s_hist[last_pair], y_hist[last_pair])
            yy = dot(y_hist[last_pair], y_hist[last_pair])
            # A positive subnormal y'y may retain only a few bits. Form
            # the inverse Hessian scale from the norm in that case too.
            if yy < floatmin(Float64) || !isfinite(yy)
                ynorm = _gradient_norm(y_hist[last_pair])
                last_gamma = (sy / ynorm) / ynorm
            else
                last_gamma = sy / yy
            end
            q .*= last_gamma
        elseif isfinite(last_gamma)
            q .*= last_gamma
        end
        for j in eachindex(rho)
            axpy!(a[j] - rho[j] * dot(y_hist[j], q), s_hist[j], q)
        end
        @. direction = -q * scale
        accepted = false
        # Without curvature information (the first iteration) the step is the one
        # that a linear model of the objective predicts to reach zero, f/|g|^2 in
        # scaled coordinates: the misfits and penalties are sums of squares, bounded
        # below by zero. The step f/|g|^2 * g does not change when the objective is
        # multiplied by a constant, so data and waveforms in other units give the
        # same iterates. It is formed from the norm, whose square can overflow. An
        # objective without that bound keeps the unit step.
        qnorm = _gradient_norm(q)
        polyak = (f.total / qnorm) / qnorm
        alpha = isempty(rho) && !isfinite(last_gamma) && isfinite(polyak) && polyak > 0 ? polyak : 1.0
        backtracks = 0
        new_terms = f
        for attempt in 1:2
            # A direction that leaves the Float64 range (an overflowing -q*scale) goes
            # straight to the restart, which forms its step safely.
            attempt == 1 && !all(isfinite, direction) && continue
            if attempt == 2
                empty!(rho)
                direction .= .-scaled_g .* scale
                # One unit in scaled coordinates along the steepest descent, which does
                # not depend on the scale of the objective either; small-amplitude data
                # can give an L-BFGS step below the resolution of x.
                gradient_norm = _gradient_norm(scaled_g)
                alpha = inv(gradient_norm)
                if !(isfinite(alpha) && all(isfinite, direction)) ||
                   (all(iszero, direction) && gradient_norm > 0)
                    # At the ends of the Float64 range the same step is formed from the
                    # normalized gradient, which stays finite and nonzero.
                    @. direction = -(scaled_g / gradient_norm) * scale
                    alpha = 1.0
                end
            end
            for _ in 1:24
                @. trial = clamp(x + alpha * direction, lower, upper)
                @. displacement = trial - x
                slope = dot(g, displacement)
                shrink = 0.5
                if slope < 0
                    candidate = try
                        terms(trial)
                    catch err
                        err isa DomainError || rethrow()
                        nothing
                    end
                    if candidate !== nothing && isfinite(candidate.total) &&
                       candidate.total < f.total && candidate.total <= f.total + 1e-4 * slope
                        new_terms = candidate
                        accepted = true
                        break
                    end
                    # The next step minimizes the quadratic through the objective, its
                    # slope along the step and the rejected value, within [0.1, 0.5] of
                    # the step; an unstable or nonfinite trial shrinks it tenfold.
                    if candidate === nothing || !isfinite(candidate.total)
                        shrink = 0.1
                    else
                        curvature = candidate.total - f.total - slope
                        shrink = curvature > 0 ? clamp(-slope / (2curvature), 0.1, 0.5) : 0.5
                    end
                end
                backtracks += 1
                all(iszero, displacement) && break
                alpha *= shrink
            end
            accepted && break
        end
        if !accepted
            stop_reason = :line_search
            break
        end
        new_g = gradient(trial)
        all(isfinite, new_g) || throw(DomainError(new_g, "gradient must remain finite"))
        scaled_g .= new_g .* scale
        projected_norm = _projected_gradient_norm(trial, scaled_g, lower, upper, next_active)
        isfinite(projected_norm) || throw(DomainError(projected_norm, "projected gradient exceeds the coordinate scale"))
        @. scaled_g = ifelse(next_active, 0.0, scaled_g)
        if active != next_active
            empty!(rho)
        else
            @. q = displacement / scale
            @. direction = ifelse(next_active, 0.0, (new_g - g) * scale)
            sy = dot(q, direction)
            if isfinite(sy) && sy > eps(Float64) * norm(q) * norm(direction) && isfinite(inv(sy))
                if length(rho) == 5
                    # The evicted pair becomes the next iteration's workspace.
                    spare_s = popfirst!(s_hist)
                    spare_y = popfirst!(y_hist)
                    popfirst!(rho)
                    push!(s_hist, q)
                    push!(y_hist, direction)
                    q, direction = spare_s, spare_y
                elseif length(rho) < length(s_hist)
                    k = length(rho) + 1
                    copyto!(s_hist[k], q)
                    copyto!(y_hist[k], direction)
                else
                    push!(s_hist, copy(q))
                    push!(y_hist, copy(direction))
                end
                push!(rho, inv(sy))
            end
        end
        active, next_active = next_active, active
        x, trial = trial, x
        g, f = new_g, new_terms
        record(x, f, g, iter, alpha, backtracks)
    end
    isnothing(on_stop) || on_stop(stop_reason)
    return (; x, history...)
end
