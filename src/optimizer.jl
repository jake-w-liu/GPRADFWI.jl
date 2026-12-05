# Bounds, callbacks and regularizers use physical parameters. The two-loop
# recursion operates in coordinates y = x ./ scale.
function _projected_lbfgs(terms, gradient, x0, lower, upper;
                          max_iter::Int, verbose::Bool, callback=nothing,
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
    function record(iteration, alpha, backtracks)
        gnorm = norm(g)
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
    record(0, NaN, 0)
    # Build curvature only on the currently free coordinates. Gradients in
    # the diagnostics retain every physical component, including active bounds.
    active = falses(length(x))
    next_active = similar(active)
    scaled_g = g .* scale
    initial_norm = _projected_gradient_norm(x, scaled_g, lower, upper, active)
    projected_norm = initial_norm
    scaled_g[active] .= 0.0
    s_hist = Vector{Vector{Float64}}()
    y_hist = Vector{Vector{Float64}}()
    rho = Float64[]
    trial = similar(x)
    for iter in 1:max_iter
        projected_norm <= 1e-10 * initial_norm && break
        q = copy(scaled_g)
        a = zeros(length(rho))
        for j in reverse(eachindex(rho))
            a[j] = rho[j] * dot(s_hist[j], q)
            axpy!(-a[j], y_hist[j], q)
        end
        if !isempty(rho)
            q .*= dot(s_hist[end], y_hist[end]) / dot(y_hist[end], y_hist[end])
        end
        for j in eachindex(rho)
            axpy!(a[j] - rho[j] * dot(y_hist[j], q), s_hist[j], q)
        end
        direction = .-q .* scale
        accepted = false
        alpha = 1.0
        backtracks = 0
        new_terms = f
        for attempt in 1:2
            if attempt == 2
                empty!(s_hist)
                empty!(y_hist)
                empty!(rho)
                direction .= .-scaled_g .* scale
                alpha = min(1e-2, inv(norm(scaled_g)))
            end
            for _ in 1:24
                @. trial = clamp(x + alpha * direction, lower, upper)
                slope = dot(g, trial .- x)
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
                end
                backtracks += 1
                alpha *= 0.5
            end
            accepted && break
        end
        accepted || break
        new_g = gradient(trial)
        all(isfinite, new_g) || throw(DomainError(new_g, "gradient must remain finite"))
        scaled_g .= new_g .* scale
        projected_norm = _projected_gradient_norm(trial, scaled_g, lower, upper, next_active)
        scaled_g[next_active] .= 0.0
        if active != next_active
            empty!(s_hist)
            empty!(y_hist)
            empty!(rho)
        else
            s = (trial .- x) ./ scale
            y = (new_g .- g) .* scale
            y[next_active] .= 0.0
            sy = dot(s,y)
            if sy > eps(Float64) * norm(s) * norm(y) && isfinite(inv(sy))
                if length(rho) == 5
                    popfirst!(s_hist)
                    popfirst!(y_hist)
                    popfirst!(rho)
                end
                push!(s_hist, s)
                push!(y_hist, y)
                push!(rho, inv(sy))
            end
        end
        active, next_active = next_active, active
        x, trial = trial, x
        g, f = new_g, new_terms
        record(iter, alpha, backtracks)
    end
    return (; x, history...)
end
