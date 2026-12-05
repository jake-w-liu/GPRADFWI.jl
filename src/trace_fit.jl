module TraceFit

using LinearAlgebra

function _check_domain(x, scales, lower, upper)
    isempty(x) && throw(ArgumentError("at least one parameter is required"))
    length(x) == length(scales) == length(lower) == length(upper) ||
        throw(DimensionMismatch("parameter, bound and scale lengths differ"))
    all(isfinite, x) && all(isfinite, scales) && all(>(0), scales) ||
        throw(ArgumentError("parameters and positive scales must be finite"))
    all(lower .<= x .<= upper) && all(lower .< upper) ||
        throw(ArgumentError("parameters must lie within nonempty bounds"))
end

function _check_trace(values, expected=length(values))
    values isa AbstractVector{<:Real} && !isempty(values) ||
        throw(ArgumentError("expected a nonempty real trace vector"))
    length(values) == expected || throw(DimensionMismatch("trace sample counts differ"))
    all(isfinite, values) || throw(ArgumentError("all trace samples must be finite"))
    return values
end

# Dense trace Jacobians are practical for the few global host or target
# parameters in these examples. The field inversions use reverse-mode AD.
function trace_jacobian(predict, x, scales, lower, upper; h=2e-4)
    _check_domain(x, scales, lower, upper)
    isfinite(h) && h > 0 || throw(ArgumentError("h must be finite and positive"))
    prediction = _check_trace(predict(x))
    checked(z) = _check_trace(predict(z), length(prediction))
    J = Matrix{Float64}(undef, length(prediction), length(x))
    for k in eachindex(x)
        step = min(h * scales[k], (upper[k] - lower[k]) / 4)
        a, b = copy(x), copy(x)
        if x[k] - step >= lower[k] && x[k] + step <= upper[k]
            a[k] += step
            b[k] -= step
            derivative = (checked(a) .- checked(b)) ./ (2step)
        else
            # A second-order, one-sided stencil keeps all probes admissible.
            s = x[k] + 2step <= upper[k] ? step : -step
            a[k] += s
            b[k] += 2s
            derivative = (4 .* checked(a) .- checked(b) .- 3 .* prediction) ./ (2s)
        end
        J[:, k] .= scales[k] .* derivative
    end
    return prediction, J
end

function fit_traces(predict, observed, x0, scales, lower, upper; max_iter=8, ridge=1e-3, h=2e-4)
    max_iter >= 0 || throw(ArgumentError("max_iter must be nonnegative"))
    isfinite(ridge) && ridge > 0 || throw(ArgumentError("ridge must be finite and positive"))
    x = copy(x0)
    _check_domain(x, scales, lower, upper)
    _check_trace(observed)
    loss(x) = 0.5 * sum(abs2, _check_trace(predict(x), length(observed)) .- observed)
    history = [loss(x)]
    exact_fit = (16eps(Float64))^2 * sum(abs2,observed)
    for _ in 1:max_iter
        last(history) <= exact_fit && break
        predicted, J = trace_jacobian(predict, x, scales, lower, upper;h)
        residual = predicted .- observed
        g = J' * residual
        free = [i for i in eachindex(x) if !((x[i] == lower[i] && g[i] >= 0) ||
                                              (x[i] == upper[i] && g[i] <= 0))]
        isempty(free) && break
        # Orthogonally compress the tall waveform Jacobian before the SVD.
        # The damped solution is identical to one from a full thin SVD.
        F = qr!(length(free) == length(x) ? J : J[:,free])
        U, s, V = svd(F.R)
        first(s) > 0 || break
        step = zeros(length(x))
        rhs = F.Q' * residual
        step[free] = -(V * ((s ./ (s.^2 .+ (ridge * first(s))^2)) .* (U' * view(rhs,1:length(s)))))
        accepted = false
        for _ in 0:20
            trial = clamp.(x .+ scales .* step, lower, upper)
            f = loss(trial)
            slope = dot(g, (trial .- x) ./ scales)
            if slope < 0 && f < history[end] && f <= history[end] + 1e-4 * slope
                x = trial
                push!(history, f)
                accepted = true
                break
            end
            step .*= 0.5
        end
        accepted || break
    end
    return x, history
end

end
