module TraceFit

using LinearAlgebra
using ..GPRADFWI: _fd_points, _receiver_residual

function _check_domain(x, scales, lower, upper)
    isempty(x) && throw(ArgumentError("at least one parameter is required"))
    length(x) == length(scales) == length(lower) == length(upper) ||
        throw(DimensionMismatch("parameter, bound and scale lengths differ"))
    all(isfinite, x) && all(isfinite, scales) && all(>(0), scales) ||
        throw(ArgumentError("parameters and positive scales must be finite"))
    all(lower .<= x .<= upper) ||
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
# A caller that has already evaluated `predict(x)` passes it as `prediction`,
# so that the point is not evaluated again.
function trace_jacobian(predict, x, scales, lower, upper; h=2e-4, prediction=nothing)
    _check_domain(x, scales, lower, upper)
    isfinite(h) && h > 0 || throw(ArgumentError("h must be finite and positive"))
    x = collect(Float64,x)
    prediction = _check_trace(collect(Float64,_check_trace(isnothing(prediction) ? predict(x) : prediction)))
    checked(z) = _check_trace(predict(z), length(prediction))
    J = Matrix{Float64}(undef, length(prediction), length(x))
    probe = copy(x)
    for k in eachindex(x)
        column = view(J,:,k)
        if lower[k] == upper[k]
            fill!(column, 0.0)
            continue
        end
        step = min(h * scales[k], (upper[k] - lower[k]) / 4)
        a,b = _fd_points(x[k],step,lower[k],upper[k])
        da,db = a-x[k],b-x[k]
        probe[k] = a
        # Consume each probe before the next call, including when predict reuses storage.
        column .= (checked(probe) .- prediction) ./ da
        if a != b
            probe[k] = b
            extent = max(abs(da),abs(db))
            wa = (db/extent)/(db/extent-da/extent)
            wb = -(da/extent)/(db/extent-da/extent)
            column .= wa .* column .+ wb .* ((checked(probe) .- prediction) ./ db)
        end
        column .*= scales[k]
        all(isfinite,column) || throw(DomainError(k,"trace derivative exceeds Float64 range"))
        probe[k] = x[k]
    end
    return prediction, J
end

function fit_traces(predict, observed, x0, scales, lower, upper; max_iter=8, ridge=1e-3, h=2e-4,
                    reference=nothing)
    max_iter >= 0 || throw(ArgumentError("max_iter must be nonnegative"))
    isfinite(ridge) && ridge > 0 || throw(ArgumentError("ridge must be finite and positive"))
    x = collect(Float64,x0)
    _check_domain(x, scales, lower, upper)
    data, signal = if isnothing(observed)
        # Inclusion predictions already contain residuals. Broadcast a scalar
        # zero and keep the original signal for the relative stopping test.
        isnothing(reference) && throw(ArgumentError("residual fitting requires a reference trace"))
        0.0, _check_trace(reference)
    else
        # Preserve integer counts and snapshot observations before predict
        # can reuse their storage.
        samples = collect(_check_trace(observed))
        samples, isnothing(reference) ? samples : _check_trace(reference,length(samples))
    end
    n = length(signal)
    first_trace = _check_trace(predict(x),n)
    peak(y) = maximum(v -> abs(Float64(v)),y)
    amplitude = isnothing(observed) ? peak(first_trace) : max(peak(data),peak(first_trace))
    # Extreme trace units are scaled before forming normal-equation products.
    # Retain physical half-squared residuals in the reported history.
    unit = (amplitude==0 || 0x1p-200<=amplitude<=0x1p200) ? 1.0 : amplitude
    differences = _receiver_residual.(first_trace,data) ./ unit
    # The Jacobian snapshots the residual at x before its first probe. Reuse
    # the original buffer for probes and line-search trials until one is accepted.
    buffer = differences
    function residual(z)
        prediction = _check_trace(predict(z),n)
        return buffer .= _receiver_residual.(prediction,data) ./ unit
    end
    residual_norm = norm(differences)
    halfsquare(n) = (0.5*n)*n
    history = [halfsquare(residual_norm*unit)]
    isfinite(first(history)) || throw(DomainError(first(history),"initial trace loss exceeds Float64 range"))
    # Use the original trace when normalization would only copy it.
    scaled_signal = isone(unit) && signal isa Vector{Float64} ? signal : signal ./ unit
    exact_fit = (sqrt(2.)*16eps(Float64))*norm(scaled_signal)
    for _ in 1:max_iter
        residual_norm <= exact_fit && break
        differences, J = trace_jacobian(residual, x, scales, lower, upper; h, prediction=differences)
        g = J' * differences
        free = [i for i in eachindex(x) if !((x[i] == lower[i] && g[i] >= 0) ||
                                              (x[i] == upper[i] && g[i] <= 0))]
        isempty(free) && break
        # Orthogonally compress the tall waveform Jacobian before the SVD.
        # The damped solution is identical to one from a full thin SVD.
        # The free indices increase, so moving a column to the left cannot
        # overwrite a later source. The full Jacobian is no longer needed.
        for (column, source) in enumerate(free)
            column == source || copyto!(view(J,:,column), view(J,:,source))
        end
        F = qr!(view(J,:,1:length(free)))
        U, s, V = svd(F.R)
        first(s) > 0 || break
        step = zeros(length(x))
        # A trial that is accepted supplies the residual for the next iteration.
        rhs = lmul!(F.Q', differences)
        relative = s ./ first(s)
        damped = hypot.(relative,ridge)
        step[free] = -(V * ((relative ./ damped ./ damped) .* ((U' * view(rhs,1:length(s))) ./ first(s))))
        accepted = false
        current_loss = halfsquare(residual_norm)
        # A bound can clip away the descent component of a coupled step.
        # If every projected slope fails, restart along the free gradient
        # with the reciprocal squared Jacobian norm as the initial step.
        for attempt in 1:2
            if attempt == 2
                step[free] .= -(g[free] ./ first(s)) ./ first(s)
            end
            descending = false
            for _ in 0:20
                trial = clamp.(x .+ scales .* step, lower, upper)
                trial == x && break
                slope = dot(g, (trial .- x) ./ scales)
                if slope < 0
                    descending = true
                    trial_differences = residual(trial)
                    next_norm = norm(trial_differences)
                    f = halfsquare(next_norm)
                    if f < current_loss && f <= current_loss + 1e-4 * slope
                        x = trial
                        differences = trial_differences
                        residual_norm = next_norm
                        push!(history, halfsquare(next_norm*unit))
                        accepted = true
                        break
                    end
                end
                step .*= 0.5
            end
            descending && break
        end
        accepted || break
    end
    return x, history
end

end
