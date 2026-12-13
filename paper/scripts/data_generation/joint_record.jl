using Statistics: mean

# The inversion packs one or two values per selected cell in column-major
# order. Keep the two contrast samples dense and in the original reduction order.
function joint_recorder(trace, mask, target, eps_start, eps_host, sigma_host, fixed_eps)
    selected = target[mask]
    inside, outside = findall(selected), findall(!, selected)
    a, b = zeros(length(inside)), zeros(length(outside))
    eps_bg, sigma_bg = eps_host[mask], sigma_host[mask]
    function contrast(x, bg)
        for (sample, indices) in ((a, inside), (b, outside))
            for i in eachindex(indices)
                k = indices[i]
                sample[i] = x[k] - bg[k]
            end
        end
        return mean(a) - mean(b)
    end
    fixed = fixed_eps ? contrast(eps_start[mask], eps_bg) : 0.0
    function record(state)
        x = state.params
        eps_contrast = fixed_eps ? fixed : contrast(@view(x[1:2:end]), eps_bg)
        sigma_contrast = contrast(fixed_eps ? x : @view(x[2:2:end]), sigma_bg)
        push!(trace, (; iteration=state.iteration, data=state.loss_data, eps_contrast, sigma_contrast))
    end
    return record
end
