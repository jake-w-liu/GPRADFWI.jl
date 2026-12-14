# Each threshold partitions the same contrast values. Keep both classes in
# their original cell order so their means retain the dense reduction order.
function _inclusion_threshold(contrast)
    lo,hi = extrema(contrast)
    hi > lo || throw(ArgumentError("initial image contains no spatial contrast in the search region"))
    thresholds = range(lo,hi;length=64)[2:end-1]
    classes = similar(contrast)
    function between_class(t)
        n = count(>=(t),contrast)
        # An interior threshold can round to the lower endpoint.
        0 < n < length(contrast) || return -Inf
        above, below = 0, n
        @inbounds for value in contrast
            if value >= t
                above += 1
                classes[above] = value
            else
                below += 1
                classes[below] = value
            end
        end
        difference = mean(@view classes[1:n]) - mean(@view classes[n+1:end])
        return n*(length(contrast)-n)*difference^2
    end
    return argmax(between_class,thresholds)
end

# The inclusion is represented on the original Yee grid. Lengths in the
# radial expansion are in x-grid spacings so rectangular cells are supported.
function _inclusion_seed(image, host_eps, cells, aspect)
    d = map(I -> abs(image[I]-host_eps[I]),cells)
    threshold = _inclusion_threshold(d)
    seed = cells[d .>= threshold]
    eligible = Set(cells)
    center(points) = (mean(I->I[1],points),mean(I->I[2],points))
    cx,cy = center(seed)
    radius(points) = sqrt(length(points)*aspect/pi)
    projected(x,y,r) = any(I->hypot(I[1]-x,aspect*(I[2]-y))<=r,cells)
    if !(CartesianIndex(round(Int,cx),round(Int,cy)) in eligible) || !projected(cx,cy,radius(seed))
        # A disconnected mask may place the aggregate center in a hole.
        # Pick the four-connected seed component with largest contrast energy.
        unseen = Set(seed)
        best = CartesianIndex{2}[]
        best_energy = -Inf
        offsets = (CartesianIndex(1,0),CartesianIndex(-1,0),CartesianIndex(0,1),CartesianIndex(0,-1))
        for start in seed
            start in unseen || continue
            delete!(unseen,start)
            component = [start]
            k = 1
            while k <= length(component)
                for direction in offsets
                    neighbor = component[k]+direction
                    if neighbor in unseen
                        delete!(unseen,neighbor)
                        push!(component,neighbor)
                    end
                end
                k += 1
            end
            energy = sum(I->abs2(image[I]-host_eps[I]),component)
            if energy > best_energy
                best,best_energy = component,energy
            end
        end
        seed = best
        cx,cy = center(seed)
        if !(CartesianIndex(round(Int,cx),round(Int,cy)) in eligible) || !projected(cx,cy,radius(seed))
            # `let` gives the closure its own binding of the center, which is reassigned.
            nearest = let x = cx, y = cy
                argmin(I->hypot(I[1]-x,aspect*(I[2]-y)),seed)
            end
            cx,cy = Float64.(Tuple(nearest))
        end
    end
    return [cx,cy,radius(seed),zeros(6)...],mean(image[seed])
end

function _radial_distances(cells, aspect, p)
    return map(cells) do I
        dx, dy = I[1]-p[1], aspect*(I[2]-p[2])
        theta = atan(dy,dx)
        log_radius = 0.0
        for n in 2:4
            sine, cosine = sincos(n*theta)
            log_radius += p[2n]*cosine + p[2n+1]*sine
        end
        return p[3]*exp(log_radius) - hypot(dx,dy)
    end
end

function _inclusion_maps!(maps, bg, cells, q, values, active)
    for f in active
        @inbounds for k in eachindex(cells)
            I = cells[k]
            # Full occupancy must recover the fitted value even if subtracting
            # a much larger background rounds away the entire contrast endpoint.
            maps[f][I] = isone(q[k]) ? values[f] : bg[f][I] + q[k]*(values[f]-bg[f][I])
        end
    end
    return maps
end

function _inclusion_observations(a)
    eltype(a) <: _ReceiverSample && return convert(Matrix{Float64},a)
    # A caller's reduced MPFR precision must not round the Float64 field
    # before the subtraction. Preserve the precision of stored BigFloats.
    return setprecision(BigFloat,max(precision(BigFloat),106)) do
        host = a isa Matrix ? a : Matrix(a)
        high = Matrix{Float64}(host)
        all(isfinite,high) || throw(ArgumentError("observations exceed the Float64 field range"))
        all(i -> high[i] == host[i],eachindex(high)) && return high
        map(high,host) do h,y
            err = _receiver_residual(h,y)
            h != y && abs(err) < floatmin(Float64) &&
                throw(ArgumentError("observation correction is below the normal Float64 range"))
            _InclusionSample(h,err)
        end
    end
end

# Pack ragged gathers directly in shot, receiver and time order. Apply
# the weight after subtracting each observation, including its correction.
function _weighted_traces(gathers, target, weights)
    T = promote_type(Float64, mapreduce(typeof, promote_type, weights))
    return _weighted_traces!(Vector{T}(undef, sum(length, gathers)),gathers,target,weights)
end

function _weighted_traces!(result, gathers, target, weights)
    offset = 0
    for k in eachindex(gathers)
        rows = offset+1:offset+length(gathers[k])
        result[rows] .= weights[k] .* (vec(gathers[k]) .- vec(target[k]))
        offset = last(rows)
    end
    offset == length(result) || throw(DimensionMismatch("residual length differs from the survey"))
    return result
end

function _inclusion_hand_gradient(c,obs,w,m,mask)
    obs isa Matrix{Float64} && return hand_adjoint_gradient(c,obs,w,m...,mask,:both)
    # The staged interface subtracts each observation before storing the seed.
    runs,ncells = _hand_cell_runs(mask)
    shot = _hand_shot_forward(c,obs,w,m...,runs,ncells)
    return _hand_shot_reverse(c,shot,runs,ncells,:both)
end

function _fit_subset(response, reference, x, active, scales, lower, upper, iters, ridge, h)
    function expand(z)
        params = copy(x)
        params[active] = z
        return params
    end
    reduced = z -> response(expand(z))
    z, history = TraceFit.fit_traces(reduced, nothing, x[active], scales[active],
                                     lower[active], upper[active]; max_iter=iters, ridge, h, reference)
    return expand(z), history
end

# Start at the smallest listed group that covers all available cells,
# or at 16 if more cells are available. Rank 1 is the last group.
function _boundary_trials(n)
    groups = (16,8,4,2,1)
    start = something(findlast(>=(n),groups),1)
    offset = length(groups)-1
    return (k <= length(groups) ? (1:min(n,groups[k])) : (k-offset:k-offset)
            for k in start:n+offset)
end

function _support_boundary(mask, cells, support)
    q = falses(size(mask))
    q[cells] = support
    edge = falses(length(cells))
    offsets = (CartesianIndex(1,0),CartesianIndex(-1,0),CartesianIndex(0,1),CartesianIndex(0,-1))
    for (k,I) in pairs(cells)
        edge[k] = any(v -> mask[I+v] && q[I+v] != q[I], offsets)
    end
    return edge
end

"""
    fit_dispersive_inclusion(configs, observations, waveforms, eps_bg, deps_bg, tau_bg,
                             sigma_bg, mask, initial_image; kwargs...)

Fit a compact inclusion with a shared support for permittivity, Debye strength,
relaxation time, and conductivity. `initial_image` is a permittivity estimate
from the training survey. A between-class-variance threshold seeds the center
and area within `mask`. If the initial contour misses the eligible cells or
its center falls outside them, the highest-energy four-connected component
provides the seed. A radius and three angular harmonics (orders 2–4,
with one sine and cosine coefficient each) describe an initial
star-shaped contour. Smooth-to-sharp continuation fits its nine geometry
coordinates and the four material values to all selected full-wave traces.
The bounded Gauss–Newton fit uses scaled finite differences of the receiver
traces and a damped singular-value decomposition of their QR factor. `ridge`
is the damping relative to the largest singular value.
The final binary update moves boundary cells using the material gradients
(the four compiler-generated gradients, or the hand adjoint of permittivity and
conductivity when `fit_poles=false`). It ranks the outline cells by the
first-order decrease of the loss. It tries the 16, 8, 4, 2 and 1 best-ranked
cells together, capping each group at the number available and skipping
repeated groups. It then tries each further ranked cell on its own. It accepts
the first set that lowers the loss and refits the material values after each
accepted move. It stops when no ranked cell lowers the loss. Exterior properties
remain fixed.

Pass one positive `shot_weights` multiplier per gather to weight the waveform
residuals (e.g., inverse scattered-signal norm per frequency band).
Predictions and observations are subtracted before weighting. Integer and
higher-precision observations must have a finite Float64 approximation.
Any nonzero rounding correction must lie in the normal Float64 range.

Material
bounds and scales are in physical units in the order `(eps_inf, deps, tau, sigma)`.
The default bounds are `[(1,25), (0.05,30), (0.05e-9,2e-9), (0,0.08)]`.
`fit_poles=false` holds the original local pole maps. In this case the
inactive entries of `material` and `profile` report the medians of the fixed
maps within the fitted support. `fixed_support` may
specify independently known geometry for a conditional material fit.
`widths` are positive transition widths in x-cell units. `iterations` bounds
each geometry fit. Conditional material fits use at least 20 iterations
as their upper limit. `refinement_steps` bounds free boundary updates.
Four-property boundary derivatives require positive host strength and time
throughout the search region. Fixed support or `refinement_steps=0` also
permits nondispersive host cells.
`sigma_profile` specifies conductivities at which the other active material
parameters are re-estimated on the final support.

Return material maps, the inferred support, training histories, and singular
values of the scaled material Jacobian conditional on the final support. The
`sigma_independent_fraction` is the fraction of the conductivity derivative
orthogonal to the other active material derivatives. The optional `backend`
accelerates forward gathers in groups of up to `batch_size` shots at field
`precision`, `Float32` or `Float64`. The four-field boundary derivatives are
checkpointed Float64 Enzyme evaluations. The shared-material prior suits a
single compact target and must be assessed for each survey.
"""
function fit_dispersive_inclusion(configs, observations, waveforms, eps_bg::Matrix{Float64},
                                  deps_bg::Matrix{Float64}, tau_bg::Matrix{Float64},
                                  sigma_bg::Matrix{Float64}, mask::BitMatrix,
                                  initial_image::Matrix{Float64};
                                  shot_weights=ones(length(configs)), fit_poles::Bool=true,
                                  bounds=((1.,25.),(.05,30.),(.05e-9,2e-9),(0.,.08)),
                                  scales=(4.,4.,.3e-9,.005), widths=(1.8,.65,.25),
                                  iterations::Int=6, refinement_steps::Int=2,
                                  ridge::Float64=1e-4, fixed_support=nothing, sigma_profile=(),
                                  backend=nothing, precision::Type=_field_precision(backend), batch_size::Int=1)
    n = length(configs)
    n > 0 || throw(ArgumentError("at least one training shot is required"))
    n == length(waveforms) == length(observations) == length(shot_weights) ||
        throw(DimensionMismatch("each shot requires a waveform, observation and residual weight"))
    all(x -> isfinite(x) && x>0, shot_weights) || throw(ArgumentError("shot weights must be finite and positive"))
    # Square the residual weights in the precision of the trace fit. Integer
    # multiplication can wrap to zero before the result reaches a gradient.
    squared_weights = map(w -> Float64(w)^2, shot_weights)
    iterations >= 1 && refinement_steps >= 0 || throw(ArgumentError("invalid iteration limits"))
    isfinite(ridge) && ridge>0 || throw(ArgumentError("ridge must be finite and positive"))
    length(scales) == length(bounds) == 4 || throw(DimensionMismatch("four property scales and bounds are required"))
    lower = Float64[first(b) for b in bounds]
    upper = Float64[last(b) for b in bounds]
    all(isfinite,lower) && all(isfinite,upper) && all(lower .< upper) &&
        all(>(0),lower[1:3]) && lower[4] >= 0 || throw(ArgumentError("invalid dispersive material bounds"))
    all(x -> isfinite(x) && x>0,scales) || throw(ArgumentError("property scales must be positive"))
    all(s -> isfinite(s) && lower[4] <= s <= upper[4], sigma_profile) ||
        throw(ArgumentError("profiled conductivities must lie in the supplied bounds"))
    isempty(widths) && throw(ArgumentError("supply at least one continuation width"))
    all(w -> isfinite(w) && w>0,widths) || throw(ArgumentError("continuation widths must be positive"))
    c = first(configs)
    _validate_param_mask(mask,c)
    size(initial_image) == size(mask) && all(isfinite,initial_image) ||
        throw(ArgumentError("initial image must be finite and match the grid"))
    cells = findall(mask)
    bg = (eps_bg,deps_bg,tau_bg,sigma_bg)
    for (k,cfg) in enumerate(configs)
        (cfg.nx,cfg.ny,cfg.dx,cfg.dy) == (c.nx,c.ny,c.dx,c.dy) ||
            throw(DimensionMismatch("all shots must share a spatial grid"))
        _validate_forward_inputs(cfg,bg...,waveforms[k])
        size(observations[k]) == (cfg.nt,length(cfg.rx_ix)) ||
            throw(DimensionMismatch("observations must match their shot"))
        all(isfinite,observations[k]) || throw(ArgumentError("observed traces must be finite"))
    end
    if fit_poles && refinement_steps > 0 && isnothing(fixed_support)
        all(>(0),deps_bg[mask]) && all(>(0),tau_bg[mask]) ||
            throw(ArgumentError("free dispersive boundary refinement requires an active background pole in mask"))
    end
    precision in (Float32,Float64) && (!isnothing(backend) || precision === Float64) ||
        throw(ArgumentError("CPU compiler kernels use Float64; devices accept Float32 or Float64"))
    data = map(_inclusion_observations,observations)
    waves = map(a -> convert(Vector{Float64},a),waveforms)
    h = precision === Float32 ? cbrt(Float64(eps(Float32))) : 2e-4
    forward(m) = run_forward_survey(configs,waves,m...;backend,precision,batch_size)
    base = forward(bg)
    # Differencing two large scattered fields can erase a small mismatch.
    # Use the background only for stopping scales and the material Jacobian.
    observed = _weighted_traces(base,data,shot_weights)
    # Every trial consumes its residual before the next prediction. Keep
    # the reference separate for the stopping test and the final Jacobian.
    residual = similar(observed)
    weighted(gathers,target) = _weighted_traces!(residual,gathers,target,shot_weights)
    traces(m) = weighted(forward(m),data)
    function loss(m)
        residual_norm=norm(traces(m))
        return (0.5*residual_norm)*residual_norm
    end
    active = fit_poles ? [1,2,3,4] : [1,4]
    # Each trial overwrites every active cell from the original background.
    # Forward and gradient calls finish before the next trial. The final
    # evaluation restores the accepted model after any profile probes.
    trial_maps = map(copy,bg)
    model(q, props) = _inclusion_maps!(trial_maps,bg,cells,q,props,active)
    material = Float64[median(m[mask]) for m in bg]
    pscale = Float64[scales...]
    records = NamedTuple[]
    function record!(stage, width, hist)
        for (k,f) in enumerate(hist)
            push!(records,(;stage,width,iteration=k-1,loss=f))
        end
    end
    aspect = c.dy/c.dx
    geometry = Float64[]
    initial_geometry = Float64[]
    if isnothing(fixed_support)
        xspan, yspan = extrema(I->I[1],cells), extrema(I->I[2],cells)
        radius_max = min(xspan[2]-xspan[1],aspect*(yspan[2]-yspan[1]))/2
        radius_max > 1 || throw(ArgumentError("search region is too small to fit a contour"))
        shape, material[1] = _inclusion_seed(initial_image,eps_bg,cells,aspect)
        lo = vcat(float(xspan[1]),float(yspan[1]),1.,fill(-.35,6),lower)
        hi = vcat(float(xspan[2]),float(yspan[2]),radius_max,fill(.35,6),upper)
        scale = vcat(4.,4.,3.,fill(.12,6),pscale)
        indices = vcat(collect(1:9),9 .+ active)
        p = vcat(shape,material)
        p[indices] = clamp.(p[indices],lo[indices],hi[indices])
        initial_geometry = copy(p[1:9])
        for w in widths
            function soft_response(x)
                q = (1 .+ tanh.(_radial_distances(cells,aspect,x) ./ w)) ./ 2
                return traces(model(q,@view(x[10:13])))
            end
            p,hist = _fit_subset(soft_response, observed,p,indices,scale,lo,hi,iterations,ridge,h)
            record!(:smooth,w,hist)
        end
        geometry,material = p[1:9],p[10:13]
        distance = _radial_distances(cells,aspect,p)
        # Discrete shell radii can coincide on a Yee grid. Choose the hard
        # projection by its actual training residual; preserve ties.
        candidates = [distance .>= cut for cut in (-.5,-.25,0.,.25,.5)]
        filter!(any,candidates)
        if isempty(candidates)
            initial = _radial_distances(cells,aspect,initial_geometry) .>= 0.
            any(initial) || error("the fitted contour and its initial contour miss every eligible cell")
            push!(candidates,initial)
        end
        # `let` gives the closure its own binding; a captured variable that is
        # reassigned later would be boxed.
        support = let props = material
            argmin(q->loss(model(q,props)),candidates)
        end
    else
        fixed_support isa AbstractMatrix{Bool} || throw(ArgumentError("fixed support must be boolean"))
        size(fixed_support) == size(mask) || throw(DimensionMismatch("fixed support must match the grid"))
        any(fixed_support) && all(.!fixed_support .| mask) ||
            throw(ArgumentError("fixed support must be nonempty and lie in the search region"))
        support = BitVector(fixed_support[cells])
        material[1] = mean(initial_image[fixed_support])
    end
    material[active] = clamp.(material[active],lower[active],upper[active])
    responses(q, props) = traces(model(q,props))
    fit_properties(q,p) = _fit_subset(z->responses(q,z), observed,p,active,pscale,
                                      lower,upper,max(20,iterations),ridge,h)
    material,hist = fit_properties(support,material)
    record!(:binary,0.,hist)
    # Restart and shadow arrays shared by the four-property gradients of every shot.
    debye_scratch = Any[]
    for _ in 1:(isnothing(fixed_support) ? refinement_steps : 0)
        last(hist) <= (1e-10*norm(observed))^2 && break
        m = model(support,material)
        # Apply the chain rule from the four physical maps to the occupancy
        # of every search cell. Candidate flips are accepted on actual traces.
        g = zeros(length(cells))
        # Only the device interface needs packed parameters. All shots of
        # this boundary update use the same material maps.
        packed = if !fit_poles && !isnothing(backend)
            x = Vector{Float64}(undef,2length(cells))
            for (i,cell) in enumerate(cells)
                x[2i-1],x[2i] = m[1][cell],m[4][cell]
            end
            x
        end
        for k in 1:n
            if fit_poles
                bars = debye_gradient(configs[k],data[k],waves[k],m...,mask;
                                      scratch=debye_scratch).gradient
                for f in active
                    @inbounds for i in eachindex(cells)
                        g[i] += squared_weights[k] * bars[f][i] * (material[f] - bg[f][cells[i]])
                    end
                end
            else
                grad = if isnothing(backend)
                    _inclusion_hand_gradient(configs[k],data[k],waves[k],m,mask)
                else
                    device_gradient(backend,packed,configs[k],data[k],waves[k],
                                    m...,mask,:both;precision).gradient
                end
                for (a,f) in enumerate(active)
                    @views g .+= squared_weights[k] .* grad[a:2:end] .* (material[f] .- bg[f][cells])
                end
            end
        end
        gain = (2 .* support .- 1) .* g
        edge = _support_boundary(mask,cells,support)
        candidates = findall(edge .& (gain .> 0))
        sort!(candidates;by=i->gain[i],rev=true)
        # Nested sets of the best-ranked cells first, then each further ranked
        # cell alone: the first-order ranking can place a cell whose move raises
        # the loss above cells whose moves lower it.
        accepted = false
        for range in _boundary_trials(length(candidates))
            trial = copy(support)
            ids = @view candidates[range]
            trial[ids] .= .!trial[ids]
            if any(trial) && loss(model(trial,material)) < last(hist)
                support = trial
                material,hist = fit_properties(support,material)
                record!(:boundary,0.,hist)
                accepted = true
                break
            end
        end
        accepted || break
    end
    if !fit_poles
        material[2] = median(bg[2][cells[support]])
        material[3] = median(bg[3][cells[support]])
    end
    # The closures below capture the final support and properties under names
    # assigned once, so that they are not boxed.
    final_support, final_material = support, material
    reduced(z) = begin
        m = copy(final_material)
        m[active] = z
        weighted(forward(model(final_support,m)),base)
    end
    _,J = TraceFit.trace_jacobian(reduced, material[active], pscale[active], lower[active], upper[active];h)
    singular_values = svdvals(J)
    tolerance = maximum(size(J))*eps(Float64)*first(singular_values)
    material_rank = count(>(tolerance),singular_values)
    condition = material_rank == length(active) ? first(singular_values)/last(singular_values) : Inf
    other = svd(J[:,1:end-1])
    keep = other.S .> (maximum(size(J))*eps(Float64)*first(other.S))
    basis = other.U[:,keep]
    sigma_column = @view J[:,end]
    sigma_independent_fraction = iszero(norm(sigma_column)) ? 0.0 :
        norm(sigma_column - basis*(basis'*sigma_column))/norm(sigma_column)
    profile = map(collect(sigma_profile)) do sigma
        start = copy(final_material)
        start[4] = sigma
        estimate,history = _fit_subset(z->responses(final_support,z),observed,start,active[1:end-1],
                                       pscale,lower,upper,max(20,iterations),ridge,h)
        (;sigma,material=estimate,loss=last(history))
    end
    maps = model(support,material)
    support_map = falses(size(mask))
    support_map[mask] = support
    return (; eps_inf_est=maps[1],deps_est=maps[2],tau_est=maps[3],sigma_est=maps[4],
              support=support_map,initial_geometry,geometry,material,history=records,singular_values,condition,
              material_rank,sigma_independent_fraction,profile)
end
