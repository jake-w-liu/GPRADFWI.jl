# Reverse a block of the native spatial loops. At entry the duplicated state
# carries the terminal cotangent from the following block. The scalar block
# objective adds the electric and magnetic receiver residuals at their own times.
function _ad3_block!(state, dc, profiles, g, source, receivers, current, observations, lo, hi)
    loss = 0.0
    @inbounds for n in lo:hi
        _yee3_native_step!(state, dc, profiles, g, source, current[n])
        for r in eachindex(receivers)
            residual = _yee3_read(state, receivers[r]...) - observations[n,r]
            loss += residual * residual
        end
    end
    return 0.5 * loss
end

# Contract the local material coefficients with the cotangents accumulated
# by the time-step reverse. Each voxel has an independent constitutive law.
function _ad3_local_pair(einf,sigma,ds::NTuple{P,Float64},ts,dt,ampbars,polebars) where P
    terms = ntuple(p -> _yee3_pole_terms(ds[p],ts[p],dt),Val(P))
    bold,bnew = 0.0,0.0
    for (instant,_,_,b0,b2) in terms
        einf += instant
        bold += b0
        bnew += b2
    end
    ca,cb,den = _yee3_ampere_terms(einf,sigma,bold,bnew,dt)
    result = ca*ampbars[1] + cb*ampbars[2]
    for p in 1:P
        _,a,delta,b0,b2 = terms[p]
        cpbar,c1bar,c0bar,c2bar = polebars[p]
        result += (delta/den)*cpbar + a*c1bar + b0*c0bar + b2*c2bar
    end
    return result
end

function _ad3_material_gradient(model,bars,cells,dt,::Val{Poles}) where Poles
    n = length(bars.ca)
    ge,gs = zeros(length(cells)),zeros(length(cells))
    gd = Poles ? map(_ -> similar(ge),model.strengths) : ()
    gt = Poles ? map(_ -> similar(ge),model.strengths) : ()
    for (j,i) in enumerate(cells)
        ds = map(v -> _yee3_sample(v,i), model.strengths)
        ts = map(v -> _yee3_sample(v,i), model.relaxation_times)
        ampbars = (bars.ca[i],bars.cb[i])
        polebars = ntuple(Val(length(ds))) do p
            k = i+(p-1)*n
            (bars.cp[k],bars.c1[k],bars.c0[k],bars.c2[k])
        end
        active = Poles && !isempty(ds)
        derivs, = Enzyme.autodiff(Enzyme.Reverse,_ad3_local_pair,Enzyme.Active,
            Enzyme.Active(_yee3_sample(model.eps_inf,i)),Enzyme.Active(_yee3_sample(model.sigma,i)),
            active ? Enzyme.Active(ds) : Enzyme.Const(ds), active ? Enzyme.Active(ts) : Enzyme.Const(ts),
            Enzyme.Const(dt),Enzyme.Const(ampbars),Enzyme.Const(polebars))
        ge[j],gs[j] = derivs[1],derivs[2]
        if active
            for p in eachindex(ds)
                gd[p][j],gt[p][j] = derivs[3][p],derivs[4][p]
            end
        end
    end
    return (; eps_inf=ge,sigma=gs,strengths=gd,relaxation_times=gt)
end

"""
    ad_gradient3d(grid, model, source, receivers, waveform, observations;
                  mask=trues(size(grid)), pole_gradients=false, block_size)

Differentiate the complete native Float64 3D Maxwell–Debye time step and
material coefficient calculation with Enzyme. The objective is half the
sum of squared receiver residuals. Returns `misfit`, `gradient` and `stats`.
Permittivity and conductivity gradients are vectors in column-major mask order.
With `pole_gradients=true`, `strengths` and `relaxation_times` also contain a
vector for each pole. The latter derivatives are per second. This option
requires positive relaxation times at selected voxels. A zero-strength pole has
a one-sided strength derivative and zero relaxation-time derivative.

The forward pass saves block-boundary electric, magnetic, polarization and
CPML states. The reverse pass replays each preceding block once. The default
block length is `ceil(Int,sqrt(length(waveform)))`. `stats.checkpoint_bytes`
counts the persistent saved arrays, excluding Enzyme's temporary tape for one
block. Sources, receiver sampling and time levels follow [`forward3d`](@ref).
"""
function ad_gradient3d(grid::YeeGrid3D, model::DebyeModel3D, source::YeePoint3D,
                       receivers, waveform, observations; mask=trues(size(grid)),
                       pole_gradients::Bool=false,
                       block_size::Integer=max(1,ceil(Int,sqrt(length(waveform)))))
    block_size > 0 || throw(ArgumentError("block_size must be positive"))
    cells = _r3_mask_cells(grid,mask)
    src, points = _r3_inputs(grid,source,receivers,waveform,observations)
    ctx = _yee3_prepare(grid,model,nothing,Float64)
    npoles = length(model.strengths)
    if pole_gradients
        for p in 1:npoles, i in cells
            _r3_active_pole(model,p,i)
        end
    end
    current = Float64.(waveform) ./ prod(grid.spacing)
    all(isfinite,current) || throw(ArgumentError("source current density must be finite"))
    observed = Matrix{Float64}(observations)
    state = _yee3_state(ctx.backend,ctx.g,npoles,Float64)
    nt = length(current)
    span = min(block_size,nt)
    nblocks = cld(nt,span)
    saved = Vector{typeof(state)}(undef,nblocks-1)
    for b in eachindex(saved)
        for n in (b-1)*span+1:b*span
            _yee3_native_step!(state,ctx.dc,ctx.profiles,ctx.g,src,current[n])
        end
        saved[b] = b == length(saved) ? state : deepcopy(state)
    end

    state_bar = map(group -> map(zero,group),state)
    bars = map(zero,ctx.dc)
    state_bytes = sum(group -> sum(sizeof,group), state)
    misfit = 0.0
    for b in nblocks:-1:1
        if b == 1
            _yee3_initialize!(state,ctx.g,nothing,!isempty(saved))
        end
        start = b == 1 ? state : saved[b-1]
        _, loss = Enzyme.autodiff(Enzyme.ReverseWithPrimal,_ad3_block!,Enzyme.Active,
            Enzyme.Duplicated(start,state_bar), Enzyme.Duplicated(ctx.dc,bars),
            Enzyme.Const(ctx.profiles), Enzyme.Const(ctx.g), Enzyme.Const(src),
            Enzyme.Const(points), Enzyme.Const(current), Enzyme.Const(observed),
            Enzyme.Const((b-1)*span+1), Enzyme.Const(min(b*span,nt)))
        misfit += loss
    end
    isfinite(misfit) || throw(DomainError(misfit,"3D waveform loss exceeds Float64 range"))
    gradient = _ad3_material_gradient(model,bars,cells,grid.dt,Val(pole_gradients))
    fields = (gradient.eps_inf,gradient.sigma,gradient.strengths...,gradient.relaxation_times...)
    all(a -> all(isfinite,a),fields) || throw(DomainError(misfit,"nonfinite 3D material gradient"))
    stats = (; block_size=span, nblocks, checkpoints=length(saved), state_bytes,
             checkpoint_bytes=Base.checked_mul(length(saved),state_bytes),
             replayed_steps=length(saved)*span)
    return (; misfit,gradient,stats)
end
