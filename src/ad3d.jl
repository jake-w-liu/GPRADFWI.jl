# Reverse a block of the native spatial loops. At entry the duplicated state
# carries the terminal cotangent from the following block. The scalar block
# objective adds the electric and magnetic receiver residuals at their own times.
# `amp` and `pol` are the Ampère and pole-recurrence coefficients of the step.
function _ad3_block!(state, amp, pol, profiles, g, source, receivers, current, observations, lo, hi, loss_parts, seeds)
    ordinary = tiny = raw_tiny = 0.0
    @inbounds for n in lo:hi
        _yee3_native_step!(state, amp, pol, profiles, g, source, current[n])
        for r in eachindex(receivers)
            sample = _yee3_read(state, receivers[r]...)
            if !isnothing(seeds)
                ordinary += sample*seeds[n,r]
                continue
            end
            residual = _r3_residual(sample,observations[n,r])
            half = _half_square(residual)
            if _tiny_residual(residual)
                # Recover the sum of terms smaller than Float64's subnormal spacing.
                scaled = residual*0x1p64
                tiny += _half_square(scaled)
                raw_tiny += half
            else
                ordinary += half
            end
        end
    end
    loss_parts[1],loss_parts[2] = ordinary,tiny
    # The scalar's cotangent is the physical residual, including at subnormal values.
    return ordinary + raw_tiny
end

# The reverse of division can square the denominator. Scale both
# arguments by the same power of two when that square is out of range.
@inline function _ad3_ratio(x,den)
    if den < sqrt(floatmin(Float64)) || den > sqrt(floatmax(Float64))
        shift = -1-exponent(den)
        return ldexp(x,shift)/ldexp(den,shift)
    end
    return x/den
end

# Contract the local material coefficients with the cotangents accumulated
# by the time-step reverse. Each voxel has an independent constitutive law.
function _ad3_local_pair(einf,sigma,ds::NTuple{P,Float64},ts,dt,ampbars,polebars,ratio) where P
    terms = ntuple(p -> _yee3_pole_terms(ds[p],ts[p],dt),Val(P))
    bold,bnew = 0.0,0.0
    for (instant,_,_,b0,b2) in terms
        einf += instant
        bold += b0
        bnew += b2
    end
    ca,cb,den = _yee3_ampere_terms(einf,sigma,bold,bnew,dt,ratio)
    result = ca*ampbars[1] + cb*ampbars[2]
    for p in 1:P
        _,a,delta,b0,b2 = terms[p]
        cpbar,c1bar,c0bar,c2bar = polebars[p]
        cp = _yee3_pole_feedback(delta,ts[p],dt,den,ratio)
        result += cp*cpbar + a*c1bar + b0*c0bar + b2*c2bar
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
        # Without pole gradients the pole coefficients are constants of the
        # reverse sweep, so their cotangents are zero and are not stored.
        polebars = ntuple(Val(length(ds))) do p
            k = i+(p-1)*n
            Poles ? (bars.cp[k],bars.c1[k],bars.c0[k],bars.c2[k]) : (bars.cp[k],0.0,0.0,0.0)
        end
        magnitude=maximum(abs,ampbars)
        for b in polebars
            magnitude=max(magnitude,maximum(abs,b))
        end
        # An unused anchor has zero cotangents even when its material
        # coefficients cannot be represented in the field precision.
        if iszero(magnitude) && ndims(bars.ca)==3 &&
           !_yee3_active_anchor(Tuple(CartesianIndices(bars.ca)[i])...,size(bars.ca))
            for field in (gd...,gt...)
                field[j] = 0.
            end
            continue
        end
        # A constitutive cotangent can be subnormal even when dividing by
        # the material denominator produces a representable physical gradient.
        # A tiny permittivity can already amplify the cotangent enough
        # to overflow if it is first scaled up to unit magnitude.
        einf = _yee3_sample(model.eps_inf,i)
        shift = 0 < magnitude < sqrt(floatmin(Float64)) && einf >= sqrt(floatmin(Float64)) ?
                exponent(magnitude) : 0
        if shift!=0
            ampbars=map(b->ldexp(b,-shift),ampbars)
            polebars=map(bs->map(b->ldexp(b,-shift),bs),polebars)
        end
        active = Poles && !isempty(ds)
        sigma = _yee3_sample(model.sigma,i)
        args = (Enzyme.Active(einf),Enzyme.Active(sigma),
                active ? Enzyme.Active(ds) : Enzyme.Const(ds), active ? Enzyme.Active(ts) : Enzyme.Const(ts),
                Enzyme.Const(dt),Enzyme.Const(ampbars),Enzyme.Const(polebars))
        # Keep the ordinary reverse free of scaling branches. Even an
        # untaken branch can change its floating-point evaluation order.
        # Each pole contributes between zero and its full strength.
        upper = einf + sum(ds;init=0.) + sigma*(dt/(2eps0))
        derivs, = if einf < sqrt(floatmin(Float64)) || upper >= sqrt(floatmax(Float64))
            Enzyme.autodiff(Enzyme.Reverse,_ad3_local_pair,Enzyme.Active,args...,Enzyme.Const(_ad3_ratio))
        else
            Enzyme.autodiff(Enzyme.Reverse,_ad3_local_pair,Enzyme.Active,args...,Enzyme.Const(/))
        end
        ge[j],gs[j] = ldexp(derivs[1],shift),ldexp(derivs[2],shift)
        if active
            for p in eachindex(ds)
                gd[p][j],gt[p][j] = ldexp(derivs[3][p],shift),ldexp(derivs[4][p],shift)
            end
        end
    end
    return (; eps_inf=ge,sigma=gs,strengths=gd,relaxation_times=gt)
end

"""
    ad_gradient3d(grid, model, source, receivers, waveform, observations;
                  mask=trues(size(grid)), pole_gradients=false,
                  block_size=nothing, segment_size=nothing)

Differentiate the complete native Float64 3D Maxwell–Debye time step and
material coefficient calculation with Enzyme. The objective is half the
sum of squared receiver residuals. Returns `misfit`, `gradient` and `stats`.
Permittivity and conductivity gradients are vectors in column-major mask order.
With `pole_gradients=true`, `strengths` and `relaxation_times` also contain a
vector for each pole. The latter derivatives are per second. This option
requires positive relaxation times at selected voxels. A zero-strength pole has
a one-sided strength derivative and zero relaxation-time derivative.

Only the coefficients of the window, the bounding box of the selected voxels,
are differentiated. Enzyme differentiates a version of the time step whose
fields equal those of the native step and whose reverse sweep stores no field
values: each window edge writes its old field, its curl term and its old
polarizations, with `pole_gradients` also its new field, to a record, and
Enzyme keeps one value per receiver and step, for the derivative of the misfit,
and an amount per step that grows neither with the window nor with the
receivers (`ad_step3d.jl`). The reverse sweep differentiates one block of
`block_size` time steps at a time, from the last block to the first, and keeps
the record of one block.

With an explicit `block_size` and `segment_size=nothing`, the forward pass
stops at the start of the last block. The reverse sweep computes the steps
of that block once and those of earlier blocks twice in total. A
`segment_size` that is a multiple of `block_size` adds a second level. The
forward pass stops at the start of the last segment. Within each segment, a
second pass stops at the start of its last block. A step is thus computed
once, twice or three times, depending on its block and segment. Both schedules
return the same gradient bit for bit. The misfit is added up block by block,
so its last bits depend on `block_size`.

| Steps | Block size | Segment size | Checkpoints | Replayed steps |
|------:|-----------:|-------------:|------------:|---------------:|
| 37 | 3 | - | 12 | 36 |
| 37 | 3 | 12 | 6 | 63 |

By default all steps form one block, which saves the forward pass of the
block boundaries, when their record fits in 256 MiB:
`8*3*(2 + npoles + pole_gradients)` bytes per window voxel and step (what Enzyme
keeps per receiver and step is not counted). Otherwise
the block length is `round(sqrt(nt*S/R))` for states of `S` bytes and a
record of `R` bytes per step. This estimate minimizes the continuous
one-level storage model before rounding.

`stats.checkpoints` counts the states held, `stats.checkpoint_bytes` their
payload and `stats.record_bytes` the record of one block. `stats.replayed_steps`
counts the time steps computed in addition to the differentiated ones.
Sources, receiver sampling and time levels follow [`forward3d`](@ref).
"""
function ad_gradient3d(grid::YeeGrid3D, model::DebyeModel3D, source::YeePoint3D,
                       receivers, waveform, observations; mask=trues(size(grid)),
                       pole_gradients::Bool=false,
                       block_size::Union{Nothing,Integer}=nothing,
                       segment_size::Union{Nothing,Integer}=nothing)
    npoles = length(model.strengths)
    cells = _r3_mask_cells(grid,mask)
    window = _ad3_window(grid,cells)
    block,segment = _ad3_schedule(length(waveform),block_size,segment_size,_ad3_state_bytes(grid,npoles),
                                  _ad3_record_step_bytes(window,npoles,pole_gradients))
    return _ad3_gradient(grid,model,source,receivers,waveform,observations,mask,pole_gradients,
                         block,nothing,1.,0.;segment_size=segment,cells,window)
end

# Block and segment lengths of the reverse sweep. The reverse sweep keeps the
# record of the window for one block, R bytes per step (`_ad3_record_step_bytes`),
# and Enzyme stores only one value per receiver and step and a little per step
# (`ad_step3d.jl`), which these lengths leave out. All steps form one block when
# their record fits in 256 MiB, which saves the forward pass of the block
# boundaries; otherwise blocks of round(sqrt(nt*S/R)) steps, for states of S
# bytes, minimize the continuous one-level model before rounding. A caller that names a block length
# chooses the levels itself.
function _ad3_schedule(nt,block_size,segment_size,state_bytes,record_step_bytes)
    if !isnothing(block_size)
        # The taped loop uses signed Int indices. Normalize both lengths before
        # division so an unsigned or wider segment cannot change the index type.
        0 < block_size <= typemax(Int) || throw(ArgumentError("block_size must fit a positive Int"))
        block = Int(block_size)
        isnothing(segment_size) && return block,nothing
        0 < segment_size <= typemax(Int) && Int(segment_size) % block == 0 ||
            throw(ArgumentError("segment_size must fit a positive Int and be a multiple of block_size"))
        return block,Int(segment_size)
    end
    isnothing(segment_size) || throw(ArgumentError("segment_size needs an explicit block_size"))
    steps = max(nt,1)
    (record_step_bytes == 0 || record_step_bytes <= _AD_RECORD_BUDGET ÷ steps) && return steps,nothing
    return clamp(round(Int,sqrt(steps*(state_bytes/record_step_bytes))),1,steps),nothing
end

# Bytes of the state of `_yee3_state`: six field components, the polarizations
# and the twelve CPML strips, four along each axis.
function _ad3_state_bytes(grid::YeeGrid3D,npoles)
    n,p = size(grid),grid.npml
    cells = prod(n)
    strips = sum(a -> 4*2p[a]*(cells ÷ n[a]),1:3)
    return Base.checked_mul(sizeof(Float64),Base.checked_add(Base.checked_mul(6 + 3npoles,cells),strips))
end

# Wavefield, block-boundary copies and shadow arrays of one Enzyme shot
# gradient. A caller that differentiates many shots keeps one workspace per
# concurrent shot, so repeated gradients allocate no field-sized arrays.
# A workspace serves one grid, pole count and coefficient layout. The shadows
# of the pole coefficients (3 arrays per pole) exist only for pole gradients.
function _ad3_workspace(ctx,npoles;pole_gradients::Bool=true)
    state = _yee3_state(ctx.backend,ctx.g,npoles,Float64)
    dc = ctx.dc
    nx = ctx.g.n[1]
    rows = (; buffer=zeros(nx),work=zeros(nx),old=zeros(nx))
    amp,pol = (; dc.ca,dc.cb,dc.cp),(; dc.c1,dc.c0,dc.c2)
    # Constant copies of the differentiated coefficients and the record of one block
    # (`ad_step3d.jl`), resized for each shot.
    fixed = (; map(similar,amp)...,pol=pole_gradients ? map(similar,pol) : nothing)
    record = (; e=Float64[],f=Float64[],q=Float64[],n=Float64[])
    return (; layout=(ctx.g.n,ctx.g.p,npoles),state,boundaries=typeof(state)[],
              state_bar=map(group -> map(zero,group),state),
              amp_bar=map(zero,amp),pol_bar=pole_gradients ? map(zero,pol) : nothing,
              rows,rows_bar=map(zero,rows),fixed,record)
end

# Reusable block boundary `b`, created on first use.
function _ad3_slot!(boundaries,b,state)
    b > length(boundaries) && push!(boundaries,map(group -> map(similar,group),state))
    return boundaries[b]
end
# Copy the wavefield into block boundary `b`.
_ad3_save!(boundaries,b,state) = _copy_arrays!(_ad3_slot!(boundaries,b,state),state)

# `prepared` shares the voxel coefficients of one model between its shots.
function _ad3_gradient(grid,model,source,receivers,waveform,observations,mask,pole_gradients,
                       block_size,seeds,weight,survey_loss; segment_size=nothing,workspace=nothing,
                       prepared=nothing,cells=_r3_mask_cells(grid,mask),window=_ad3_window(grid,cells))
    src, points = _r3_inputs(grid,source,receivers,waveform,observations)
    ctx = isnothing(prepared) ? _yee3_prepare(grid,model,nothing,Float64) : prepared
    current = _yee3_density(waveform,_yee3_volume(grid.spacing),Float64)
    observed = _r3_observations(observations,true)
    rx = _ad3_receivers(ctx.g.n,points)
    return _ad3_sweep(grid,model,ctx,src,rx,current,observed,cells,window,pole_gradients,
                      block_size,seeds,weight,survey_loss;segment_size,workspace)
end

# The derivative with respect to cb contains the current density *before*
# the material pullback restores one power of cb for permittivity and two
# for conductivity. A fixed seed shift can lose this derivative even when
# the field and both physical derivatives are normal.
_ad3_seed_shift(ctx,current,samples) = _r3_seed_shift(ctx,current)
function _ad3_seed_shift(ctx,current::_Yee3Current{Float64},samples)
    # A large sample with zero receiver residual need not contribute to
    # the gradient. Let even one weak sample request scaling. The largest
    # drive and datum still limit it to keep the reverse sweep in range.
    if isempty(current.factors) && !any(x -> 0 < abs(x) < 0x1p-400,current.values)
        return 0
    end
    peak = maximum(x -> iszero(x.factor) ? abs(x.value) : 0.,current)
    gain = max(0,exponent(maximum(abs,ctx.dc.cb)))
    # Wide observations retain the original real sample until subtraction.
    # Use the receiver conversion only to estimate the seed magnitude.
    data = eltype(samples) === _R3WideSample ?
           maximum(y -> abs(_r3_residual(0.,y)),samples) : maximum(abs,samples)
    isfinite(data) || throw(DomainError(data,"receiver scale exceeds Float64 range"))
    # Allow for the input data and the source field in the seed. Leave
    # 64 exponent bits of headroom for sums, the square and the transpose.
    field = gain + exponent(max(peak,floatmin(Float64))) + 1
    seed = iszero(data) ? field : max(field,exponent(data)+1)
    # The material pullback precedes removal of the seed scale. It can
    # multiply a field times its residual by cb for conductivity, or by
    # cb * eps0/dt (the inverse relative denominator) for permittivity.
    # A small current alone does not ensure a small material derivative.
    material = gain + max(0, exponent(ctx.g.epsdt) + 1)
    return clamp(min(max(128,2gain+64),960-gain-seed,960-2seed,
                     960-seed-field-material),0,960)
end

# Survey plans own the samples and source densities. The forward and reverse
# passes must read the same values throughout the inversion.
function _ad3_sweep(grid,model,ctx,src,rx,current,observed,cells,window,pole_gradients,
                    block_size,seeds,weight,survey_loss;segment_size=nothing,workspace=nothing)
    block_size > 0 || throw(ArgumentError("block_size must be positive"))
    isnothing(segment_size) || (segment_size > 0 && segment_size % block_size == 0) ||
        throw(ArgumentError("segment_size must be a positive multiple of block_size"))
    npoles = length(model.strengths)
    if pole_gradients
        for i in cells
            site = _yee3_site_properties(model,i)
            for p in 1:npoles
                _r3_active_pole(site,p)
            end
        end
    end
    # Permittivity and conductivity enter only ca, cb and cp. The pole
    # recurrences stay constant unless strengths and times are differentiated.
    amp = (; ctx.dc.ca,ctx.dc.cb,ctx.dc.cp)
    pol = (; ctx.dc.c1,ctx.dc.c0,ctx.dc.c2)
    fresh = isnothing(workspace)
    (; state,boundaries,state_bar,amp_bar,pol_bar,rows,rows_bar,fixed,record) =
        fresh ? _ad3_workspace(ctx,npoles;pole_gradients) : workspace
    if !fresh
        pole_gradients && (isnothing(pol_bar) || isnothing(fixed.pol)) &&
            throw(ArgumentError("the Enzyme workspace was made without pole_gradients"))
        # The step and its reverse index these arrays without bounds checks.
        workspace.layout == (ctx.g.n,ctx.g.p,npoles) && map(size,Tuple(amp_bar)) == map(size,Tuple(amp)) &&
            (isnothing(pol_bar) || map(size,Tuple(pol_bar)) == map(size,Tuple(pol))) ||
            throw(DimensionMismatch("the Enzyme workspace belongs to another grid or model layout"))
        _yee3_initialize!(state,ctx.g,nothing,true)
        foreach(group -> foreach(a -> fill!(a,0.0),group),(state_bar...,amp_bar))
        pole_gradients && foreach(a -> fill!(a,0.0),pol_bar)
    end
    nt = length(current)
    span = min(block_size,nt)
    nblocks = cld(nt,span)
    # Blocks per segment. Without a second level, one segment holds every block.
    per = isnothing(segment_size) ? nblocks : min(segment_size ÷ span,nblocks)
    nsegments = cld(nblocks,per)
    # Outer level: the state at the start of every segment after the first.
    # With one block per segment the working state itself holds the start of
    # the last segment, so that state is not copied.
    _field_mode_3d(ctx.flush) do
        for s in 1:nsegments-1
            for n in (s-1)*per*span+1:s*per*span
                _count_point(_POINT_AD_STEP_3D,1,0)
                _yee3_fast_step!(state,amp,pol,ctx.profiles,ctx.g,src,current[n])
                _count_point(_POINT_AD_STEP_3D,1,1)
            end
            if !(per == 1 && s == nsegments-1)
                # A marked part allocates nothing (see `_count_point`), so the boundary is created first.
                slot = _ad3_slot!(boundaries,s,state)
                _count_point(_POINT_AD_SAVE_3D,1,0)
                _copy_arrays!(slot,state)
                _count_point(_POINT_AD_SAVE_3D,1,1)
            end
        end
    end

    pol_arg = pole_gradients ? Enzyme.Duplicated(pol,pol_bar) : Enzyme.Const(pol)
    state_bytes = sum(group -> sum(sizeof,group), state)
    # Only the coefficients of the window, the bounding box of the selected anchors,
    # are differentiated; the record of one block holds what their derivative needs.
    source_activity = Val(_ad3_source_active(window,src))
    copyto!(fixed.ca,amp.ca); copyto!(fixed.cb,amp.cb); copyto!(fixed.cp,amp.cp)
    pole_gradients && _copy_arrays!(fixed.pol,pol)
    span_record = isnothing(window) ? 0 : 3*window.cells*span
    resize!(record.e,span_record); resize!(record.f,span_record)
    resize!(record.q,span_record*npoles); resize!(record.n,pole_gradients ? span_record : 0)
    foreach(a -> fill!(a,0.0),rows_bar)
    poles = Val(pole_gradients)
    ordinary = tiny = 0.0
    loss_parts = zeros(2)
    extra = _ad3_seed_shift(ctx,current,isnothing(seeds) ? observed : seeds)
    isnothing(seeds) || (extra = _r3_weighted_seed_shift(extra,weight,seeds))
    seed_scale = ldexp(1.,extra)
    for s in nsegments:-1:1
        head,tail = (s-1)*per+1,min(s*per,nblocks)
        # Inner level: the state at the start of every block of the segment
        # after its first. The last of them stays in the working state, which
        # already holds the start of the last segment.
        if head < tail && s < nsegments
            if s == 1
                _yee3_initialize!(state,ctx.g,nothing,true)
            else
                _count_point(_POINT_AD_RESTORE_3D,1,0)
                _copy_arrays!(state,boundaries[s-1])
                _count_point(_POINT_AD_RESTORE_3D,1,1)
            end
        end
        _field_mode_3d(ctx.flush) do
            for b in head:tail-1
                for n in (b-1)*span+1:b*span
                    _count_point(_POINT_AD_STEP_3D,1,0)
                    _yee3_fast_step!(state,amp,pol,ctx.profiles,ctx.g,src,current[n])
                    _count_point(_POINT_AD_STEP_3D,1,1)
                end
                if b < tail-1
                    slot = _ad3_slot!(boundaries,nsegments+b-head,state)
                    _count_point(_POINT_AD_SAVE_3D,1,0)
                    _copy_arrays!(slot,state)
                    _count_point(_POINT_AD_SAVE_3D,1,1)
                end
            end
        end
        for b in tail:-1:head
            # The reverse of a block overwrites its start state, which is not needed again.
            start = if b > head
                b == tail ? state : boundaries[nsegments-1+b-head]
            elseif s == 1
                _yee3_initialize!(state,ctx.g,nothing,nblocks > 1)
                state
            elseif per == 1 && s == nsegments
                state
            else
                boundaries[s-1]
            end
            _count_point(_POINT_AD_BLOCK_3D,min(b*span,nt)-(b-1)*span,0)
            _field_mode_3d(ctx.flush) do
                Enzyme.autodiff(Enzyme.Reverse,_ad3_window_block!,Enzyme.Active,
                    Enzyme.Duplicated(start,state_bar), Enzyme.Duplicated(amp,amp_bar), pol_arg,
                    Enzyme.Duplicated(rows,rows_bar), Enzyme.Const(fixed),
                    Enzyme.Const(ctx.profiles), Enzyme.Const(ctx.g), Enzyme.Const(src),
                    Enzyme.Const(rx), Enzyme.Const(current), Enzyme.Const(observed),
                    Enzyme.Const(window), Enzyme.Const(record), Enzyme.Const(poles),
                    Enzyme.Const((b-1)*span+1), Enzyme.Const(min(b*span,nt)), Enzyme.Const(loss_parts),
                    Enzyme.Const(seeds),Enzyme.Const(source_activity),Enzyme.Const(seed_scale))
            end
            _count_point(_POINT_AD_BLOCK_3D,min(b*span,nt)-(b-1)*span,1)
            ordinary += loss_parts[1]
            tiny += loss_parts[2]
        end
    end
    misfit = isnothing(seeds) ? _receiver_loss((ordinary,tiny)) : survey_loss
    isfinite(misfit) || throw(DomainError(misfit,"3D waveform loss exceeds Float64 range"))
    bars = pole_gradients ? (; amp_bar...,pol_bar...) : (; amp_bar...)
    gradient = _ad3_material_gradient(model,bars,cells,grid.dt,Val(pole_gradients))
    _r3_rescale_gradient!(gradient,weight,fld(exponent(weight),2)+extra)
    fields = (gradient.eps_inf,gradient.sigma,gradient.strengths...,gradient.relaxation_times...)
    all(a -> all(isfinite,a),fields) || throw(DomainError(misfit,"nonfinite 3D material gradient"))
    # States held: the start of every later segment, the starts of the later
    # blocks of one segment and, as the last of these, the working state.
    held = nsegments-1 + per-1
    stats = (; block_size=span, nblocks, segment_size=min(per*span,nt), nsegments, checkpoints=held, state_bytes,
             checkpoint_bytes=Base.checked_mul(held,state_bytes),
             replayed_steps=((nsegments-1)*per + nblocks-nsegments)*span,
             record_bytes=sizeof(record.e)+sizeof(record.f)+sizeof(record.q)+sizeof(record.n))
    return (; misfit,gradient,stats)
end

# Workspace of one Enzyme shot: the states held, whose last is the working state
# (a single block holds none but still needs one), the shadow of the working state,
# the arrays of `_ad3_shadow_bytes`, and the record of one block.
_ad3_shot_bytes(stats,shadow_bytes) =
    Base.checked_add(Base.checked_mul(max(stats.checkpoints,1) + 1,stats.state_bytes),shadow_bytes,stats.record_bytes)

# The same bound before the shot runs, from its schedule: blocks of `block`
# steps in segments of `segment` steps (nothing for one level), with the record
# of R bytes per step.
function _ad3_shot_bytes(nt,block,segment,state_bytes,record_step_bytes,shadow_bytes)
    span = min(block,nt)
    nblocks = cld(nt,span)
    per = isnothing(segment) ? nblocks : min(segment ÷ span,nblocks)
    held = cld(nblocks,per)-1 + per-1
    return Base.checked_add(Base.checked_mul(max(held,1) + 1,state_bytes),shadow_bytes,
                            Base.checked_mul(record_step_bytes,span))
end

# Allow for a full block of receiver residuals on the Enzyme tape and for
# every returned gradient channel. The survey already owns the observations.
function _ad3_batch_bytes(nt,block,segment,state_bytes,record_step_bytes,shadow_bytes,nrx,ncells,nfit)
    workspace = _ad3_shot_bytes(nt,block,segment,state_bytes,record_step_bytes,shadow_bytes)
    samples = Base.checked_mul(min(block,nt),nrx)
    channels = Base.checked_mul(2,Base.checked_add(1,nfit))
    values = Base.checked_add(samples,Base.checked_mul(channels,ncells))
    return Base.checked_add(workspace,Base.checked_mul(sizeof(Float64),values))
end

# Shadows and constant copies of the differentiated coefficients (ca, cb and one cp per
# pole on every voxel, with pole gradients also c1, c0 and c2 per pole), and the three row
# buffers of `_ad3_workspace` with their shadows.
_ad3_shadow_bytes(grid::YeeGrid3D,npoles,poles::Bool) =
    Base.checked_add(Base.checked_mul(2*sizeof(Float64)*(2 + npoles + 3npoles*poles),prod(size(grid))),
                     6*sizeof(Float64)*grid.nx)

# Pauses of the collector for concurrent Enzyme shots, per thread: only the outermost pause of
# a thread switches the collector off and only its end restores it, so that calls whose pauses
# overlap on one thread cannot leave it off.
const _GC_PAUSES = Dict{Int,Tuple{Int,Bool}}()
const _GC_PAUSE_LOCK = ReentrantLock()
function _pause_collector()
    thread = Threads.threadid()
    lock(_GC_PAUSE_LOCK) do
        depth,was_enabled = get(_GC_PAUSES,thread,(0,true))
        depth == 0 && (was_enabled = GC.enable(false))
        _GC_PAUSES[thread] = (depth+1,was_enabled)
    end
    return thread
end
function _resume_collector(thread)
    Threads.threadid() == thread || error("the collector must be resumed on the thread that paused it")
    # The resume must happen even when an interrupt arrives while it waits for the lock; the
    # interrupt is raised once the collector is resumed. The critical section does not yield.
    pending = nothing
    while true
        try
            lock(_GC_PAUSE_LOCK)
            break
        catch err
            err isa InterruptException || rethrow()
            pending = err
        end
    end
    try
        depth,was_enabled = _GC_PAUSES[thread]
        if depth == 1
            delete!(_GC_PAUSES,thread)
            GC.enable(was_enabled)
        else
            _GC_PAUSES[thread] = (depth-1,was_enabled)
        end
    finally
        unlock(_GC_PAUSE_LOCK)
    end
    isnothing(pending) || throw(pending)
    return nothing
end

# Run `shot(k)` for every index in `active` and return the results in a vector of length `ns`.
# With several threads the shots run concurrently, but only while the collector is paused, so that no
# collection starts while another thread executes Enzyme-generated code.
# Shots that need differently compiled code have different `variant(k)`; the first shot of every
# variant that is not yet in `compiled` runs alone, so that Enzyme compiles while the collector
# runs, and the variant is added to `compiled`. A caller that differentiates the same code again,
# as every gradient of one inversion does, passes the same set. The other shots run in
# groups that fit in three quarters of the free memory, with `bytes(k)` the largest memory of shot
# k. Every shot has its own shadow arrays, so the shots stay independent on the interactive threads
# of a process with one default thread, where Enzyme generates no atomic updates (`_shot_pool`).
function _concurrent_enzyme_shots(shot,active,ns;variant=Returns(nothing),bytes=Returns(0),compiled=Set{Any}())
    pool,threads = _shot_pool()
    out = Vector{Any}(nothing,ns)
    queue = collect(active)
    for k in active
        variant(k) in compiled && continue
        out[k] = shot(k)
        push!(compiled,variant(k))
        filter!(!=(k),queue)
    end
    while !isempty(queue)
        # Only shots in the same batch hold their workspaces concurrently.
        # A large later shot must not force smaller earlier ones to run alone.
        remaining = Sys.free_memory() ÷ 4 * 3
        width = 0
        for k in Iterators.take(queue, threads)
            need = bytes(k)
            need <= remaining || break
            remaining -= need
            width += 1
        end
        batch = splice!(queue,1:max(width,1))
        if width < 2
            for k in batch
                out[k] = shot(k)
            end
            continue
        end
        # The collection before the pause, like any collection, waits until every thread
        # reaches a safepoint (a compiled loop without one delays it).
        GC.gc()
        # `GC.enable` acts on the thread that calls it, and a task that waits may resume on
        # another thread. The collector is therefore paused and resumed by an `@async` task,
        # which does not migrate, inside a short-lived task of the shot pool, which `@async`
        # pins to its thread in place of the caller (under --threads=1,N the default pool
        # may be busy). Every shot ends before the collector may run again, also when one
        # of them fails or the pause is interrupted; the error is returned as a value.
        helper = Threads.@spawn pool fetch(@async begin
            thread = _pause_collector()
            tasks = Task[]
            try
                for k in batch
                    push!(tasks,Threads.@spawn pool shot(k))
                end
                (true,_fetch_shots(tasks))
            catch err
                (false,err)
            finally
                # Every shot ends before the collector may run again, also when interrupts
                # arrive meanwhile; the last of them is raised once the collector is resumed.
                pending = nothing
                for task in tasks
                    while !istaskdone(task)
                        try
                            wait(task)
                        catch err
                            err isa InterruptException && (pending = err)
                        end
                    end
                end
                _resume_collector(thread)
                isnothing(pending) || throw(pending)
            end
        end)
        # The caller also owns the lifetime of the helper and its GC pause.
        completed,results = only(_fetch_shots((helper,)))
        completed || throw(results)
        for (k,result) in zip(batch,results)
            out[k] = result
        end
    end
    return out
end
