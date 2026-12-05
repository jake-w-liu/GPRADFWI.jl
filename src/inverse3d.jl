# The same link adjoints run on native host arrays and accelerator arrays.
# For component u and cyclic directions (u,v,w), curl[u] = Dv field[w] - Dw field[v].
@inline _r3_next(u) = u == 3 ? 1 : u+1
@inline _r3_offset(u) = CartesianIndex(Int(u==1),Int(u==2),Int(u==3))

@inline function _r3_stretch_bar!(psi, profile, I, axis, g, magnetic, b)
    d = I[axis]
    strip = magnetic ? _hstrip(d,g.n[axis],g.p[axis]) : _estrip(d,g.n[axis],g.p[axis])
    raw = profile.ik[d]*b
    if strip != 0
        loc = axis==1 ? (strip,I[2],I[3]) : (axis==2 ? (I[1],strip,I[3]) : (I[1],I[2],strip))
        raw += _stretch_bar!(psi,loc,profile,d,b)
    end
    return raw
end

@inline function _r3_reverse_e!(::Val{U}, I, d, qh, qe, dc, profiles, g, slots,
                                 tape, qtape, grad, sens, n, material) where U
    v,w = _r3_next(U),_r3_next(_r3_next(U))
    if _yee3_eactive(Val(U),I[1],I[2],I[3],g.n)
        # E_u is differentiated along w by H_v and along v by H_w.
        a,b = qh[2v-1],qh[2w]
        eb = d.E[U][I] + (a[I-_r3_offset(w)]-a[I]) + (b[I-_r3_offset(v)]-b[I])
        for p in _yee3_poles(dc.cp)
            eb += _yee3_coeff(dc.c2,material,p)*d.Q[U][I,p]
        end
        forcing_bar = _yee3_coeff(dc.cb,material)*eb
        old_bar = _yee3_coeff(dc.ca,material)*eb
        slot = slots[I]
        permittivity_bar = g.epsdt*forcing_bar
        e0,e1 = zero(eb),zero(eb)
        if slot != 0
            e0,e1 = tape[slot,U,n],tape[slot,U,n+1]
            # Implicit Ampere balance includes the impressed current at the source.
            grad.e[slot] += permittivity_bar*(e0-e1)
            grad.s[slot] -= forcing_bar*(e0+e1)/2
        end
        for p in _yee3_poles(dc.cp)
            qb = d.Q[U][I,p]
            if slot != 0 && size(qtape,3)>0
                # Both the ADE and the implicit Ampere solve depend on the same weights.
                weight_bar = qb-permittivity_bar
                grad.de[slot,p] += weight_bar*(sens.old[slot,p]*e0 + sens.new[slot,p]*e1)
                grad.tau[slot,p] += weight_bar*(sens.a_t[slot,p]*qtape[slot,U,p,n] +
                                     sens.old_t[slot,p]*e0 + sens.new_t[slot,p]*e1)
            end
            old_bar += _yee3_coeff(dc.c0,material,p)*qb
            d.Q[U][I,p] = _yee3_coeff(dc.c1,material,p)*qb + _yee3_coeff(dc.cp,material,p)*eb
        end
        d.E[U][I] = old_bar
        qe[2U-1][I] = _r3_stretch_bar!(d.psiE[2U-1],profiles[v],I,v,g,false,forcing_bar*g.invh[v])
        qe[2U][I] = _r3_stretch_bar!(d.psiE[2U],profiles[w],I,w,g,false,-forcing_bar*g.invh[w])
    end
    return nothing
end

@inline function _r3_reverse_h!(::Val{U}, I, d, qe, qh, profiles, g) where U
    v,w = _r3_next(U),_r3_next(_r3_next(U))
    if _yee3_hactive(Val(U),I[1],I[2],I[3],g.n)
        a,b = qe[2v-1],qe[2w]
        hb = d.H[U][I] + (a[I]-a[I+_r3_offset(w)]) + (b[I]-b[I+_r3_offset(v)])
        d.H[U][I] = hb
        qh[2U-1][I] = _r3_stretch_bar!(d.psiH[2U-1],profiles[v],I,v,g,true,-g.dtmu*g.invh[v]*hb)
        qh[2U][I] = _r3_stretch_bar!(d.psiH[2U],profiles[w],I,w,g,true,g.dtmu*g.invh[w]*hb)
    end
    return nothing
end

@kernel function _r3_e_bar!(d,qh,qe,dc,profiles,g,slots,tape,qtape,grad,sens,n)
    I = @index(Global,Cartesian)
    @inbounds begin
        material = _yee3_material_index(dc,I[1],I[2],I[3])
        _r3_reverse_e!(Val(1),I,d,qh,qe,dc,profiles,g,slots,tape,qtape,grad,sens,n,material)
        _r3_reverse_e!(Val(2),I,d,qh,qe,dc,profiles,g,slots,tape,qtape,grad,sens,n,material)
        _r3_reverse_e!(Val(3),I,d,qh,qe,dc,profiles,g,slots,tape,qtape,grad,sens,n,material)
    end
end

@kernel function _r3_h_bar!(d,qe,qh,profiles,g)
    I = @index(Global,Cartesian)
    @inbounds begin
        _r3_reverse_h!(Val(1),I,d,qe,qh,profiles,g)
        _r3_reverse_h!(Val(2),I,d,qe,qh,profiles,g)
        _r3_reverse_h!(Val(3),I,d,qe,qh,profiles,g)
    end
end

@inline function _r3_save_component!(tape,qtape,e,q,k,cell,u,n,nvoxels)
    @inbounds begin
        tape[k,u,n+1]=e[cell]
        for p in axes(qtape,3)
            qtape[k,u,p,n+1]=q[cell+(p-1)*nvoxels]
        end
    end
    return nothing
end

@kernel function _r3_record!(state,cells,tape,qtape,receiver_nodes,components,record,n,nvoxels)
    k = @index(Global,Linear)
    @inbounds begin
        if k<=size(tape,1)
            cell=cells[k]
            _r3_save_component!(tape,qtape,state.E[1],state.Q[1],k,cell,1,n,nvoxels)
            _r3_save_component!(tape,qtape,state.E[2],state.Q[2],k,cell,2,n,nvoxels)
            _r3_save_component!(tape,qtape,state.E[3],state.Q[3],k,cell,3,n,nvoxels)
        end
        if k<=length(components)
            c=components[k]
            cell=receiver_nodes[k]
            record[n,k]=_yee3_read_at(state.E,state.H,cell,c)
        end
    end
end

@kernel function _r3_inject!(d,nodes,components,group_start,order,residual,n)
    k = @index(Global,Linear)
    @inbounds begin
        r=order[group_start[k]]
        c=components[r]
        cell=nodes[r]
        b=zero(eltype(residual))
        for t in group_start[k]:(group_start[k+1]-1)
            b += residual[n,order[t]]
        end
        if c==1
            d.E[1][cell] += b
        elseif c==2
            d.E[2][cell] += b
        elseif c==3
            d.E[3][cell] += b
        elseif c==4
            d.H[1][cell] += b
        elseif c==5
            d.H[2][cell] += b
        else
            d.H[3][cell] += b
        end
    end
end

function _r3_inputs(grid,source,rx,waveform,observed)
    waveform isa AbstractVector{<:Real} && !isempty(waveform) ||
        throw(ArgumentError("a shot needs a nonempty real current waveform"))
    !isempty(rx) || throw(ArgumentError("a shot needs at least one receiver"))
    observed isa AbstractMatrix{<:Real} && size(observed)==(length(waveform),length(rx)) ||
        throw(DimensionMismatch("observations must be a real nt × nreceivers matrix"))
    all(isfinite,observed) || throw(ArgumentError("observations must be finite"))
    return _yee3_point(grid,source;source=true),map(r->_yee3_point(grid,r),rx)
end

function _r3_plan(grid,source,rx,waveform,observed,backend,T)
    src,specs=_r3_inputs(grid,source,rx,waveform,observed)
    lin=LinearIndices((grid.nx,grid.ny,grid.nz))
    nodes=[lin[r[1],r[2],r[3]] for r in specs]
    components=[r[4] for r in specs]
    indices=sortperm(1:length(rx);by=r->(components[r],nodes[r]))
    starts=[1]
    for k in 2:length(indices)
        a,b=indices[k-1],indices[k]
        if nodes[a]!=nodes[b] || components[a]!=components[b]
            push!(starts,k)
        end
    end
    push!(starts,length(rx)+1)
    upload(x)=_upload(backend,Int,x)
    density=_yee3_density(waveform,prod(grid.spacing),T)
    return (;src,density,points=specs,observed=Array{Float64}(observed),nodes=upload(nodes),
             components=upload(components),order=upload(indices),group_start=upload(starts))
end

function _r3_mask_cells(grid,mask)
    size(mask)==(grid.nx,grid.ny,grid.nz) || throw(DimensionMismatch("the 3D mask must match the grid"))
    eltype(mask)===Bool || throw(ArgumentError("the 3D mask must be boolean"))
    cells=findall(vec(Array(mask)))
    isempty(cells) && throw(ArgumentError("the 3D mask must include at least one voxel"))
    return cells
end

function _r3_domain(grid,mask,backend)
    cells=_r3_mask_cells(grid,mask)
    index_type=length(cells)<=typemax(Int32) ? Int32 : Int
    slots=zeros(index_type,size(mask))
    slots[cells]=eachindex(cells)
    return (;cells,device_cells=_upload(backend,Int,cells),slots=_upload(backend,index_type,slots))
end

function _r3_active_pole(model,p,I)
    de=_yee3_sample(model.strengths[p],I)
    tau=_yee3_sample(model.relaxation_times[p],I)
    tau>0 || throw(DomainError(tau,"pole gradients require positive relaxation times at selected voxels"))
    return de,tau
end

function _r3_pole_sens(grid,model,cells,backend,T,requested)
    np=requested ? length(model.strengths) : 0
    a_t,old,new,old_t,new_t=ntuple(_->Matrix{Float64}(undef,length(cells),np),5)
    for p in 1:np, (k,I) in pairs(cells)
        de,tau=_r3_active_pole(model,p,I)
        a,_,o,w=_yee3_relaxation(grid.dt,tau)
        old[k,p],new[k,p]=o,w
        if _yee3_stiff(grid.dt,tau)
            a_t[k,p]=0.0
            old_t[k,p]=de/grid.dt
            new_t[k,p]=-old_t[k,p]
        else
            ra=(grid.dt/tau)*a
            a_t[k,p]=ra/tau
            old_t[k,p]=de*((o-ra)/tau)
            new_t[k,p]=-de*(o/tau)
        end
    end
    return map(x->_upload(backend,T,x),(;a_t,old,new,old_t,new_t))
end

function _r3_workspace(grid,backend,np,T,nc,np_grad,nt,trace_length)
    dims = size(grid)
    state = _yee3_state(backend,(n=dims,p=grid.npml),np,T)
    # All shots start at rest. History column one therefore stays zero
    # across shots. Every subsequent column used by a shot is overwritten.
    tape = KA.zeros(backend,T,nc,3,nt+1)
    qtape = KA.zeros(backend,T,nc,3,np_grad,nt+1)
    # Ragged shots use the leading nt*nr entries. One buffer holds the gather
    # during propagation and then the receiver cotangent during the transpose.
    trace = KA.allocate(backend,T,(trace_length,))
    host_trace = backend isa KA.CPU ? trace : Vector{T}(undef,trace_length)
    residual = T===Float64 ? host_trace : Vector{Float64}(undef,trace_length)
    flux() = ntuple(_ -> KA.zeros(backend,T,dims...),6)
    transpose = if nc > 0
        grad = (e=KA.zeros(backend,T,nc),s=KA.zeros(backend,T,nc),
                de=KA.zeros(backend,T,nc,np_grad),tau=KA.zeros(backend,T,nc,np_grad))
        (;qe=flux(),qh=flux(),grad)
    end
    return (;state,tape,qtape,transpose,trace,host_trace,residual)
end

# Split a survey weight around each waveform residual using an exact binary
# scale. This keeps a weighted loss representable even when r² alone is not.
@inline function _r3_scaled_residual(predicted,observed,shift)
    r=Float64(predicted)-observed
    if isfinite(r) || shift>=0
        return ldexp(r,shift)
    end
    return ldexp(Float64(predicted),shift)-ldexp(observed,shift)
end

function _r3_rescale_gradient!(gradient,weight,seed_shift)
    if weight!=1 || seed_shift!=0
        mantissa,power=frexp(weight)
        function scaled(x)
            fraction,exponent_x=frexp(x)
            return ldexp(mantissa*fraction,power-seed_shift+exponent_x)
        end
        for field in (gradient.eps_inf,gradient.sigma,gradient.strengths...,gradient.relaxation_times...)
            field .= scaled.(field)
        end
    end
    return gradient
end

function _r3_shot(grid,prepared,plan,domain,sens,::Type{T}; reverse=true,workspace=nothing,
                  weight::Float64=1.,saved_seed=nothing) where T
    bk,g,dc=prepared.backend,prepared.g,prepared.dc
    np=length(_yee3_poles(dc.cp))
    nc=reverse ? length(domain.cells) : 0
    nt,nr=size(plan.observed)
    np_grad=reverse ? size(sens.old,2) : 0
    fresh=isnothing(workspace)
    samples=length(plan.observed)
    buffers=fresh ? _r3_workspace(grid,bk,np,T,nc,np_grad,nt,samples) : workspace
    (;state,tape,qtape)=buffers
    _yee3_initialize!(state,g,nothing,!fresh)
    rec=reshape(view(buffers.trace,1:samples),nt,nr)
    if reverse
        measure=_r3_record!(bk,128)
        for n in 1:nt
            _yee3_step!(prepared,state,plan.src,plan.density[n])
            measure(state,domain.device_cells,tape,qtape,plan.nodes,plan.components,rec,n,prod(g.n);ndrange=max(nr,nc))
        end
    else
        # A line-search trial needs only the forward receiver traces.
        recorder=prepared.native===Val(true) ? (;points=plan.points,values=rec) :
                                              (;nodes=plan.nodes,components=plan.components,values=rec)
        for n in 1:nt
            _yee3_step!(prepared,state,plan.src,plan.density[n],recorder,n)
        end
    end
    KA.synchronize(bk)
    bk isa KA.CPU || copyto!(buffers.host_trace,1,buffers.trace,1,samples)
    recorded=reshape(view(buffers.host_trace,1:samples),nt,nr)
    residual=T===Float64 ? recorded : reshape(view(buffers.residual,1:samples),nt,nr)
    shift=fld(exponent(weight),2)
    if iszero(shift)
        residual .= Float64.(recorded) .- plan.observed
    else
        residual .= _r3_scaled_residual.(recorded,plan.observed,shift)
    end
    all(isfinite,residual) || throw(DomainError(extrema(residual),"nonfinite 3D waveform residual"))
    residual_norm=norm(residual)*sqrt(ldexp(weight,-2shift))
    misfit=(0.5*residual_norm)*residual_norm
    isfinite(misfit) || throw(DomainError(misfit,"3D waveform loss exceeds Float64 range"))
    isnothing(saved_seed) || copyto!(saved_seed,residual)
    reverse || return (;misfit,residual_norm)
    if T!==Float64
        peak=maximum(abs,residual)
        extra=weight!=1 && peak>floatmax(T) ? exponent(floatmax(T))-exponent(peak)-1 : 0
        if weight!=1 && 0<peak<floatmin(T)
            extra=-exponent(peak)
        end
        recorded .= ldexp.(residual,extra)
        shift+=extra
        all(isfinite,recorded) || throw(DomainError(extrema(residual),"receiver residual exceeds the adjoint precision"))
    end
    bk isa KA.CPU || copyto!(buffers.trace,1,buffers.host_trace,1,samples)
    # Reuse primal field and CPML storage for the identically zero terminal adjoint.
    _yee3_initialize!(state,g,nothing,true)
    (;qe,qh,grad)=buffers.transpose
    if !fresh
        for group in (qe,qh,grad), a in group
            fill!(a,zero(T))
        end
    end
    inject=_r3_inject!(bk,128)
    electric=_r3_e_bar!(bk,(8,4,4))
    magnetic=_r3_h_bar!(bk,(8,4,4))
    for n in nt:-1:1
        inject(state,plan.nodes,plan.components,plan.group_start,plan.order,rec,n;ndrange=length(plan.group_start)-1)
        electric(state,qh,qe,dc,prepared.profiles.e,g,domain.slots,tape,qtape,grad,sens,n;ndrange=g.n)
        magnetic(state,qe,qh,prepared.profiles.h,g;ndrange=g.n)
    end
    KA.synchronize(bk)
    de,tau=Float64.(Array(grad.de)),Float64.(Array(grad.tau))
    gradient=(eps_inf=Float64.(Array(grad.e)),sigma=Float64.(Array(grad.s)),
              strengths=ntuple(p->de[:,p],np_grad),relaxation_times=ntuple(p->tau[:,p],np_grad))
    _r3_rescale_gradient!(gradient,weight,shift)
    all(a -> all(isfinite,a),(gradient.eps_inf,gradient.sigma,gradient.strengths...,gradient.relaxation_times...)) ||
        throw(DomainError(misfit,"nonfinite 3D material gradient"))
    stats=(;masked_voxels=nc,time_steps=nt,field_precision=T,
            electric_tape_bytes=sizeof(T)*3nc*(nt+1),polarization_tape_bytes=sizeof(T)*3nc*(nt+1)*np_grad)
    return (;misfit,gradient,stats,residual_norm)
end

"""
    gradient3d(grid, model, source, receivers, waveform, observed;
               mask=trues(grid.nx,grid.ny,grid.nz), pole_gradients=false,
               backend=nothing, precision)

Compute the unweighted half-squared receiver residual and its discrete adjoint.
The gradient contains physical derivatives in column-major mask order for
`eps_inf` and `sigma`. With `pole_gradients=true`, `strengths` and
`relaxation_times` each contain one vector per pole. Selected strength/time
pairs require positive relaxation times. At zero strength the strength derivative
is one-sided and the relaxation-time derivative vanishes. Electric and magnetic receiver
samples may appear in any order and may be repeated.

Forward and transpose kernels execute on the selected backend. Host arrays
carry the returned gradient. The time history stores three electric samples per
selected voxel per time level, plus three polarization samples per requested
pole for strength/time derivatives. `stats` reports both tape payloads.
"""
function gradient3d(grid::YeeGrid3D,model::DebyeModel3D,source::YeePoint3D,receivers,waveform,observed;
                    mask=trues(grid.nx,grid.ny,grid.nz),pole_gradients::Bool=false,
                    backend=nothing,precision::Type=_field_precision(backend))
    precision in (Float32,Float64) || throw(ArgumentError("field precision must be Float32 or Float64"))
    bk=isnothing(backend) ? KA.CPU() : backend
    prepared=_yee3_prepare(grid,model,backend,precision;compact=true)
    domain=_r3_domain(grid,mask,bk)
    plan=_r3_plan(grid,source,receivers,waveform,observed,bk,precision)
    sens=_r3_pole_sens(grid,model,domain.cells,bk,precision,pole_gradients)
    result=_r3_shot(grid,prepared,plan,domain,sens,precision)
    return (;result.misfit,result.gradient,result.stats)
end

function _r3_edges(grid,mask,cells)
    lookup=zeros(Int,size(mask))
    lookup[cells]=eachindex(cells)
    edges=Tuple{Int,Int,Float64}[]
    cart=CartesianIndices(mask)
    for (a,linear) in pairs(cells)
        i=cart[linear]
        for axis in 1:3
            if i[axis]<size(mask,axis)
                b=lookup[i+_r3_offset(axis)]
                b>0 && push!(edges,(a,b,prod(grid.spacing)/grid.spacing[axis]^2))
            end
        end
    end
    return edges
end

function _r3_penalty!(gradient,x,edges,lambda,stride,offset)
    value=0.0
    (iszero(lambda) || iszero(offset)) && return value
    for (a,b,weight) in edges
        ka,kb=(a-1)*stride+offset,(b-1)*stride+offset
        difference=x[ka]-x[kb]
        w=lambda*weight
        value += w*difference^2
        if gradient!==nothing
            update=2w*difference
            gradient[ka]+=update
            gradient[kb]-=update
        end
    end
    return value
end

"""
    run_fwi3d(grid, initial, sources, receivers, waveforms, observations, mask;
              param_type=:eps_inf, backend=nothing, gradient_backend=:adjoint, kwargs...)

Fit one isotropic 3D material to a survey of electric dipole sources. Supply
a shared receiver list or one list per source. Shot durations and channel
counts may differ. The objective sums each half-squared waveform residual
times its nonnegative `shot_weights` entry. Receiver samples retain their
electric-field (V/m) or magnetic-field (A/m) units.

Bounded L-BFGS fits `:eps_inf`, `:sigma` or interleaved `:both` under
`lower_bound/upper_bound` and `lower_bound_sigma/upper_bound_sigma`.
`eps_scale` and `sigma_scale` set physical parameter step units. Optional
`lambda` and `lambda_sigma` penalize the squared spatial gradients of the
respective maps, integrated over neighboring selected voxels with the physical
grid spacings. These three modes fix all Debye poles.

`param_type=:material` fits ε∞, σ and every Debye pole in each selected voxel.
Its physical coordinates are interleaved as `(ε∞, σ, Δε₁, τ₁, Δε₂, τ₂, …)`
in column-major voxel order, with τ in seconds. Strengths can start at zero.
Fitted relaxation times must be positive. A model with zero poles uses the same coordinates as `:both`.
Set `strength_bounds=(lower, upper)` and `tau_bounds=(lower, upper)`, with a scalar
or one value per pole on either side. The default lower bound is zero for strength
and √eps(Float64) times the smallest selected initial time for each pole, with a
positive floating-point floor. The default upper bound is unbounded. Equal bounds fix
a coordinate. `strength_scales` and `tau_scales` default to the median selected initial
value. A zero median strength uses the largest selected strength, or one if all are zero.
`lambda_strength` and `lambda_tau` weight the same physical spatial-gradient
penalty per pole. These scales and weights may also be scalars or per-pole lists.
The default adjoint runs all field updates on `backend`. The optional
`:enzyme` gradient uses the CPU Float64 implementation. With more than one
Julia thread it runs the shots of one gradient concurrently, as many as fit
in half of the free memory, and pauses garbage collection while they run.

Return `model`, `eps_inf_est`, `sigma_est`, `x`, `n_iter`, and the
objective, gradient and line-search histories of the accepted iterates.
The material mode also returns the final packed physical `gradient` and
`loss_reg_strength_history` and `loss_reg_tau_history`, each a tuple per iterate.

With `gradient_backend=:enzyme`, `block_size` and `segment_size` set the
schedule of the reverse sweep as in [`ad_gradient3d`](@ref). By default each
shot uses the two-level schedule of least memory for its own `nt`. The shots
of one gradient run concurrently when Julia has several threads. Start Julia
with `--threads=1,N` for this: with more than one default thread, Enzyme
generates atomic updates that about double the time of every shot.
`max_iter` limits the accepted updates and `verbose` prints each iterate.
`callback` is called as in [`run_fwi_multisource`](@ref). The material mode
adds `loss_reg_strength` and `loss_reg_tau` to its named tuple. `precision`
selects `Float32` or `Float64` fields for the objective and the adjoint.
"""
function run_fwi3d(grid::YeeGrid3D,initial::DebyeModel3D,sources,receivers,waveforms,observations,mask;
                   param_type::Symbol=:eps_inf, max_iter::Int=30,
                   lower_bound::Real=1., upper_bound::Real=25.,
                   lower_bound_sigma::Real=0.,upper_bound_sigma::Real=.1,
                   eps_scale::Real=1., sigma_scale::Real=.005, lambda::Real=0.,
                   lambda_sigma::Real=0.,strength_bounds=nothing,tau_bounds=nothing,
                   strength_scales=nothing,tau_scales=nothing,lambda_strength=nothing,lambda_tau=nothing,
                   shot_weights=ones(length(sources)),backend=nothing,
                   precision::Type=_field_precision(backend),gradient_backend::Symbol=:adjoint,
                   block_size::Union{Nothing,Integer}=nothing,
                   segment_size::Union{Nothing,Integer}=nothing,callback=nothing,verbose::Bool=true)
    param_type in (:eps_inf,:sigma,:both,:material) || throw(ArgumentError("unknown 3D parameter type: $param_type"))
    fit_material = param_type === :material
    pole_options = (strength_bounds,tau_bounds,strength_scales,tau_scales,lambda_strength,lambda_tau)
    fit_material || all(isnothing,pole_options) || throw(ArgumentError("pole options require param_type=:material"))
    ns=length(sources)
    ns>0 && !isempty(receivers) || throw(ArgumentError("a 3D survey requires sources and receivers"))
    length(waveforms)==length(observations)==length(shot_weights)==ns ||
        throw(DimensionMismatch("one waveform, observation and weight are required per shot"))
    all(w->isfinite(Float64(w)) && (w==0 || Float64(w)>0),shot_weights) && any(>(0),shot_weights) ||
        throw(ArgumentError("shot weights must be finite and nonnegative with positive total"))
    precision in (Float32,Float64) || throw(ArgumentError("field precision must be Float32 or Float64"))
    gradient_backend in (:adjoint,:enzyme) || throw(ArgumentError("gradient_backend must be :adjoint or :enzyme"))
    (!isnothing(backend) && !(backend isa KA.CPU) || precision!==Float64) && gradient_backend===:enzyme &&
        throw(ArgumentError("the 3D Enzyme gradient requires CPU Float64"))
    isnothing(block_size) || (block_size>0 && gradient_backend===:enzyme) ||
        throw(ArgumentError("block_size is a positive step count for the :enzyme gradient"))
    isnothing(segment_size) || (!isnothing(block_size) && segment_size>0 && segment_size%block_size==0) ||
        throw(ArgumentError("segment_size is a positive multiple of an explicit block_size"))
    all(isfinite,(lower_bound,upper_bound,lower_bound_sigma,upper_bound_sigma)) &&
        0<lower_bound<=upper_bound && 0<=lower_bound_sigma<=upper_bound_sigma ||
        throw(ArgumentError("invalid 3D material bounds"))
    all(v->isfinite(v) && v>=0,(lambda,lambda_sigma)) || throw(ArgumentError("regularization weights must be finite and nonnegative"))
    all(v->isfinite(v) && v>0,(eps_scale,sigma_scale)) || throw(ArgumentError("parameter scales must be finite and positive"))
    rx=if first(receivers) isa YeePoint3D
        fill(receivers,ns)
    else
        length(receivers)==ns || throw(DimensionMismatch("receiver lists must match source count"))
        receivers
    end
    bk=isnothing(backend) ? KA.CPU() : backend
    domain=_r3_domain(grid,mask,bk)
    cells=domain.cells
    _yee3_validate_model(grid,initial)
    full(a)=a isa Real ? fill(Float64(a),size(grid)) : a
    strengths = fit_material ? map(full,initial.strengths) : ()
    times = fit_material ? map(full,initial.relaxation_times) : ()
    fields = _r3_channels(full(initial.eps_inf),full(initial.sigma),strengths,times)
    selected = param_type === :sigma ? (2,) : param_type === :eps_inf ? (1,) : eachindex(fields)
    stride = length(selected)
    ds = _r3_pole_controls(strengths,cells,strength_bounds,strength_scales,lambda_strength,"strength";allow_zero=true)
    ts = _r3_pole_controls(times,cells,tau_bounds,tau_scales,lambda_tau,"relaxation time")
    function expand_options(e,s,d,t)
        values = _r3_channels(e,s,d,t)
        return repeat([Float64(values[i]) for i in selected],length(cells))
    end
    lower = expand_options(lower_bound,lower_bound_sigma,ds.lower,ts.lower)
    upper = expand_options(upper_bound,upper_bound_sigma,ds.upper,ts.upper)
    scales = expand_options(eps_scale,sigma_scale,ds.scale,ts.scale)
    penalties = _r3_channels(lambda,lambda_sigma,ds.weight,ts.weight)
    x0 = [fields[field][cell] for cell in cells for field in selected]
    plans=[_r3_plan(grid,sources[k],rx[k],waveforms[k],observations[k],bk,precision) for k in 1:ns]
    # The line search evaluates the accepted objective before its gradient.
    # A weighted Enzyme shot reuses this residual as the linear receiver seed.
    seed_cache=[gradient_backend===:enzyme && shot_weights[k]>0 && shot_weights[k]!=1 ?
                similar(plans[k].observed) : nothing for k in 1:ns]
    shot_norms=zeros(ns)
    fixed_sens=_r3_pole_sens(grid,initial,cells,bk,precision,false)
    fit_poles = !isempty(strengths)
    adjoint_cells = gradient_backend === :adjoint ? length(cells) : 0
    active_nt = maximum(length(waveforms[k]) for k in 1:ns if shot_weights[k]>0)
    trace_length = maximum(length(plans[k].observed) for k in 1:ns if shot_weights[k]>0)
    workspace = _r3_workspace(grid,bk,length(initial.strengths),precision,adjoint_cells,
                              adjoint_cells>0 ? length(strengths) : 0,active_nt,trace_length)
    # DebyeModel3D owns its maps. Only cells in the inversion mask change
    # between line-search trials, so the full-volume buffers can be reused.
    working = DebyeModel3D(fields[1],fields[2];strengths=fit_material ? strengths : initial.strengths,
                           relaxation_times=fit_material ? times : initial.relaxation_times)
    working_fields = _r3_channels(working.eps_inf,working.sigma,working.strengths,working.relaxation_times)
    # Enzyme shots borrow the most recently returned workspace or build one,
    # so their number equals the most shots ever differentiated at one time.
    ad_free,ad_lock = Any[],ReentrantLock()
    function material(x)
        for (slot,field) in pairs(selected)
            view(working_fields[field],cells) .= view(x,slot:stride:length(x))
        end
        return working
    end
    edges = any(f -> !iszero(penalties[f]),selected) ? _r3_edges(grid,mask,cells) : Tuple{Int,Int,Float64}[]
    zero_poles = map(_ -> 0.0,strengths)
    current = Ref((gradient=Float64[],strengths=zero_poles,times=zero_poles))
    shot_bytes = Ref(0)
    strength_history, tau_history = typeof(zero_poles)[], typeof(zero_poles)[]
    function evaluate(x,reverse)
        m=material(x)
        use_enzyme = reverse && gradient_backend === :enzyme
        # Every Enzyme shot of one gradient reads the same voxel coefficients.
        prepared = use_enzyme ? _yee3_prepare(grid,m,nothing,Float64) :
                                _yee3_prepare(grid,m,backend,precision;compact=true)
        sens = fit_poles && reverse && !use_enzyme ? _r3_pole_sens(grid,m,cells,bk,precision,true) : fixed_sens
        loss_parts=(0.0,0.0)
        g=reverse ? zeros(length(x)) : nothing
        # Enzyme shots share only read-only inputs, so they can run on separate threads.
        function enzyme_shot(k)
            weight=Float64(shot_weights[k])
            iszero(weight) && return nothing
            # A shot of unit weight has no stored seeds and forms its own residuals.
            seeds=seed_cache[k]
            steps,segment=_ad3_schedule(length(waveforms[k]),block_size,segment_size)
            borrowed=@lock ad_lock (isempty(ad_free) ? nothing : pop!(ad_free))
            isnothing(borrowed) && (borrowed=_ad3_workspace(prepared,length(m.strengths)))
            try
                return _ad3_gradient(grid,m,sources[k],rx[k],waveforms[k],observations[k],mask,fit_poles,steps,
                                     seeds,isnothing(seeds) ? 1. : weight,
                                     isnothing(seeds) ? 0. : _half_square(shot_norms[k]);
                                     segment_size=segment,workspace=borrowed,prepared)
            finally
                @lock ad_lock push!(ad_free,borrowed)
            end
        end
        enzyme_out = use_enzyme ? _concurrent_enzyme_shots(enzyme_shot,findall(!iszero,shot_weights),ns,shot_bytes) : nothing
        for k in 1:ns
            weight=Float64(shot_weights[k])
            iszero(weight) && continue
            out=if use_enzyme
                enzyme_out[k]
            else
                _r3_shot(grid,prepared,plans[k],domain,sens,precision;reverse,workspace,weight,saved_seed=seed_cache[k])
            end
            use_enzyme || (shot_norms[k]=out.residual_norm)
            loss_parts=_add_receiver_loss(loss_parts,shot_norms[k])
            if reverse
                shot = out.gradient
                components = _r3_channels(shot.eps_inf,shot.sigma,shot.strengths,shot.relaxation_times)
                for (slot,field) in pairs(selected)
                    view(g,slot:stride:length(x)) .+= components[field]
                end
            end
        end
        total=_receiver_loss(loss_parts)
        reg = zeros(length(fields))
        for (slot,field) in pairs(selected)
            reg[field] = _r3_penalty!(g,x,edges,penalties[field],stride,slot)
        end
        if fit_material && reverse
            current[] = (;gradient=g,strengths=Tuple(reg[3:2:end]),times=Tuple(reg[4:2:end]))
        end
        loss = total + reg[1] + reg[2] + sum(@view reg[3:end])
        return (;terms=(total=loss,data=total,reg_eps=reg[1],reg_sigma=reg[2]),gradient=g)
    end
    function record_material(state)
        push!(strength_history,current[].strengths)
        push!(tau_history,current[].times)
        isnothing(callback) || callback((;state...,loss_reg_strength=current[].strengths,loss_reg_tau=current[].times))
    end
    result=_projected_lbfgs(x->evaluate(x,false).terms,x->evaluate(x,true).gradient,
                            x0,lower,upper; max_iter,verbose,scale=scales,
                            callback=fit_material ? record_material : callback)
    model=material(result.x)
    out = (;model,eps_inf_est=model.eps_inf,sigma_est=model.sigma,n_iter=length(result.loss_history)-1,result...)
    return fit_material ? (;out...,gradient=current[].gradient,loss_reg_strength_history=strength_history,
                           loss_reg_tau_history=tau_history) : out
end

_r3_channels(e,s,strengths,times) = (e,s,Iterators.flatten(zip(strengths,times))...)

function _r3_pole_option(value,defaults,name)
    isnothing(value) && return defaults
    if value isa Real
        isempty(defaults) && throw(ArgumentError("$name does not apply to a model without poles"))
        return map(_ -> Float64(value),defaults)
    end
    value isa Union{AbstractVector,Tuple} || throw(ArgumentError("$name must be a scalar or a per-pole list"))
    length(value) == length(defaults) || throw(DimensionMismatch("$name requires one value per pole"))
    all(v -> v isa Real,value) || throw(ArgumentError("$name values must be real"))
    return Tuple(Float64.(value))
end

function _r3_pole_controls(fields,cells,bounds,scales,weights,name;allow_zero=false)
    values = map(f -> f[cells],fields)
    valid = allow_zero ? >=(0) : >(0)
    all(v -> all(valid,v),values) || throw(DomainError(name,"invalid fitted pole $name at selected voxels"))
    if bounds !== nothing
        bounds isa Union{Tuple,AbstractVector} && length(bounds) == 2 ||
            throw(ArgumentError("$name bounds must be a (lower, upper) pair"))
    end
    lower_default(v) = allow_zero ? 0.0 : max(nextfloat(0.0),sqrt(eps(Float64))*minimum(v))
    function default_scale(v)
        mid = median(v)
        mid>0 && return mid
        top = maximum(v)
        return top>0 ? top : 1.0
    end
    lower = _r3_pole_option(isnothing(bounds) ? nothing : first(bounds),map(lower_default,values),"$name lower bound")
    upper = _r3_pole_option(isnothing(bounds) ? nothing : last(bounds),map(_ -> Inf,values),"$name upper bound")
    scale = _r3_pole_option(scales,map(default_scale,values),"$name scale")
    weight = _r3_pole_option(weights,map(_ -> 0.0,values),"$name regularization")
    all(i -> isfinite(lower[i]) && valid(lower[i]) && lower[i]<=upper[i],eachindex(lower)) ||
        throw(ArgumentError("invalid or unordered $name bounds"))
    all(v -> isfinite(v) && v > 0,scale) || throw(ArgumentError("$name scales must be finite and positive"))
    all(v -> isfinite(v) && v >= 0,weight) || throw(ArgumentError("$name weights must be finite and nonnegative"))
    return (;lower,upper,scale,weight)
end
