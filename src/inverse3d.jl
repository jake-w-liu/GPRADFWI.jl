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
                                 tape, qtape, grad, sens, n) where U
    v,w = _r3_next(U),_r3_next(_r3_next(U))
    if I[U]<g.n[U] && 1<I[v]<g.n[v] && 1<I[w]<g.n[w]
        # E_u is differentiated along w by H_v and along v by H_w.
        a,b = qh[2v-1],qh[2w]
        eb = d.E[U][I] + (a[I-_r3_offset(w)]-a[I]) + (b[I-_r3_offset(v)]-b[I])
        for p in axes(dc.c1,4)
            eb += dc.c2[I,p]*d.Q[U][I,p]
        end
        forcing_bar = dc.cb[I]*eb
        old_bar = dc.ca[I]*eb
        slot = slots[I]
        permittivity_bar = g.epsdt*forcing_bar
        e0,e1 = zero(eb),zero(eb)
        if slot != 0
            e0,e1 = tape[slot,U,n],tape[slot,U,n+1]
            # Implicit Ampere balance includes the impressed current at the source.
            grad.e[slot] += permittivity_bar*(e0-e1)
            grad.s[slot] -= forcing_bar*(e0+e1)/2
        end
        for p in axes(dc.c1,4)
            qb = d.Q[U][I,p]
            if slot != 0 && size(qtape,3)>0
                # Both the ADE and the implicit Ampere solve depend on the same weights.
                weight_bar = qb-permittivity_bar
                grad.de[slot,p] += weight_bar*(sens.old[slot,p]*e0 + sens.new[slot,p]*e1)
                grad.tau[slot,p] += weight_bar*(sens.a_t[slot,p]*qtape[slot,U,p,n] +
                                     sens.old_t[slot,p]*e0 + sens.new_t[slot,p]*e1)
            end
            old_bar += dc.c0[I,p]*qb
            d.Q[U][I,p] = dc.c1[I,p]*qb + dc.cp[I,p]*eb
        end
        d.E[U][I] = old_bar
        qe[2U-1][I] = _r3_stretch_bar!(d.psiE[2U-1],profiles[v],I,v,g,false,forcing_bar*g.invh[v])
        qe[2U][I] = _r3_stretch_bar!(d.psiE[2U],profiles[w],I,w,g,false,-forcing_bar*g.invh[w])
    end
    return nothing
end

@inline function _r3_reverse_h!(::Val{U}, I, d, qe, qh, profiles, g) where U
    v,w = _r3_next(U),_r3_next(_r3_next(U))
    if I[v]<g.n[v] && I[w]<g.n[w]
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
        _r3_reverse_e!(Val(1),I,d,qh,qe,dc,profiles,g,slots,tape,qtape,grad,sens,n)
        _r3_reverse_e!(Val(2),I,d,qh,qe,dc,profiles,g,slots,tape,qtape,grad,sens,n)
        _r3_reverse_e!(Val(3),I,d,qh,qe,dc,profiles,g,slots,tape,qtape,grad,sens,n)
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

@kernel function _r3_record!(state,cells,tape,qtape,receiver_nodes,components,record,n,nvoxels)
    k = @index(Global,Linear)
    @inbounds begin
        if k<=size(tape,1)
            cell=cells[k]
            for u in 1:3
                tape[k,u,n+1]=state.E[u][cell]
                for p in axes(qtape,3)
                    qtape[k,u,p,n+1]=state.Q[u][cell+(p-1)*nvoxels]
                end
            end
        end
        if k<=length(components)
            c=components[k]
            cell=receiver_nodes[k]
            record[n,k]=c<=3 ? state.E[c][cell] : state.H[c-3][cell]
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
        if c<=3
            d.E[c][cell] += b
        else
            d.H[c-3][cell] += b
        end
    end
end

function _r3_inputs(grid,source,rx,waveform,observed)
    waveform isa AbstractVector{<:Real} && !isempty(waveform) && all(isfinite,waveform) ||
        throw(ArgumentError("a shot needs a nonempty finite current waveform"))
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
    density=T.(waveform ./ prod(grid.spacing))
    all(isfinite,density) || throw(ArgumentError("source current density exceeds the field precision"))
    return (;src,density,observed=Array{Float64}(observed),nodes=upload(nodes),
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
    slots=zeros(Int,size(mask))
    slots[cells]=eachindex(cells)
    return (;cells,device_cells=_upload(backend,Int,cells),slots=_upload(backend,Int,slots))
end

function _r3_active_pole(model,p,I)
    de=_yee3_sample(model.strengths[p],I)
    tau=_yee3_sample(model.relaxation_times[p],I)
    de>0 && tau>0 || throw(DomainError((de,tau),"pole gradients require positive strength and tau at selected voxels"))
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

function _r3_shot(grid,prepared,plan,domain,sens,::Type{T}; reverse=true) where T
    bk,g,dc=prepared.backend,prepared.g,prepared.dc
    np=size(dc.c1,4)
    nc=reverse ? length(domain.cells) : 0
    nt,nr=size(plan.observed)
    np_grad=reverse ? size(sens.old,2) : 0
    state=_yee3_state(bk,g,np,T)
    tape=KA.zeros(bk,T,nc,3,nt+1)
    qtape=KA.zeros(bk,T,nc,3,np_grad,nt+1)
    rec=KA.allocate(bk,T,(nt,nr))
    measure=_r3_record!(bk,128)
    nvox=prod(g.n)
    for n in 1:nt
        _yee3_step!(prepared,state,plan.src,plan.density[n])
        measure(state,domain.device_cells,tape,qtape,plan.nodes,plan.components,rec,n,nvox;ndrange=max(nr,nc))
    end
    KA.synchronize(bk)
    residual=Float64.(Array(rec)) .- plan.observed
    all(isfinite,residual) || throw(DomainError(extrema(residual),"nonfinite 3D waveform residual"))
    misfit=sum(abs2,residual)/2
    reverse || return (;misfit)
    residual_d=_upload(bk,T,residual)
    # Reuse primal field and CPML storage for the identically zero terminal adjoint.
    for group in (state.E,state.H,state.Q,state.psiE,state.psiH), a in group
        fill!(a,zero(T))
    end
    qe=ntuple(_->KA.zeros(bk,T,g.n...),6)
    qh=ntuple(_->KA.zeros(bk,T,g.n...),6)
    grad=(e=KA.zeros(bk,T,nc),s=KA.zeros(bk,T,nc),
          de=KA.zeros(bk,T,nc,np_grad),tau=KA.zeros(bk,T,nc,np_grad))
    inject=_r3_inject!(bk,128)
    electric=_r3_e_bar!(bk,(8,4,4))
    magnetic=_r3_h_bar!(bk,(8,4,4))
    for n in nt:-1:1
        inject(state,plan.nodes,plan.components,plan.group_start,plan.order,residual_d,n;ndrange=length(plan.group_start)-1)
        electric(state,qh,qe,dc,prepared.profiles.e,g,domain.slots,tape,qtape,grad,sens,n;ndrange=g.n)
        magnetic(state,qe,qh,prepared.profiles.h,g;ndrange=g.n)
    end
    KA.synchronize(bk)
    de,tau=Float64.(Array(grad.de)),Float64.(Array(grad.tau))
    gradient=(eps_inf=Float64.(Array(grad.e)),sigma=Float64.(Array(grad.s)),
              strengths=ntuple(p->de[:,p],np_grad),relaxation_times=ntuple(p->tau[:,p],np_grad))
    stats=(;masked_voxels=nc,time_steps=nt,field_precision=T,
            electric_tape_bytes=sizeof(T)*length(tape),polarization_tape_bytes=sizeof(T)*length(qtape))
    return (;misfit,gradient,stats)
end

"""
    gradient3d(grid, model, source, receivers, waveform, observed;
               mask=trues(grid.nx,grid.ny,grid.nz), pole_gradients=false,
               backend=nothing, precision)

Compute the unweighted half-squared receiver residual and its discrete adjoint.
The gradient contains physical derivatives in column-major mask order for
`eps_inf` and `sigma`. With `pole_gradients=true`, `strengths` and
`relaxation_times` each contain one vector per pole. Selected strength/time
pairs must be strictly positive for that option. Electric and magnetic receiver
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
    prepared=_yee3_prepare(grid,model,backend,precision)
    domain=_r3_domain(grid,mask,bk)
    plan=_r3_plan(grid,source,receivers,waveform,observed,bk,precision)
    sens=_r3_pole_sens(grid,model,domain.cells,bk,precision,pole_gradients)
    return _r3_shot(grid,prepared,plan,domain,sens,precision)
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
grid spacings. Exterior values and all Debye poles retain the initial model.
The default adjoint runs all field updates on `backend`. The optional
`:enzyme` gradient uses the CPU Float64 implementation.

Return `model`, `eps_inf_est`, `sigma_est`, `x`, `n_iter`, and the
objective, gradient and line-search histories of the accepted iterates.
"""
function run_fwi3d(grid::YeeGrid3D,initial::DebyeModel3D,sources,receivers,waveforms,observations,mask;
                   param_type::Symbol=:eps_inf, max_iter::Int=30,
                   lower_bound::Real=1., upper_bound::Real=25.,
                   lower_bound_sigma::Real=0.,upper_bound_sigma::Real=.1,
                   eps_scale::Real=1., sigma_scale::Real=.005, lambda::Real=0.,
                   lambda_sigma::Real=0.,shot_weights=ones(length(sources)),backend=nothing,
                   precision::Type=_field_precision(backend),gradient_backend::Symbol=:adjoint,
                   callback=nothing,verbose::Bool=true)
    stride=_parameter_stride(param_type)
    ns=length(sources)
    ns>0 && !isempty(receivers) || throw(ArgumentError("a 3D survey requires sources and receivers"))
    length(waveforms)==length(observations)==length(shot_weights)==ns ||
        throw(DimensionMismatch("one waveform, observation and weight are required per shot"))
    all(w->isfinite(w) && w>=0,shot_weights) && any(>(0),shot_weights) ||
        throw(ArgumentError("shot weights must be finite and nonnegative with positive total"))
    precision in (Float32,Float64) || throw(ArgumentError("field precision must be Float32 or Float64"))
    gradient_backend in (:adjoint,:enzyme) || throw(ArgumentError("gradient_backend must be :adjoint or :enzyme"))
    (!isnothing(backend) && !(backend isa KA.CPU) || precision!==Float64) && gradient_backend===:enzyme &&
        throw(ArgumentError("the 3D Enzyme gradient requires CPU Float64"))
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
    dims=(grid.nx,grid.ny,grid.nz)
    full(a)=a isa Real ? fill(Float64(a),dims) : Array{Float64}(a)
    e0,s0=full(initial.eps_inf),full(initial.sigma)
    size(e0)==size(s0)==dims || throw(DimensionMismatch("initial property fields must match the 3D grid"))
    plans=[_r3_plan(grid,sources[k],rx[k],waveforms[k],observations[k],bk,precision) for k in 1:ns]
    sens=_r3_pole_sens(grid,initial,cells,bk,precision,false)
    offset_e=param_type===:sigma ? 0 : 1
    offset_s=param_type===:eps_inf ? 0 : stride
    nc=length(cells)
    function pack(e,s)
        param_type===:eps_inf && return copy(e)
        param_type===:sigma && return copy(s)
        x=Vector{Float64}(undef,2nc)
        x[1:2:end]=e
        x[2:2:end]=s
        return x
    end
    x0=pack(e0[cells],s0[cells])
    bounds(a,b)=pack(fill(Float64(a),nc),fill(Float64(b),nc))
    function material(x)
        e,s=copy(e0),copy(s0)
        offset_e!=0 && (e[cells]=view(x,offset_e:stride:length(x)))
        offset_s!=0 && (s[cells]=view(x,offset_s:stride:length(x)))
        return DebyeModel3D(e,s;strengths=initial.strengths,relaxation_times=initial.relaxation_times)
    end
    edges=iszero(lambda) && iszero(lambda_sigma) ? Tuple{Int,Int,Float64}[] : _r3_edges(grid,mask,cells)
    function evaluate(x,reverse)
        m=material(x)
        prepared=_yee3_prepare(grid,m,backend,precision)
        total=0.0
        g=reverse ? zeros(length(x)) : nothing
        for k in 1:ns
            weight=shot_weights[k]
            iszero(weight) && continue
            out=if reverse && gradient_backend===:enzyme
                ad_gradient3d(grid,m,sources[k],rx[k],waveforms[k],observations[k];mask)
            else
                _r3_shot(grid,prepared,plans[k],domain,sens,precision;reverse)
            end
            total+=weight*out.misfit
            if reverse
                offset_e!=0 && (view(g,offset_e:stride:length(x)) .+= weight.*out.gradient.eps_inf)
                offset_s!=0 && (view(g,offset_s:stride:length(x)) .+= weight.*out.gradient.sigma)
            end
        end
        re=_r3_penalty!(g,x,edges,lambda,stride,offset_e)
        rs=_r3_penalty!(g,x,edges,lambda_sigma,stride,offset_s)
        return (;terms=(total=total+re+rs,data=total,reg_eps=re,reg_sigma=rs),gradient=g)
    end
    result=_projected_lbfgs(x->evaluate(x,false).terms,x->evaluate(x,true).gradient,
                            x0,bounds(lower_bound,lower_bound_sigma),bounds(upper_bound,upper_bound_sigma);
                            max_iter,verbose,callback,scale=bounds(eps_scale,sigma_scale))
    model=material(result.x)
    return (;model,eps_inf_est=model.eps_inf,sigma_est=model.sigma,n_iter=length(result.loss_history)-1,result...)
end
