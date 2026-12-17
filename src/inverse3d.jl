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

@kernel function _r3_inject!(d,nodes,components,order,residual,n)
    k = @index(Global,Linear)
    @inbounds begin
        r=isnothing(order) ? k : order[k]
        c=components[r]
        cell=nodes[r]
        b=residual[n,r]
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

# ── Region loops of the native CPU transpose ──────────────────────────
# Without an explicit backend the reverse sweep runs as loops over rectangular
# regions, as the native forward step does, instead of the kernels above. One
# reverse step performs the floating-point operations of the kernels in the
# same order at every edge and face, so the two paths return the same gradient.
# Only the storage of the fluxes differs.
#
# The kernels store two stretched fluxes per component (`qe`, `qh`) for the
# other curl to gather. Here the electric sweep stores the adjoint of the curl,
# W = cb*eb, in one array per component, and each sweep recomputes the flux of
# a neighbour where it gathers it: `ik*u + c*t` inside a CPML strip and `u`
# elsewhere, with u = ±W/h for an electric link and u = ±(dt/mu0)*Hbar/h for a
# magnetic link. A CPML memory therefore holds t = psi + u, the adjoint of the
# memory before its multiplication by the decay factor, and obeys t ← b*t + u.
# This is the sum that the kernels form, since they store psi = b*t.
#
# A component is swept over nine regions: low strip, interior or high strip
# along each of its two curl directions. `nothing` in place of a strip removes
# the CPML terms when the loop is compiled, so no loop body tests the position
# of a cell. A strip region also contains the cell at the inner edge of the
# layer, one of whose two neighbours lies outside the layer. The CPML gain `c`
# vanishes there and `ik` is one, so the same expression applies and the term
# it adds is an exact zero. The neighbour reads the memory slot next to the
# strip for this. The electric memories have such a slot of their own at each
# inner edge, because the electric sweep also writes it. The magnetic memories
# are the strips of the wavefield: there the slot belongs to the opposite strip
# and is only read. With n = 2p+1 nodes the two magnetic strips are adjacent in
# the cells as in the storage, and that slot is the neighbour's own.
#
# A magnetic receiver adds its residual after the electric sweep, which reads
# the magnetic adjoint of the later step. The kernels keep that state in `qh`.
@inline _r3n_own(::Nothing) = nothing
@inline _r3n_own(s) = s.own
@inline _r3n_nbr(::Nothing) = nothing
@inline _r3n_nbr(s) = s.nbr
@inline _r3n_strip(own,pown,oown,nbr,pnbr,onbr) =
    (own=(mem=own,pr=pown,off=oown),nbr=(mem=nbr,pr=pnbr,off=onbr))

# Flux through the link at (i,j,k) along axis A from its raw adjoint `u`.
@inline _r3n_flux(::Nothing,u,i,j,k,::Val) = u
@inline function _r3n_flux(s,u,i,j,k,::Val{A}) where A
    d = A==1 ? i : (A==2 ? j : k)
    @inbounds return s.pr.ik[d]*u + s.pr.c[d]*s.mem[A==1 ? i-s.off : i,A==2 ? j-s.off : j,A==3 ? k-s.off : k]
end

@inline _r3n_memory!(::Nothing,u,i,j,k,::Val) = nothing
@inline function _r3n_memory!(s,u,i,j,k,::Val{A}) where A
    d = A==1 ? i : (A==2 ? j : k)
    ii,jj,kk = A==1 ? i-s.off : i,A==2 ? j-s.off : j,A==3 ? k-s.off : k
    @inbounds s.mem[ii,jj,kk] = s.pr.b[d]*s.mem[ii,jj,kk] + u
    return nothing
end

# Transposed pole recurrences of one edge. Returns the adjoint of the old field.
@generated function _r3n_relax!(Q,old_bar,eb,c1,c0,cp,m,i,j,k,::Val{N}) where N
    body = Expr(:block)
    for q in 1:N
        push!(body.args,:(qb = Q[i,j,k,$q]),
              :(old_bar += _yee3_coeff(c0,m,$q)*qb),
              :(Q[i,j,k,$q] = _yee3_coeff(c1,m,$q)*qb + _yee3_coeff(cp,m,$q)*eb))
    end
    return Expr(:block,Expr(:meta,:inline),:(@inbounds $body),:(return old_bar))
end

# Low strip with the cell at its inner edge, interior, and high strip with the
# cell at its inner edge, for the updated electric edges 2:n-1 and for the
# magnetic faces 1:n-1 along a curl direction with n nodes and p CPML cells.
@inline _r3n_eranges(n,p) = (2:(p+1),(p+2):(n-p-1),max(n-p,p+2):(n-1))
@inline _r3n_hranges(n,p) = (1:p,(p+1):(n-p-1),(n-p):(n-1))

function _r3n_etile!(E,Q,W,Hv,Hw,dc,sv,sw,kaw,kbv,invhv,invhw,::Val{U},np::Val,ri,rj,rk) where U
    v,w = _r3_next(U),_r3_next(_r3_next(U))
    (isempty(ri) || isempty(rj) || isempty(rk)) && return nothing
    ca,cb,cp,c1,c0,c2 = dc.ca,dc.cb,dc.cp,dc.c1,dc.c0,dc.c2
    av,aw,ov,ow = _r3n_nbr(sv),_r3n_nbr(sw),_r3n_own(sv),_r3n_own(sw)
    @inbounds for k in rk, j in rj
        @_primal_simd for i in ri
            # E_u is differentiated along w by H_v and along v by H_w.
            i1,j1,k1 = i-(w==1),j-(w==2),k-(w==3)
            qa = _r3n_flux(aw,kaw*Hv[i1,j1,k1],i1,j1,k1,Val(w)) - _r3n_flux(aw,kaw*Hv[i,j,k],i,j,k,Val(w))
            i2,j2,k2 = i-(v==1),j-(v==2),k-(v==3)
            qb = _r3n_flux(av,kbv*Hw[i2,j2,k2],i2,j2,k2,Val(v)) - _r3n_flux(av,kbv*Hw[i,j,k],i,j,k,Val(v))
            m = _yee3_material_index(dc,i,j,k)
            eb = _yee3_feedback(E[i,j,k] + qa + qb,c2,Q,m,i,j,k,np)
            forcing_bar = _yee3_coeff(cb,m)*eb
            E[i,j,k] = _r3n_relax!(Q,_yee3_coeff(ca,m)*eb,eb,c1,c0,cp,m,i,j,k,np)
            W[i,j,k] = forcing_bar
            _r3n_memory!(ov,forcing_bar*invhv,i,j,k,Val(v))
            _r3n_memory!(ow,-forcing_bar*invhw,i,j,k,Val(w))
        end
    end
    return nothing
end

function _r3n_esweep!(d,te,W,dc,profiles,g,val::Val{U},planes) where U
    v,w = _r3_next(U),_r3_next(_r3_next(U))
    n,p,np = g.n,g.p,g.poles
    E,Q,Wu,Hv,Hw = d.E[U],d.Q[U],W[U],d.H[v],d.H[w]
    kaw,kbv,hv,hw = -g.dtmu*g.invh[w],g.dtmu*g.invh[v],g.invh[v],g.invh[w]
    # Along v the edge owns electric memory 2U-1 and gathers the flux of H_w
    # (magnetic memory 2w). Along w it owns 2U and gathers H_v (memory 2v-1).
    te_v,th_v,pe_v,ph_v = te[2U-1],d.psiH[2w],profiles.e[v],profiles.h[v]
    te_w,th_w,pe_w,ph_w = te[2U],d.psiH[2v-1],profiles.e[w],profiles.h[w]
    v1 = _r3n_strip(te_v,pe_v,0,th_v,ph_v,0)
    v3 = _r3n_strip(te_v,pe_v,n[v]-2p[v]-2,th_v,ph_v,n[v]-2p[v]-1)
    w1 = _r3n_strip(te_w,pe_w,0,th_w,ph_w,0)
    w3 = _r3n_strip(te_w,pe_w,n[w]-2p[w]-2,th_w,ph_w,n[w]-2p[w]-1)
    a1,a2,a3 = _r3n_eranges(n[v],p[v])
    b1,b2,b3 = _r3n_eranges(n[w],p[w])
    rc = 1:(n[U]-1)
    _r3n_etile!(E,Q,Wu,Hv,Hw,dc,v1,w1,kaw,kbv,hv,hw,val,np,_yee3_tile_ranges(val,a1,b1,rc,planes)...)
    _r3n_etile!(E,Q,Wu,Hv,Hw,dc,nothing,w1,kaw,kbv,hv,hw,val,np,_yee3_tile_ranges(val,a2,b1,rc,planes)...)
    _r3n_etile!(E,Q,Wu,Hv,Hw,dc,v3,w1,kaw,kbv,hv,hw,val,np,_yee3_tile_ranges(val,a3,b1,rc,planes)...)
    _r3n_etile!(E,Q,Wu,Hv,Hw,dc,v1,nothing,kaw,kbv,hv,hw,val,np,_yee3_tile_ranges(val,a1,b2,rc,planes)...)
    _r3n_etile!(E,Q,Wu,Hv,Hw,dc,nothing,nothing,kaw,kbv,hv,hw,val,np,_yee3_tile_ranges(val,a2,b2,rc,planes)...)
    _r3n_etile!(E,Q,Wu,Hv,Hw,dc,v3,nothing,kaw,kbv,hv,hw,val,np,_yee3_tile_ranges(val,a3,b2,rc,planes)...)
    _r3n_etile!(E,Q,Wu,Hv,Hw,dc,v1,w3,kaw,kbv,hv,hw,val,np,_yee3_tile_ranges(val,a1,b3,rc,planes)...)
    _r3n_etile!(E,Q,Wu,Hv,Hw,dc,nothing,w3,kaw,kbv,hv,hw,val,np,_yee3_tile_ranges(val,a2,b3,rc,planes)...)
    _r3n_etile!(E,Q,Wu,Hv,Hw,dc,v3,w3,kaw,kbv,hv,hw,val,np,_yee3_tile_ranges(val,a3,b3,rc,planes)...)
    return nothing
end

function _r3n_htile!(H,Wv,Ww,sv,sw,kav,kbw,invhv,invhw,::Val{U},ri,rj,rk) where U
    v,w = _r3_next(U),_r3_next(_r3_next(U))
    (isempty(ri) || isempty(rj) || isempty(rk)) && return nothing
    av,aw,ov,ow = _r3n_nbr(sv),_r3n_nbr(sw),_r3n_own(sv),_r3n_own(sw)
    @inbounds for k in rk, j in rj
        @_primal_simd for i in ri
            # H_u is differentiated along w by E_v and along v by E_w.
            i1,j1,k1 = i+(w==1),j+(w==2),k+(w==3)
            qa = _r3n_flux(aw,Wv[i,j,k]*invhw,i,j,k,Val(w)) - _r3n_flux(aw,Wv[i1,j1,k1]*invhw,i1,j1,k1,Val(w))
            i2,j2,k2 = i+(v==1),j+(v==2),k+(v==3)
            qb = _r3n_flux(av,-Ww[i,j,k]*invhv,i,j,k,Val(v)) - _r3n_flux(av,-Ww[i2,j2,k2]*invhv,i2,j2,k2,Val(v))
            hb = H[i,j,k] + qa + qb
            H[i,j,k] = hb
            _r3n_memory!(ov,kav*hb,i,j,k,Val(v))
            _r3n_memory!(ow,kbw*hb,i,j,k,Val(w))
        end
    end
    return nothing
end

function _r3n_hsweep!(d,te,W,profiles,g,val::Val{U},planes) where U
    v,w = _r3_next(U),_r3_next(_r3_next(U))
    n,p = g.n,g.p
    H,Wv,Ww = d.H[U],W[v],W[w]
    kav,kbw,hv,hw = -g.dtmu*g.invh[v],g.dtmu*g.invh[w],g.invh[v],g.invh[w]
    # Along v the face owns magnetic memory 2U-1 and gathers the flux of E_w
    # (electric memory 2w). Along w it owns 2U and gathers E_v (memory 2v-1).
    th_v,te_v,ph_v,pe_v = d.psiH[2U-1],te[2w],profiles.h[v],profiles.e[v]
    th_w,te_w,ph_w,pe_w = d.psiH[2U],te[2v-1],profiles.h[w],profiles.e[w]
    v1 = _r3n_strip(th_v,ph_v,0,te_v,pe_v,0)
    v3 = _r3n_strip(th_v,ph_v,n[v]-2p[v]-1,te_v,pe_v,n[v]-2p[v]-2)
    w1 = _r3n_strip(th_w,ph_w,0,te_w,pe_w,0)
    w3 = _r3n_strip(th_w,ph_w,n[w]-2p[w]-1,te_w,pe_w,n[w]-2p[w]-2)
    a1,a2,a3 = _r3n_hranges(n[v],p[v])
    b1,b2,b3 = _r3n_hranges(n[w],p[w])
    rc = 1:n[U]
    _r3n_htile!(H,Wv,Ww,v1,w1,kav,kbw,hv,hw,val,_yee3_tile_ranges(val,a1,b1,rc,planes)...)
    _r3n_htile!(H,Wv,Ww,nothing,w1,kav,kbw,hv,hw,val,_yee3_tile_ranges(val,a2,b1,rc,planes)...)
    _r3n_htile!(H,Wv,Ww,v3,w1,kav,kbw,hv,hw,val,_yee3_tile_ranges(val,a3,b1,rc,planes)...)
    _r3n_htile!(H,Wv,Ww,v1,nothing,kav,kbw,hv,hw,val,_yee3_tile_ranges(val,a1,b2,rc,planes)...)
    _r3n_htile!(H,Wv,Ww,nothing,nothing,kav,kbw,hv,hw,val,_yee3_tile_ranges(val,a2,b2,rc,planes)...)
    _r3n_htile!(H,Wv,Ww,v3,nothing,kav,kbw,hv,hw,val,_yee3_tile_ranges(val,a3,b2,rc,planes)...)
    _r3n_htile!(H,Wv,Ww,v1,w3,kav,kbw,hv,hw,val,_yee3_tile_ranges(val,a1,b3,rc,planes)...)
    _r3n_htile!(H,Wv,Ww,nothing,w3,kav,kbw,hv,hw,val,_yee3_tile_ranges(val,a2,b3,rc,planes)...)
    _r3n_htile!(H,Wv,Ww,v3,w3,kav,kbw,hv,hw,val,_yee3_tile_ranges(val,a3,b3,rc,planes)...)
    return nothing
end

@inline function _r3n_esweeps!(d,te,W,dc,profiles,g,planes)
    _r3n_esweep!(d,te,W,dc,profiles,g,Val(1),planes)
    _r3n_esweep!(d,te,W,dc,profiles,g,Val(2),planes)
    _r3n_esweep!(d,te,W,dc,profiles,g,Val(3),planes)
    return nothing
end

@inline function _r3n_hsweeps!(d,te,W,profiles,g,planes)
    _r3n_hsweep!(d,te,W,profiles,g,Val(1),planes)
    _r3n_hsweep!(d,te,W,profiles,g,Val(2),planes)
    _r3n_hsweep!(d,te,W,profiles,g,Val(3),planes)
    return nothing
end

# One cotangent per edge or face, as in `_r3_inject!`.
# `electric` selects the electric or the magnetic channels.
function _r3n_inject!(d,plan,residual,n,electric::Bool)
    nodes,components,order = plan.nodes,plan.components,plan.order
    @inbounds for k in 1:(isnothing(order) ? length(nodes) : length(order))
        r = isnothing(order) ? k : order[k]
        c = components[r]
        (c<=3)==electric || continue
        field = electric ? d.E[c] : d.H[c-3]
        field[nodes[r]] += residual[n,r]
    end
    return nothing
end

# Selected voxels as runs of consecutive cells in storage order. Column r holds
# the first history row, the first cell and the length of run r, so that the
# history and the gradient sums of a run use contiguous memory. A run has at
# most `_R3_RUN_CELLS` cells: the threaded sweeps divide the runs between their
# tasks, and a mask of whole grid lines (the default mask is the whole grid)
# would otherwise form one run and leave its sums to one task.
const _R3_RUN_CELLS = 1024
function _r3_cell_runs(cells)
    runs = Int[]
    for (slot,cell) in pairs(cells)
        if slot>1 && cell==cells[slot-1]+1 && runs[end]<_R3_RUN_CELLS
            runs[end] += 1
        else
            push!(runs,slot,cell,1)
        end
    end
    return reshape(runs,3,:)
end

function _r3n_record!(tape,qtape,state,runs,columns,n,nvoxels)
    @inbounds for r in columns
        row,cell,last = runs[1,r],runs[2,r],runs[3,r]-1
        for u in 1:3
            Eu,Qu = state.E[u],state.Q[u]
            @_primal_simd for s in 0:last
                tape[row+s,u,n+1] = Eu[cell+s]
            end
            for p in axes(qtape,3)
                first_pole = cell+(p-1)*nvoxels
                @_primal_simd for s in 0:last
                    qtape[row+s,u,p,n+1] = Qu[first_pole+s]
                end
            end
        end
    end
    return nothing
end

# The pole derivatives need the polarization adjoints of the selected voxels
# as they are before the electric sweep of step n overwrites them. Step n reads
# history level n of the polarization. No step reads the terminal level,
# so use it as scratch and preserve all inputs for any further sweeps.
function _r3n_hold_poles!(qtape,Q,runs,columns,nvoxels)
    @inbounds for r in columns
        row,cell,last = runs[1,r],runs[2,r],runs[3,r]-1
        for p in axes(qtape,3), u in 1:3
            Qu = Q[u]
            first_pole = cell+(p-1)*nvoxels
            @_primal_simd for s in 0:last
                qtape[row+s,u,p,end] = Qu[first_pole+s]
            end
        end
    end
    return nothing
end

# Material sums of one reverse step. Every voxel adds its three components in
# the order of `_r3_reverse_e!`. An electric edge that is not updated has
# W = 0 and a zero polarization adjoint, and adds exact zeros.
function _r3n_accumulate!(grad,W,tape,qtape,sens,runs,columns,epsdt,n)
    ge,gs,gd,gt = grad.e,grad.s,grad.de,grad.tau
    @inbounds for r in columns
        row,cell,last = runs[1,r],runs[2,r],runs[3,r]-1
        for u in 1:3
            Wu = W[u]
            @_primal_simd for s in 0:last
                forcing_bar = Wu[cell+s]
                e0,e1 = tape[row+s,u,n],tape[row+s,u,n+1]
                # Implicit Ampere balance includes the impressed current at the source.
                ge[row+s] += epsdt*forcing_bar*(e0-e1)
                gs[row+s] -= forcing_bar*(e0+e1)/2
            end
            for p in axes(qtape,3)
                @_primal_simd for s in 0:last
                    k = row+s
                    e0,e1 = tape[k,u,n],tape[k,u,n+1]
                    # Both the ADE and the implicit Ampere solve depend on the same weights.
                    weight_bar = qtape[k,u,p,end] - epsdt*Wu[cell+s]
                    gd[k,p] += weight_bar*(sens.old[k,p]*e0 + sens.new[k,p]*e1)
                    gt[k,p] += weight_bar*(sens.a_t[k,p]*qtape[k,u,p,n] + sens.old_t[k,p]*e0 + sens.new_t[k,p]*e1)
                end
            end
        end
    end
    return nothing
end

@inline _r3n_chunk(t,tasks,count) = (((t-1)*count)÷tasks+1):((t*count)÷tasks)

# `f(columns)` for all runs: in one call, or divided between the tasks of a
# threaded sweep when the `selected` voxels are many enough to pay for the
# tasks. Every run has its own history rows, so the tasks write disjoint memory.
function _r3n_runs(f::F,tasks,nruns,selected) where {F}
    chunks = min(tasks,nruns)
    if chunks<2 || selected<2048tasks
        f(1:nruns)
    else
        Threads.@threads :dynamic for t in 1:chunks
            f(_r3n_chunk(t,chunks,nruns))
        end
    end
    return nothing
end

function _r3n_forward!(ctx,state,plan,runs,tape,qtape,rec)
    recorder = (;points=plan.points,values=rec)
    nvoxels,nruns = prod(ctx.g.n),size(runs,2)
    tasks = ctx.threaded ? min(Threads.nthreads(),ctx.g.n[3]) : 1
    for n in axes(rec,1)
        _count_point(_POINT_HAND_FORWARD_3D,1,0)
        _yee3_step!(ctx,state,plan.src,plan.density[n],recorder,n)
        _r3n_runs(columns -> _r3n_record!(tape,qtape,state,runs,columns,n,nvoxels),tasks,nruns,size(tape,1))
        _count_point(_POINT_HAND_FORWARD_3D,1,1)
    end
    return nothing
end

# The reverse sweeps one z plane at a time, all three components per plane, as
# in the forward solver: the updates of one phase are independent of each
# other, so the bits do not change while each plane is read from cache.
@inline function _r3n_ephases!(d,te,w,dc,profiles,g,planes)
    for k in planes
        _r3n_esweeps!(d,te,w,dc,profiles,g,k:k)
    end
    return nothing
end

@inline function _r3n_hphases!(d,te,w,profiles,g,planes)
    for k in planes
        _r3n_hsweeps!(d,te,w,profiles,g,k:k)
    end
    return nothing
end

# `d` is the wavefield workspace, reset to the zero terminal adjoint. Tasks own
# complete z planes, as in the forward step: a sweep writes only its own planes
# and the arrays that it gathers from are not written during that sweep.
function _r3n_reverse!(ctx,d,transpose,plan,runs,sens,tape,qtape,rec,nt)
    g,dc,profiles = ctx.g,ctx.dc,ctx.profiles
    (;w,grad) = transpose
    te = d.psiE
    nz,nruns,nvoxels = g.n[3],size(runs,2),prod(g.n)
    tasks = ctx.threaded ? min(Threads.nthreads(),nz) : 1
    for n in nt:-1:1
        _count_point(_POINT_HAND_REVERSE_3D,1,0)
        _r3n_inject!(d,plan,rec,n,true)
        isempty(axes(qtape,3)) ||
            _r3n_runs(columns -> _r3n_hold_poles!(qtape,d.Q,runs,columns,nvoxels),tasks,nruns,size(tape,1))
        if tasks==1
            _field_mode_3d(ctx.flush) do
                _r3n_ephases!(d,te,w,dc,profiles,g,1:nz)
                _r3n_accumulate!(grad,w,tape,qtape,sens,runs,1:nruns,g.epsdt,n)
            end
        else
            # The subnormal mode belongs to the thread, so every task sets it.
            Threads.@threads :dynamic for t in 1:tasks
                _field_mode_3d(() -> _r3n_ephases!(d,te,w,dc,profiles,g,_yee3_plane_chunk(t,tasks,nz)), ctx.flush)
            end
            # Every run has its own history rows and gradient entries.
            Threads.@threads :dynamic for t in 1:min(tasks,nruns)
                _field_mode_3d(() -> _r3n_accumulate!(grad,w,tape,qtape,sens,runs,
                                                         _r3n_chunk(t,min(tasks,nruns),nruns),g.epsdt,n), ctx.flush)
            end
        end
        _r3n_inject!(d,plan,rec,n,false)
        if tasks==1
            _field_mode_3d(() -> _r3n_hphases!(d,te,w,profiles,g,1:nz), ctx.flush)
        else
            Threads.@threads :dynamic for t in 1:tasks
                _field_mode_3d(() -> _r3n_hphases!(d,te,w,profiles,g,_yee3_plane_chunk(t,tasks,nz)), ctx.flush)
            end
        end
        _count_point(_POINT_HAND_REVERSE_3D,1,1)
    end
    return nothing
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

# Keep any observation that is not exactly representable in Float64 until
# its simulated sample is known. Adding a saved low part to a rounded
# difference can round twice, including for 64-bit integer observations.
# One layout suffices for the rare wide records, including mixed arrays.
# The common Float64 path needs neither a wrapper nor dynamic dispatch.
struct _R3WideSample
    value::Real
end

function _r3_observations(observed,borrow)
    if eltype(observed) <: _ReceiverSample
        return borrow ? convert(Matrix{Float64},observed) : Matrix{Float64}(observed)
    end
    host = observed isa Matrix ? observed : Matrix(observed)
    high = Matrix{Float64}(host)
    all(i -> high[i] == host[i],eachindex(high)) && return high
    return map(_R3WideSample,host)
end

@inline _r3_residual(x,y::Real) = Float64(x)-y
_r3_residual(x,y::_R3WideSample) = _receiver_residual(Float64(x),y.value)::Float64
EnzymeRules.@easy_rule(_r3_residual(x::Float64,y::_R3WideSample), (1.0,@Constant))

# Identical component and node imply identical samples, but the observations
# and their contributions to the squared loss can differ.
function _r3_receiver_layout(points)
    indices=sortperm(1:length(points);alg=QuickSort,by=r->points[r])
    # With unique channels the permutation can be reused for the components.
    if all(k->points[indices[k-1]]!=points[indices[k]],2:length(indices))
        for r in eachindex(indices)
            indices[r]=points[r][4]
        end
        return indices,nothing
    end
    starts=[1]
    for k in 2:length(indices)
        points[indices[k-1]]==points[indices[k]] || push!(starts,k)
    end
    representatives=indices[starts]
    push!(starts,length(points)+1)
    return [points[i][4] for i in eachindex(indices)],(;indices,starts,representatives)
end

function _r3_combine_seeds!(residual,groups)
    (;indices,starts,representatives)=groups
    @inbounds for k in eachindex(representatives)
        a,b=starts[k],starts[k+1]-1
        a==b && continue
        # The finite squared loss bounds all partial sums below overflow.
        _combine_receiver_columns!(residual,indices,a,b)
    end
    return nothing
end

function _r3_plan(grid,source,rx,waveform,observed,backend,T;borrow=false)
    src,specs=_r3_inputs(grid,source,rx,waveform,observed)
    lin=LinearIndices((grid.nx,grid.ny,grid.nz))
    nodes=[lin[r[1],r[2],r[3]] for r in specs]
    components,groups=_r3_receiver_layout(specs)
    upload(x)=_yee3_upload(backend,x)
    order=isnothing(groups) ? nothing : upload(groups.representatives)
    density=_yee3_density(waveform,_yee3_volume(grid.spacing),T)
    # Only a standalone gradient finishes reading the data before any user callback.
    data=_r3_observations(observed,borrow)
    return (;src,density,points=specs,observed=data,nodes=upload(nodes),
             components=upload(components),order,groups)
end

function _r3_mask_cells(grid,mask)
    size(mask)==(grid.nx,grid.ny,grid.nz) || throw(DimensionMismatch("the 3D mask must match the grid"))
    eltype(mask)===Bool || throw(ArgumentError("the 3D mask must be boolean"))
    host=mask isa Union{Array,BitArray} ? mask : Array(mask)
    cells=findall(vec(host))
    isempty(cells) && throw(ArgumentError("the 3D mask must include at least one voxel"))
    return cells
end

function _r3_domain(grid,mask,backend)
    cells=_r3_mask_cells(grid,mask)
    # Native sweeps traverse runs. Only the device transpose needs a slot per voxel.
    isnothing(backend) && return (;cells,runs=_r3_cell_runs(cells))
    index_type=length(cells)<=typemax(Int32) ? Int32 : Int
    slots=zeros(index_type,size(mask))
    slots[cells]=eachindex(cells)
    return (;cells,device_cells=_yee3_upload(backend,cells),slots=_yee3_upload(backend,slots))
end

@inline function _r3_active_pole(site,p)
    tau=site.relaxation_times[p]
    tau>0 || throw(DomainError(tau,"pole gradients require positive relaxation times at selected voxels"))
    return site.strengths[p],tau
end

# In the slow limit of r=dt/tau, the two derivatives
# with respect to strength are r/2, and those with respect to time are
# -de*r/(2tau). The retention derivative is r/tau. Carry separate powers
# for the two groups until after the transpose multiplies by the fields.
function _r3_slow_weights(dt,tau,de)
    eh,et = exponent(dt),exponent(tau)
    t = ldexp(tau,-et)
    w = ldexp(dt,-eh)/t
    shift = eh-et-1
    power = iszero(de) ? 0 : max(0,exponent(de))
    a_t = ldexp(2w/t,-power)
    w_t = -ldexp(de,-power)*(w/t)
    return w,a_t,w_t,shift,shift-et+power
end

function _r3_pole_sens(grid,model,cells,backend,T,requested)
    np=requested ? length(model.strengths) : 0
    a_t,old,new,old_t,new_t=ntuple(_->Matrix{Float64}(undef,length(cells),np),5)
    strength_shift = T===Float64 ? nothing : similar(old,Int)
    time_shift = T===Float64 ? nothing : similar(a_t,Int)
    if np>0
        for (k,I) in pairs(cells)
            site=_yee3_site_properties(model,I)
            for p in 1:np
                de,tau=_r3_active_pole(site,p)
                a,delta,o,w=_yee3_relaxation(grid.dt,tau)
                if _yee3_slow_pole(delta,tau)
                    if isnothing(strength_shift)
                        strength_shift,time_shift = zeros(Int,size(old)),zeros(Int,size(old))
                    end
                    basis,da,dw,se,st = _r3_slow_weights(grid.dt,tau,de)
                    old[k,p] = new[k,p] = basis
                    a_t[k,p] = da
                    old_t[k,p] = new_t[k,p] = dw
                    strength_shift[k,p],time_shift[k,p] = se,st
                    continue
                end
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
                if T !== Float64
                    strength_shift[k,p]=_r3_take_power!((old,new),k,p)
                    time_shift[k,p]=_r3_take_power!((a_t,old_t,new_t),k,p)
                end
            end
        end
    end
    # The weights multiply the stored fields. Those of the relaxation time are of the order
    # of strength/tau, 1e9 to 1e11 per second for soils, and those of a slow pole of the
    # order of dt/tau, 1e-3 and less. In single precision the first overflow at large field
    # amplitudes and the second fall into the subnormal range at small ones, which the native
    # loops flush to zero. For ordinary poles, _r3_take_power! normalizes
    # each pair of strength weights and each triple of time weights in
    # Float32 solves. Very slow poles can need scaling even in Float64.
    # _r3_shot restores the powers of two on the Float64 sums.
    # The kernels read `weights`; the shifts stay on the host.
    weights=map(x->_yee3_upload(backend,convert(Matrix{T},x)),(;a_t,old,new,old_t,new_t))
    return (;weights,strength_shift,time_shift)
end

# Copy each returned vector once so it outlives the next use of the shot buffer.
_r3_host(a::Array)=a
_r3_host(a)=Array(a)
function _r3_pole_gradient(values,shifts,np)
    data=_r3_host(values)
    return ntuple(np) do p
        column=view(data,:,p)
        isnothing(shifts) ? copy(column) : ldexp.(Float64.(column),view(shifts,:,p))
    end
end

# Divide entry (k,p) of each array by the power of two of the largest of these entries and
# return its exponent, or zero when the entries vanish.
function _r3_take_power!(arrays,k,p)
    peak=maximum(a -> abs(a[k,p]),arrays)
    (isfinite(peak) && peak>0) || return 0
    shift=exponent(peak)
    foreach(a -> (a[k,p]=ldexp(a[k,p],-shift)),arrays)
    return shift
end

# Scratch of the reverse sweep. The kernels keep two stretched fluxes per field
# component, twelve arrays of the size of the grid. The native region loops
# keep the adjoint of the curl per electric component and the electric CPML
# memories, with one more slot at the inner edge of each layer.
_r3_transpose(::Val{false},backend,T,dims,grad) =
    (;qe=ntuple(_ -> KA.zeros(backend,T,dims...),6),qh=ntuple(_ -> KA.zeros(backend,T,dims...),6),grad)

_r3_transpose(::Val{true},backend,T,dims,grad) =
    (;w=ntuple(_ -> zeros(T,dims...),3),grad)

function _r3_shared_workspace(grid,backend,np,T,nc,np_grad,native::Val)
    dims = size(grid)
    # The native transpose needs one extra plane per active electric face.
    # The forward sweep uses the unpadded indices and the terminal reset clears
    # all planes before the reverse sweep reuses them.
    state = _yee3_state(backend,(n=dims,p=grid.npml),np,T;pad_e=nc>0 && native===Val(true))
    transpose = if nc > 0
        grad = (e=_yee3_zeros(backend,T,(nc,)),s=_yee3_zeros(backend,T,(nc,)),
                de=_yee3_zeros(backend,T,(nc,np_grad)),tau=_yee3_zeros(backend,T,(nc,np_grad)))
        _r3_transpose(native,backend,T,dims,grad)
    end
    return (;state,transpose)
end

# Buffers of one shot for a staged forward solve and transpose: the tape, the
# trace and the seed numbers belong to the shot, while the wavefield and the
# transpose workspace are shared, because the transpose resets them.
function _r3_shot_buffers(shared,backend,T,nc,np_grad,nt,trace_length)
    # All shots start at rest, so the first history column stays zero when reused.
    tape = _yee3_zeros(backend,T,(nc,3,nt+1))
    qtape = _yee3_zeros(backend,T,(nc,3,np_grad,nt+1))
    trace = _yee3_allocate(backend,T,(trace_length,))
    host_trace = _yee3_host_storage(backend) ? trace : Vector{T}(undef,trace_length)
    residual = T===Float64 ? host_trace : Vector{Float64}(undef,trace_length)
    seed = Ref((0,0.0,0.0,0.0,_UNIT_SEED))
    return (;shared.state,tape,qtape,shared.transpose,trace,host_trace,residual,seed)
end

function _r3_shot_buffer_bytes(backend,T,nc,np_grad,nt,trace_length)
    tape = sizeof(T)*3nc*(nt+1)*(1+np_grad)
    trace = sizeof(T)*trace_length
    return tape + trace + (_yee3_host_storage(backend) ? 0 : trace) + (T===Float64 ? 0 : 8trace_length)
end

# Split a survey weight around each waveform residual using an exact binary
# scale. This keeps a weighted loss representable even when r² alone is not.
@inline function _r3_scaled_residual(predicted,observed,shift)
    r=_r3_residual(predicted,observed)
    if isfinite(r) || shift>=0
        return ldexp(r,shift)
    end
    return ldexp(Float64(predicted),shift)+ldexp(_r3_residual(0.,observed),shift)
end

# Wide data can lie outside binary64 even when the weighted loss is finite.
# Apply the power of two before rounding the difference, including near zero.
function _r3_scaled_residual(predicted,observed::_R3WideSample,shift)
    x, y = Float64(predicted), observed.value
    isfinite(x) || return x
    if y isa Union{Integer,Rational}
        Q = Rational{BigInt}
        return _round_receiver_ratio((Q(x)-Q(y)) * (big(2)//1)^shift)
    end
    # Subtract at the precision of a binary64 rounding boundary. Keep MPFR's
    # direction of rounding even for a very large exponent gap.
    return _rounded_receiver_difference(BigFloat(x; precision=53),
        y isa BigFloat ? y : BigFloat(y; precision=128), shift)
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

# Native sweeps flush subnormals. For very weak drives, raise the seed
# by the same binary factor in every block so that a field times its
# cotangent can survive until the material pullback. Avoid boosting
# shots whose time or Ampere coefficients can amplify a weak drive.
function _r3_seed_shift(ctx,density)
    0 < maximum(abs,density) < 0x1p-400 || return 0
    0x1p-128 < ctx.g.epsdt < 0x1p128 || return 0
    return maximum(abs,ctx.dc.cb) < 0x1p128 ? 128 : 0
end

# With the scaled representation the cotangent of cb can itself
# underflow before the constitutive pullback. Reserve 128 binary
# orders for the seed when even the largest current is very weak.
function _r3_seed_shift(ctx,density::_Yee3Current{T}) where T
    isempty(density.factors) && return _r3_seed_shift(ctx,density.values)
    maximum(x -> iszero(x.factor) ? abs(x.value) : zero(T),density) < 0x1p-400 || return 0
    return maximum(abs,ctx.dc.cb) < 0x1p480 ? 128 : 0
end

# The loss splits a shot weight between two residuals. Its derivative
# multiplies just one of them by a field, which can be much smaller or
# larger than the scaled residual. Move the remaining binary weight into
# the seed, leaving 32 bits around unit peak for intermediate products.
# Retain the separate boost needed for a weak current density.
function _r3_weighted_seed_shift(extra,weight,residual)
    power = cld(exponent(weight),2)
    iszero(power) && return extra
    peak = maximum(abs,residual)
    iszero(peak) && return extra
    target = -exponent(peak)
    power > 0 && target > 0 && return max(extra,min(power,target+32))
    power < 0 && target < 0 && iszero(extra) && return max(power,target-32)
    return extra
end

# The forward solve of `_r3_shot` with its receiver residual and loss; for a
# reversed shot also the tape and the seed of the transpose, scaled for T.
function _r3_forward_stage!(prepared,plan,domain,buffers,rec,::Type{T},fresh,reverse,native,nc,
                            weight,saved_seed) where T
    bk,g=prepared.backend,prepared.g
    nt,nr=size(plan.observed)
    samples=length(plan.observed)
    (;state,tape,qtape)=buffers
    _yee3_initialize!(state,g,nothing,!fresh)
    if reverse && native
        _r3n_forward!(prepared,state,plan,domain.runs,tape,qtape,rec)
    elseif reverse
        # The magnetic kernel of every step records the tape and the receivers of
        # the step before (`_yee3_late!`); the last step is recorded here.
        recorder=(;nodes=plan.nodes,components=plan.components,values=rec)
        cells=(;cells=domain.device_cells,tape,qtape,nvoxels=prod(g.n))
        for n in 1:nt
            _yee3_step!(prepared,state,plan.src,plan.density[n],recorder,n;tape=cells)
        end
        nt>0 && _r3_record!(bk,128)(state,domain.device_cells,tape,qtape,plan.nodes,plan.components,rec,nt,
                                    prod(g.n);ndrange=max(nr,nc))
    else
        # A line-search trial needs only the forward receiver traces.
        recorder=prepared.native===Val(true) ? (;points=plan.points,values=rec) :
                                              (;nodes=plan.nodes,components=plan.components,values=rec)
        for n in 1:nt
            _yee3_step!(prepared,state,plan.src,plan.density[n],recorder,n)
        end
        prepared.native===Val(true) || nt==0 ||
            prepared.gather(state.E,state.H,recorder,nt;ndrange=length(recorder.nodes))
    end
    _yee3_synchronize(bk)
    buffers.host_trace === buffers.trace || copyto!(buffers.host_trace,1,buffers.trace,1,samples)
    recorded=reshape(view(buffers.host_trace,1:samples),nt,nr)
    residual=T===Float64 ? recorded : reshape(view(buffers.residual,1:samples),nt,nr)
    shift=fld(exponent(weight),2)
    if iszero(shift)
        residual .= _r3_residual.(recorded,plan.observed)
    else
        residual .= _r3_scaled_residual.(recorded,plan.observed,shift)
    end
    all(isfinite,residual) || throw(DomainError(extrema(residual),"nonfinite 3D waveform residual"))
    # Short residuals can have subnormal squares even when their norm
    # is normal. Rescale before rounding the half-squared loss.
    residual_norm=_gradient_norm(residual)*sqrt(ldexp(weight,-2shift))
    misfit=(0.5*residual_norm)*residual_norm
    isfinite(misfit) || throw(DomainError(misfit,"3D waveform loss exceeds Float64 range"))
    # Keep each channel in the norm. Only the transpose combines cotangents,
    # before scaling or rounding them to the field precision.
    if !isnothing(plan.groups) && (reverse || !isnothing(saved_seed))
        _r3_combine_seeds!(residual,plan.groups)
    end
    isnothing(saved_seed) || copyto!(saved_seed,residual)
    next_peak,span = 0.,_UNIT_SEED
    reverse || return (;shift,misfit,residual_norm,next_peak,span)
    if T===Float64
        extra=_r3_weighted_seed_shift(_r3_seed_shift(prepared,plan.density),weight,residual)
        extra!=0 && (recorded .= ldexp.(residual,extra))
        shift+=extra
    else
        # Scale each seed range separately and undo the exact
        # power of two in Float64 after its transpose. The pole sensitivities
        # use the same kind of scaling.
        peak=maximum(abs,residual)
        extra=peak>0 ? -exponent(peak) : 0
        span=_float32_seed_span(recorded,residual,plan.density.values,g.dtmu,maximum(g.invh),
                                g.epsdt,prepared.max_cb,tape,qtape)
        next_peak=_float32_seed_band!(recorded,residual,extra,span)
        if native && span.tape_shift < 0
            # A weak sample can cross floatmin when a strong one is halved.
            _field_mode_3d(_float32_scale_history!,false,tape,span)
            isempty(qtape) || _field_mode_3d(_float32_scale_history!,false,qtape,span)
        else
            _float32_scale_history!(tape,span)
            isempty(qtape) || _float32_scale_history!(qtape,span)
        end
        shift+=extra+span.boost+span.tape_shift
        all(isfinite,recorded) || throw(DomainError(extrema(residual),"receiver residual exceeds the adjoint precision"))
    end
    buffers.host_trace === buffers.trace || copyto!(buffers.trace,1,buffers.host_trace,1,samples)
    return (;shift,misfit,residual_norm,next_peak,span)
end

function _r3_shot(grid,prepared,plan,domain,sens,::Type{T}; reverse=true,workspace=nothing,
                  weight::Float64=1.,saved_seed=nothing,stage::Symbol=:full,gradient_view=nothing) where T
    # stage=:forward stops after the forward solve, with the tape, the receiver seed and
    # the numbers of the shot stored in its own buffers; stage=:transpose starts from them.
    stage in (:full,:forward,:transpose) || throw(ArgumentError("unknown shot stage $stage"))
    stage===:full || (reverse && !isnothing(workspace)) ||
        throw(ArgumentError("a staged shot reverses into buffers of its own"))
    bk,g,dc=prepared.backend,prepared.g,prepared.dc
    np=length(_yee3_poles(dc.cp))
    nc=reverse ? length(domain.cells) : 0
    nt,nr=size(plan.observed)
    np_grad=reverse ? size(sens.weights.old,2) : 0
    fresh=isnothing(workspace)
    samples=length(plan.observed)
    native=prepared.native===Val(true)
    buffers=if fresh
        shared=_r3_shared_workspace(grid,bk,np,T,nc,np_grad,prepared.native)
        _r3_shot_buffers(shared,bk,T,nc,np_grad,nt,samples)
    else
        workspace
    end
    rec=reshape(view(buffers.trace,1:samples),nt,nr)
    if stage===:transpose
        shift,misfit,residual_norm,next_peak,span=buffers.seed[]
    else
        (;shift,misfit,residual_norm,next_peak,span)=_r3_forward_stage!(
            prepared,plan,domain,buffers,rec,T,fresh,reverse,native,nc,weight,saved_seed)
        reverse || return (;misfit,residual_norm)
        if stage===:forward
            buffers.seed[]=(shift,misfit,residual_norm,next_peak,span)
            return (;misfit,residual_norm)
        end
    end
    # A large field can force the seed down even for a different, weak
    # arrival. Keep its subnormal products until rescaling in Float64.
    # Apply this to both stored and recomputed shots and every seed band.
    if T === Float32 && native && span.boost < 0
        prepared = merge(prepared,(;flush=false))
    end
    gradient = _r3_transpose_gradient!(prepared,plan,domain,sens,buffers,rec,T,fresh,
                                       gradient_view,weight,shift)
    while T===Float32 && next_peak>0
        recorded=reshape(view(buffers.host_trace,1:samples),nt,nr)
        residual=reshape(view(buffers.residual,1:samples),nt,nr)
        extra=-exponent(next_peak)
        shift=fld(exponent(weight),2)+extra+span.boost+span.tape_shift
        next_peak=_float32_seed_band!(recorded,residual,extra,span)
        buffers.host_trace === buffers.trace || copyto!(buffers.trace,1,buffers.host_trace,1,samples)
        part = _r3_transpose_gradient!(prepared,plan,domain,sens,buffers,rec,T,false,
                                       nothing,weight,shift)
        for (dst,src) in zip(_r3_channels(values(gradient)...),_r3_channels(values(part)...))
            dst .+= src
        end
    end
    all(a -> all(isfinite,a),(gradient.eps_inf,gradient.sigma,gradient.strengths...,gradient.relaxation_times...)) ||
        throw(DomainError(misfit,"nonfinite 3D material gradient"))
    stats=(;masked_voxels=nc,time_steps=nt,field_precision=T,
            electric_tape_bytes=sizeof(T)*3nc*(nt+1),polarization_tape_bytes=sizeof(T)*3nc*(nt+1)*np_grad)
    return (;misfit,gradient,stats,residual_norm)
end

function _r3_transpose_gradient!(prepared,plan,domain,sens,buffers,rec,::Type{T},fresh,
                                 gradient_view,weight,shift) where T
    bk,g,dc=prepared.backend,prepared.g,prepared.dc
    native=prepared.native===Val(true)
    nt,nr=size(rec)
    (;state,tape,qtape)=buffers
    np_grad=size(qtape,3)
    # Reuse primal field and CPML storage for the identically zero terminal adjoint.
    _yee3_initialize!(state,g,nothing,true)
    grad=buffers.transpose.grad
    if native
        if !fresh
            # The sweep writes W before it reads it.
            for a in grad
                fill!(a,zero(T))
            end
        end
        _r3n_reverse!(prepared,state,buffers.transpose,plan,domain.runs,sens.weights,tape,qtape,rec,nt)
    else
        (;qe,qh)=buffers.transpose
        if !fresh
            for group in (qe,qh,grad), a in group
                fill!(a,zero(T))
            end
        end
        inject=_r3_inject!(bk,128)
        # Workgroups of 32 cells along x, as in the forward kernels, so that a warp reads
        # contiguous memory.
        electric=_r3_e_bar!(bk,(32,4,2))
        magnetic=_r3_h_bar!(bk,(32,4,2))
        for n in nt:-1:1
            inject(state,plan.nodes,plan.components,plan.order,rec,n;ndrange=isnothing(plan.order) ? nr : length(plan.order))
            electric(state,qh,qe,dc,prepared.profiles.e,g,domain.slots,tape,qtape,grad,sens.weights,n;ndrange=g.n)
            magnetic(state,qe,qh,prepared.profiles.h,g;ndrange=g.n)
        end
    end
    _yee3_synchronize(bk)
    # Widen native products before restoring a caller's flush-to-zero mode.
    gradient = if T === Float32 && native && !prepared.flush
        _field_mode_3d(_r3_host_gradient!,false,grad,gradient_view,sens,np_grad,T)
    else
        _r3_host_gradient!(grad,gradient_view,sens,np_grad,T)
    end
    return _r3_rescale_gradient!(gradient,weight,shift)
end

function _r3_host_gradient!(grad,gradient_view,sens,np_grad,::Type{T}) where T
    if isnothing(gradient_view)
        (;eps_inf=Float64.(_r3_host(grad.e)),sigma=Float64.(_r3_host(grad.s)),
          strengths=_r3_pole_gradient(grad.de,sens.strength_shift,np_grad),
          relaxation_times=_r3_pole_gradient(grad.tau,sens.time_shift,np_grad))
    else
        result,staging = gradient_view
        if !isnothing(staging)
            foreach(copyto!,staging,grad)
            grad = staging
        end
        if T === Float32
            copyto!(result.eps_inf,grad.e)
            copyto!(result.sigma,grad.s)
        end
        if !isnothing(sens.strength_shift)
            for p in 1:np_grad
                @views result.strengths[p] .= ldexp.(Float64.(grad.de[:,p]),sens.strength_shift[:,p])
                @views result.relaxation_times[p] .= ldexp.(Float64.(grad.tau[:,p]),sens.time_shift[:,p])
            end
        end
        result
    end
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

Forward and transpose kernels execute on the selected backend. Without a
backend, the forward and reverse sweeps run as native loops over the interior
and the CPML strips, on several threads when Julia has them. They perform the
operations of the kernels in the same order. Native sweeps flush subnormal
inputs and results to zero unless the model, grid or CPML coefficients include
a subnormal value. A native Float32 reverse sweep also preserves subnormals
when large fields or coefficients require reducing the normalized seed.
Different arithmetic modes can affect intermediate results
as well as recorded fields. Differences observed in tests were at the level
of rounding errors for fields of ordinary size (the field ahead of a
wavefront decays through the subnormal range, in Float32 already on a grid of
44 x 40 x 36 cells), and by up to 1e-3 in single entries when the whole field
lies within a few orders of magnitude of the smallest normal number (Float32
fields below about 1e-30). Host arrays carry the returned gradient.
The time history stores three electric samples per
selected voxel per time level, plus three polarization samples per requested
pole for strength/time derivatives. `stats` reports both tape payloads.
"""
function gradient3d(grid::YeeGrid3D,model::DebyeModel3D,source::YeePoint3D,receivers,waveform,observed;
                    mask=trues(grid.nx,grid.ny,grid.nz),pole_gradients::Bool=false,
                    backend=nothing,precision::Type=_field_precision(backend))
    precision in (Float32,Float64) || throw(ArgumentError("field precision must be Float32 or Float64"))
    prepared=_yee3_prepare(grid,model,backend,precision;compact=true)
    domain=_r3_domain(grid,mask,backend)
    plan=_r3_plan(grid,source,receivers,waveform,observed,backend,precision;borrow=true)
    sens=_r3_pole_sens(grid,model,domain.cells,backend,precision,pole_gradients)
    result=_r3_shot(grid,prepared,plan,domain,sens,precision)
    return (;result.misfit,result.gradient,result.stats)
end

# Project the permittivity step onto the same stability constraint as the
# forward solve. Rejecting the entire trial when one voxel is on the CFL
# limit would prevent the other coordinates from moving.
function _r3_cfl_bounds!(lower,initial,grid,cells,stride)
    required = (grid.dt*hypot(inv.(grid.spacing)...)/sqrt(eps0*mu0))^2
    required <= first(lower) && return lower
    dims = size(grid)
    indices = CartesianIndices(dims)
    for (k,cell) in enumerate(cells)
        i,j,l = Tuple(indices[cell])
        _yee3_active_anchor(i,j,l,dims) || continue
        floor = required
        site = _yee3_site_properties(initial,cell)
        for p in eachindex(site.strengths)
            if iszero(site.relaxation_times[p])
                floor -= site.strengths[p]
            end
        end
        # Rounding at the limit must not exclude the validated initial model.
        slot = (k-1)*stride+1
        lower[slot] = max(lower[slot],min(floor,site.eps_inf))
    end
    return lower
end

function _r3_edges(grid,mask,cells)
    h = grid.spacing
    volume = prod(h)
    weights = map(d -> volume/d^2,h)
    normal(x) = floatmin(Float64) <= x < Inf
    if normal(h[1]*h[2]) && normal(volume) && all(d -> normal(d^2),h) && all(normal,weights)
        return _r3_edges_with_weights(mask,cells,weights)
    end
    # Face area divided by edge length. Keep the exponent separate until
    # the regularization weight and the parameter difference are known.
    scaled = ntuple(3) do i
        a,ea = frexp(h[mod1(i+1,3)])
        b,eb = frexp(h[mod1(i+2,3)])
        d,ed = frexp(h[i])
        (a*b/d,ea+eb-ed)
    end
    return _r3_edges_with_weights(mask,cells,scaled)
end

function _r3_edges_with_weights(mask,cells,weights)
    # _r3_mask_cells gives sorted linear indices. Each forward neighbor
    # is a fixed offset away, so three cursors can replace a grid-sized lookup.
    nx,ny,_ = size(mask)
    offsets = (1,nx,nx*ny)
    cursor = ones(Int,3)
    edges = Tuple{Int,Int,eltype(weights)}[]
    sizehint!(edges,3length(cells))
    cart = CartesianIndices(mask)
    for (a,linear) in pairs(cells)
        i = cart[linear]
        for axis in 1:3
            i[axis] < size(mask,axis) || continue
            target = linear + offsets[axis]
            b = cursor[axis]
            while b <= length(cells) && cells[b] < target
                b += 1
            end
            cursor[axis] = b
            if b <= length(cells) && cells[b] == target
                push!(edges,(a,b,weights[axis]))
            end
        end
    end
    return edges
end

# Split the factors only when the weight or the unweighted square leaves
# the normal range. The final penalty and derivative may still be finite.
function _r3_scaled_edge(lambda,weight,difference)
    l,el = frexp(float(lambda))
    w,ew = weight isa Tuple ? weight : frexp(weight)
    d,ed = frexp(difference)
    return ldexp((l*w)*(d*d),el+ew+2ed), ldexp(l*w*d,el+ew+ed+1)
end

# Sum exceptional edges before rounding to the field-independent
# Float64 objective. Their gradients have already been accumulated.
function _r3_wide_penalty(x,edges,lambda,stride,offset)
    return setprecision(BigFloat,max(128,precision(BigFloat))) do
        value = BigFloat(0)
        for (a,b,weight) in edges
            ka,kb=(a-1)*stride+offset,(b-1)*stride+offset
            x[ka] == x[kb] && continue
            w = weight isa Tuple ? ldexp(BigFloat(weight[1]),weight[2]) : BigFloat(weight)
            value += w*(BigFloat(x[ka])-BigFloat(x[kb]))^2
        end
        Float64(lambda*value)
    end
end

function _r3_penalty!(gradient,x,edges,lambda,stride,offset)
    value=0.0
    varied=false
    (iszero(lambda) || iszero(offset)) && return value
    for (a,b,weight) in edges
        ka,kb=(a-1)*stride+offset,(b-1)*stride+offset
        difference=x[ka]-x[kb]
        iszero(difference) && continue
        varied=true
        w = weight isa Tuple ? 0.0 : lambda*weight
        square=difference^2
        if floatmin(Float64) <= w < Inf && floatmin(Float64) <= square < Inf
            value += w*square
            update = _quadratic_gradient(w,difference)
        else
            term,update = _r3_scaled_edge(lambda,weight,difference)
            value += term
        end
        if gradient!==nothing
            gradient[ka]+=update
            gradient[kb]-=update
        end
    end
    # Skip the wide pass on flat maps, including the initial model.
    if varied && value < length(edges)*floatmin(Float64)
        return _r3_wide_penalty(x,edges,lambda,stride,offset)
    end
    return value
end

"""
    run_fwi3d(grid, initial, sources, receivers, waveforms, observations, mask;
              param_type=:eps_inf, backend=nothing, gradient_backend=:adjoint, kwargs...)

Fit one isotropic 3D material to a survey of electric dipole sources. Supply
a shared receiver list or one list per source. Shot durations and channel
counts may differ. The objective sums each half-squared waveform residual
times its nonnegative `shot_weights` entry. The inversion copies these
weights in linear order before the first evaluation. Receiver samples retain their
electric-field (V/m) or magnetic-field (A/m) units.

Bounded L-BFGS fits `:eps_inf`, `:sigma` or interleaved `:both` under
`lower_bound/upper_bound` (default 1 and 25) and `lower_bound_sigma/upper_bound_sigma`
(default 0 and 0.1 S/m), for at most `max_iter` accepted updates (default 30).
The time step imposes a further lower bound on permittivity at updated edges
through the material CFL limit, including fixed instantaneous poles.
`eps_scale` and `sigma_scale` (default 1 and 0.005 S/m) set physical parameter step units. Optional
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
The default adjoint runs all field updates on `backend`. An objective
evaluation keeps the tape and the receiver seed of every shot when together
they take at most `keep_forward_bytes` (default 4 GiB), and the gradient at
the same point then runs only the transposes, which saves one forward solve
per iteration; `keep_forward_bytes=0` recomputes the forward solves. The optional
`:enzyme` gradient uses the CPU Float64 implementation. With more than one
Julia thread it runs the shots of one gradient concurrently, as many as fit
in three quarters of the free memory, and pauses garbage collection while they run.
In the first gradient one shot of each compiled variant runs alone, so that
Enzyme compiles while the collector runs. The variants distinguish stored
receiver seeds and sources inside or outside the inversion window.

Return `model`, `eps_inf_est`, `sigma_est`, `x`, `n_iter`, and the
objective, gradient and line-search histories of the accepted iterates.
The material mode also returns the final packed physical `gradient` and
`loss_reg_strength_history` and `loss_reg_tau_history`, each a tuple per iterate.

With `gradient_backend=:enzyme`, `block_size` and `segment_size` set the
schedule of the reverse sweep as in [`ad_gradient3d`](@ref). By default each
shot uses the schedule of `ad_gradient3d` for its own `nt`: one sweep when its
record fits in 256 MiB, otherwise one level of blocks. The shots
of one gradient run concurrently when Julia has several threads. Start Julia
with `--threads=1,N` for this: with more than one default thread, Enzyme
generates atomic updates, which slow the reverse pass of every shot.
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
                   segment_size::Union{Nothing,Integer}=nothing,callback=nothing,verbose::Bool=true,
                   keep_forward_bytes::Integer=4*2^30)
    keep_forward_bytes>=0 || throw(ArgumentError("keep_forward_bytes must be nonnegative"))
    param_type in (:eps_inf,:sigma,:both,:material) || throw(ArgumentError("unknown 3D parameter type: $param_type"))
    fit_material = param_type === :material
    pole_options = (strength_bounds,tau_bounds,strength_scales,tau_scales,lambda_strength,lambda_tau)
    fit_material || all(isnothing,pole_options) || throw(ArgumentError("pole options require param_type=:material"))
    ns=length(sources)
    ns>0 && !isempty(receivers) || throw(ArgumentError("a 3D survey requires sources and receivers"))
    length(waveforms)==length(observations)==length(shot_weights)==ns ||
        throw(DimensionMismatch("one waveform, observation and weight are required per shot"))
    all(w->w isa Real && isfinite(Float64(w)) && (w==0 || Float64(w)>0),shot_weights) && any(>(0),shot_weights) ||
        throw(ArgumentError("shot weights must be finite and nonnegative with positive total"))
    # The active shots, storage and residual seeds all depend on the same weights.
    weights=vec(collect(Float64,shot_weights))
    active_shots=gradient_backend===:enzyme ? findall(!iszero,weights) : nothing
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
    domain=gradient_backend===:enzyme ? (;cells=_r3_mask_cells(grid,mask)) : _r3_domain(grid,mask,backend)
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
    param_type === :sigma || _r3_cfl_bounds!(lower,initial,grid,cells,stride)
    upper = expand_options(upper_bound,upper_bound_sigma,ds.upper,ts.upper)
    scales = expand_options(eps_scale,sigma_scale,ds.scale,ts.scale)
    penalties = _r3_channels(lambda,lambda_sigma,ds.weight,ts.weight)
    x0 = [fields[field][cell] for cell in cells for field in selected]
    plans=[_r3_plan(grid,sources[k],rx[k],waveforms[k],observations[k],backend,precision) for k in 1:ns]
    # The line search evaluates the accepted objective before its gradient.
    # Reuse the residual for weighted or wide observations. This also keeps
    # arbitrary-precision arithmetic outside concurrent Enzyme sweeps.
    seed_cache=[gradient_backend===:enzyme && weights[k]>0 &&
                (weights[k]!=1 || eltype(plans[k].observed)===_R3WideSample) ?
                similar(plans[k].observed,Float64) : nothing for k in 1:ns]
    shot_norms=zeros(ns)
    fixed_sens=_r3_pole_sens(grid,initial,cells,backend,precision,false)
    fit_poles = !isempty(strengths)
    adjoint_cells = gradient_backend === :adjoint ? length(cells) : 0
    # Staged shots: an objective evaluation keeps the forward stage of every shot,
    # and the gradient at the same point (the accepted trial, and the start) runs
    # only the transposes, when the tapes fit in keep_forward_bytes.
    np_fit = adjoint_cells>0 ? length(strengths) : 0
    shared = _r3_shared_workspace(grid,backend,length(initial.strengths),precision,adjoint_cells,np_fit,
                                  Val(isnothing(backend)))
    # The survey sums each gradient before the next transpose resets its
    # buffers. Reuse the host arrays directly for Float64, and a single
    # set of Float64 conversion buffers for the scaled Float32 derivatives.
    gradient_view = if adjoint_cells>0
        # Copy each accelerator result to the same host arrays across shots.
        # Float64 gradients can be scaled and summed directly from those arrays.
        staging = _yee3_host_storage(backend) ? nothing :
                  map(a -> Array{precision}(undef,size(a)),shared.transpose.grad)
        grad = isnothing(staging) ? shared.transpose.grad : staging
        storage(a) = precision===Float64 ? a : similar(a,Float64)
        columns(a) = ntuple(p -> view(a,:,p),np_fit)
        result = (;eps_inf=storage(grad.e),sigma=storage(grad.s),
                   strengths=columns(storage(grad.de)),relaxation_times=columns(storage(grad.tau)))
        (result,staging)
    end
    kept_bytes = sum(weights[k]>0 ? _r3_shot_buffer_bytes(backend,precision,adjoint_cells,np_fit,
                     length(waveforms[k]),length(plans[k].observed)) : 0 for k in 1:ns)
    keep = gradient_backend===:adjoint && adjoint_cells>0 && kept_bytes<=keep_forward_bytes
    shot_buffers = keep ? [weights[k]>0 ? _r3_shot_buffers(shared,backend,precision,adjoint_cells,np_fit,
                           length(waveforms[k]),length(plans[k].observed)) : nothing for k in 1:ns] : nothing
    # Staged shots can reuse their own buffers on a backtracking trial. Only
    # the recomputation path needs a single buffer sized for the largest shot.
    common_buffers = if !keep
        active_nt = maximum(length(waveforms[k]) for k in 1:ns if weights[k]>0)
        trace_length = maximum(length(plans[k].observed) for k in 1:ns if weights[k]>0)
        _r3_shot_buffers(shared,backend,precision,adjoint_cells,np_fit,active_nt,trace_length)
    end
    staged = Ref(false)
    # Only the first objective evaluation after a gradient (and the start) is staged:
    # most iterations accept it, and backtracking trials run plain forward solves.
    stage_next = Ref(true)
    # The coefficients and pole sensitivities of the last point, for a gradient at that point.
    last_x, last_parts = Float64[], Ref{Any}(nothing)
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
    final_gradient = Ref(Float64[])
    ad_state_bytes = Ref(0)
    # Record bytes per step of an Enzyme shot (`ad_step3d.jl`), whose window is that of the
    # selected cells, and the bytes of its shadows, coefficient copies and row buffers.
    ad_window = gradient_backend === :enzyme ? _ad3_window(grid,cells) : nothing
    ad_receivers = gradient_backend === :enzyme ?
                   [_ad3_receivers(size(grid),p.points,(p.components,p.groups)) for p in plans] : nothing
    ad_record_bytes = _ad3_record_step_bytes(ad_window,length(initial.strengths),fit_poles)
    ad_shadow_bytes = _ad3_shadow_bytes(grid,length(initial.strengths),fit_poles)
    # Variants of the Enzyme shot already compiled in this inversion (`_concurrent_enzyme_shots`).
    compiled_variants = Set{Any}()
    strength_history, tau_history = typeof(zero_poles)[], typeof(zero_poles)[]
    function evaluate(x,reverse)
        use_enzyme = reverse && gradient_backend === :enzyme
        same_point = !use_enzyme && !isnothing(last_parts[]) && last_x == x
        transpose_only = keep && reverse && staged[] && same_point
        staged[] = false
        stage_now = keep && !reverse && stage_next[]
        stage_next[] = reverse
        needs_sens = fit_poles && !use_enzyme && (reverse || stage_now)
        if same_point
            # The material of this point is already in `working`.
            m = working
            prepared = last_parts[].prepared
            sens = !needs_sens ? fixed_sens :
                   !isnothing(last_parts[].sens) ? last_parts[].sens : _r3_pole_sens(grid,m,cells,backend,precision,true)
        else
            m=material(x)
            # Every Enzyme shot of one gradient reads the same voxel coefficients.
            prepared = use_enzyme ? _yee3_prepare(grid,m,nothing,Float64) :
                                    _yee3_prepare(grid,m,backend,precision;compact=true)
            sens = needs_sens ? _r3_pole_sens(grid,m,cells,backend,precision,true) : fixed_sens
            if use_enzyme
                # Enzyme coefficients are of another kind; the next point builds its own.
                last_parts[] = nothing
            else
                resize!(last_x,length(x)) .= x
                last_parts[] = (;prepared,sens=needs_sens ? sens : nothing)
            end
        end
        loss_parts=(0.0,0.0)
        g=reverse ? zeros(length(x)) : nothing
        # Enzyme shots share only read-only inputs, so they can run on separate threads.
        function enzyme_shot(k)
            weight=weights[k]
            iszero(weight) && return nothing
            # An ordinary shot of unit weight forms its own residuals.
            seeds=seed_cache[k]
            plan=plans[k]
            steps,segment=_ad3_schedule(length(plan.density),block_size,segment_size,ad_state_bytes[],ad_record_bytes)
            borrowed=@lock ad_lock (isempty(ad_free) ? nothing : pop!(ad_free))
            isnothing(borrowed) && (borrowed=_ad3_workspace(prepared,length(m.strengths);pole_gradients=fit_poles))
            try
                return _ad3_sweep(grid,m,prepared,plan.src,ad_receivers[k],plan.density,plan.observed,
                                  cells,ad_window,fit_poles,steps,seeds,isnothing(seeds) ? 1. : weight,
                                  isnothing(seeds) ? 0. : _half_square(shot_norms[k]);
                                  segment_size=segment,workspace=borrowed)
            finally
                @lock ad_lock push!(ad_free,borrowed)
            end
        end
        if use_enzyme && iszero(ad_state_bytes[])
            # The first workspace gives the size of the state; later shots borrow it.
            first_workspace=_ad3_workspace(prepared,length(m.strengths);pole_gradients=fit_poles)
            ad_state_bytes[]=sum(group -> sum(sizeof,group),first_workspace.state)
            @lock ad_lock push!(ad_free,first_workspace)
        end
        # Enzyme also specializes the source update on its coefficient activity.
        shot_variant(k) = (isnothing(seed_cache[k]),_ad3_source_active(ad_window,plans[k].src),
                           eltype(plans[k].observed),isnothing(plans[k].groups))
        function shot_memory(k)
            nt=length(plans[k].density)
            block,segment=_ad3_schedule(nt,block_size,segment_size,ad_state_bytes[],ad_record_bytes)
            return _ad3_batch_bytes(nt,block,segment,ad_state_bytes[],ad_record_bytes,ad_shadow_bytes,
                                    length(plans[k].points),length(cells),length(strengths))
        end
        enzyme_out = use_enzyme ? _concurrent_enzyme_shots(enzyme_shot,active_shots,ns;
                                                           variant=shot_variant,bytes=shot_memory,
                                                           compiled=compiled_variants) : nothing
        for k in 1:ns
            weight=weights[k]
            iszero(weight) && continue
            workspace=keep ? shot_buffers[k] : common_buffers
            out=if use_enzyme
                enzyme_out[k]
            elseif transpose_only
                _r3_shot(grid,prepared,plans[k],domain,sens,precision;reverse=true,stage=:transpose,
                         workspace,weight,gradient_view)
            elseif stage_now
                _r3_shot(grid,prepared,plans[k],domain,sens,precision;reverse=true,stage=:forward,
                         workspace,weight,saved_seed=seed_cache[k])
            else
                _r3_shot(grid,prepared,plans[k],domain,sens,precision;reverse,workspace,weight,
                         saved_seed=seed_cache[k],gradient_view)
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
        # Every shot of this objective evaluation stored its forward stage.
        stage_now && (staged[] = true)
        total=_receiver_loss(loss_parts)
        reg = zeros(length(fields))
        for (slot,field) in pairs(selected)
            reg[field] = _r3_penalty!(g,x,edges,penalties[field],stride,slot)
        end
        if fit_material && reverse
            # Only the start and accepted trials request a gradient. Record
            # the penalties here without copying x for an internal callback.
            final_gradient[] = g
            push!(strength_history,Tuple(reg[3:2:end]))
            push!(tau_history,Tuple(reg[4:2:end]))
        end
        loss = total + reg[1] + reg[2] + sum(@view reg[3:end])
        return (;terms=(total=loss,data=total,reg_eps=reg[1],reg_sigma=reg[2]),gradient=g)
    end
    function record_material(state)
        callback((;state...,loss_reg_strength=last(strength_history),loss_reg_tau=last(tau_history)))
    end
    result=_projected_lbfgs(x->evaluate(x,false).terms,x->evaluate(x,true).gradient,
                            x0,lower,upper; max_iter,verbose,scale=scales,
                            callback=fit_material && !isnothing(callback) ? record_material : callback)
    model=material(result.x)
    # A name of its own: `evaluate` assigns `out` for every shot.
    fitted = (;model,eps_inf_est=model.eps_inf,sigma_est=model.sigma,n_iter=length(result.loss_history)-1,result...)
    return fit_material ? (;fitted...,gradient=final_gradient[],loss_reg_strength_history=strength_history,
                           loss_reg_tau_history=tau_history) : fitted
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
