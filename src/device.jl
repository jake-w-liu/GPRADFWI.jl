# Portable Yee updates and their discrete transpose. Each node gathers its
# neighbors' contributions, so coincident receivers and CPML corners need no atomics.
import KernelAbstractions as KA
using KernelAbstractions: @kernel, @index

_field_precision(::Nothing) = Float64
_field_precision(backend::KA.Backend) = KA.supports_float64(backend) ? Float64 : Float32

@inline _estrip(i,n,p) = i <= p ? i : (i > n-p ? i-n+2p : 0)
@inline _hstrip(i,n,p) = i <= p ? i : (i >= n-p ? i-n+2p+1 : 0)

@inline function _stretch!(psi, idx, a, i, d)
    value = a.b[i]*psi[idx...] + a.c[i]*d
    psi[idx...] = value
    return value
end

# Transpose of psi_new = b*psi_old + c*d and u = d/kappa + psi_new.
@inline function _stretch_bar!(psi, idx, a, i, ubar)
    total = psi[idx...] + ubar
    psi[idx...] = a.b[i]*total
    return a.c[i]*total
end

@kernel function _device_h!(E, Hx, Hy, psi_x, psi_y, hx, hy, grid)
    i,j,shot = @index(Global, NTuple)
    @inbounds begin
        if i < grid.nx
            d = E[i+1,j,shot] - E[i,j,shot]
            v = d * hx.ik[i]
            k = _hstrip(i,grid.nx,grid.p)
            if k != 0
                v += _stretch!(psi_x,(k,j,shot),hx,i,d)
            end
            Hy[i,j,shot] += grid.hdx * v
        end
        if j < grid.ny
            d = E[i,j+1,shot] - E[i,j,shot]
            v = d * hy.ik[j]
            k = _hstrip(j,grid.ny,grid.p)
            if k != 0
                v += _stretch!(psi_y,(i,k,shot),hy,j,d)
            end
            Hx[i,j,shot] -= grid.hdy * v
        end
    end
end

@kernel function _device_e!(E, Hx, Hy, P, psi_x, psi_y, ex, ey, dc, grid,
                            source_nodes, source_density, correction, first_rx, next_rx, rec, slots, tape, n)
    ii,jj,shot = @index(Global, NTuple)
    i, j = ii+1, jj+1
    @inbounds begin
        dhy = Hy[i,j,shot] - Hy[i-1,j,shot]
        dhx = Hx[i,j,shot] - Hx[i,j-1,shot]
        vx, vy = dhy*ex.ik[i], dhx*ey.ik[j]
        ix, iy = _estrip(i,grid.nx,grid.p), _estrip(j,grid.ny,grid.p)
        if ix != 0
            vx += _stretch!(psi_x,(ix,j,shot),ex,i,dhy)
        end
        if iy != 0
            vy += _stretch!(psi_y,(i,iy,shot),ey,j,dhx)
        end
        forcing = vx*grid.idx - vy*grid.idy
        at_source = i + (j-1)*grid.nx == source_nodes[shot]
        if at_source
            forcing += source_density[n,shot]
        end
        e = dc.ca[i,j]*E[i,j,shot] + dc.cb[i,j]*forcing
        for pole in axes(P,3)
            e += dc.cp[i,j,pole]*P[i,j,pole,shot]
        end
        if !isnothing(correction) && at_source
            e += correction[n,shot]
        end
        E[i,j,shot] = e
        for pole in axes(P,3)
            P[i,j,pole,shot] = dc.c1[i,j,pole]*P[i,j,pole,shot] + dc.c2[i,j,pole]*e
        end
        r = first_rx[i,j,shot]
        while r != 0
            rec[n,r] = e
            r = next_rx[r]
        end
        if size(tape,1) > 0
            k = slots[i,j]
            if k != 0
                n == 1 && (tape[k,1,shot] = zero(e))
                tape[k,n+1,shot] = e
            end
        end
    end
end

@kernel function _device_e_bar!(Ebar, Pbar, exbar, eybar, qx, qy, wx, wy,
                                ex, ey, dc, grid, first_rx, residual,
                                slots, tape, ge, gs, n)
    ii,jj,shot = @index(Global, NTuple)
    i, j = ii+1, jj+1
    @inbounds begin
        eb = Ebar[i,j,shot] + (wx[i-1,j,shot]-wx[i,j,shot]) + (wy[i,j-1,shot]-wy[i,j,shot])
        r = first_rx[i,j,shot]
        if r != 0
            eb += residual[n,r]
        end
        for pole in axes(Pbar,3)
            eb += dc.c2[i,j,pole]*Pbar[i,j,pole,shot]
        end
        for pole in axes(Pbar,3)
            Pbar[i,j,pole,shot] = dc.c1[i,j,pole]*Pbar[i,j,pole,shot] + dc.cp[i,j,pole]*eb
        end
        Ebar[i,j,shot] = dc.ca[i,j]*eb
        curlbar = dc.cb[i,j]*eb
        k = slots[i,j]
        if k != 0
            # Differentiate the implicit local Ampere balance, including the
            # source in Enew. Fixed poles need no primal polarization history.
            old, new = tape[k,n,shot], tape[k,n+1,shot]
            isempty(ge) || (ge[k,shot] += grid.eps_over_dt*curlbar*(old-new))
            isempty(gs) || (gs[k,shot] -= (curlbar*(old+new))/2)
        end
        bx, by = curlbar*grid.idx, -curlbar*grid.idy
        dxbar, dybar = ex.ik[i]*bx, ey.ik[j]*by
        ix, iy = _estrip(i,grid.nx,grid.p), _estrip(j,grid.ny,grid.p)
        if ix != 0
            dxbar += _stretch_bar!(exbar,(ix,j,shot),ex,i,bx)
        end
        if iy != 0
            dybar += _stretch_bar!(eybar,(i,iy,shot),ey,j,by)
        end
        qx[i,j,shot], qy[i,j,shot] = dxbar, dybar
    end
end

@kernel function _device_h_bar!(Hxbar, Hybar, hxbar, hybar, wx, wy, qx, qy, hx, hy, grid)
    i,j,shot = @index(Global, NTuple)
    @inbounds begin
        if i < grid.nx
            h = Hybar[i,j,shot] + (qx[i,j,shot]-qx[i+1,j,shot])
            Hybar[i,j,shot] = h
            b = h*grid.hdx
            v = b*hx.ik[i]
            ix = _hstrip(i,grid.nx,grid.p)
            if ix != 0
                v += _stretch_bar!(hxbar,(ix,j,shot),hx,i,b)
            end
            wx[i,j,shot] = v
        end
        if j < grid.ny
            h = Hxbar[i,j,shot] + (qy[i,j,shot]-qy[i,j+1,shot])
            Hxbar[i,j,shot] = h
            b = -h*grid.hdy
            v = b*hy.ik[j]
            iy = _hstrip(j,grid.ny,grid.p)
            if iy != 0
                v += _stretch_bar!(hybar,(i,iy,shot),hy,j,b)
            end
            wy[i,j,shot] = v
        end
    end
end

# These coefficient and index arrays are read-only throughout the kernels.
# The CPU can use matching arrays directly and convert other types once.
_upload(::KA.CPU, ::Type{T}, x::Array) where T = convert(Array{T}, x)

function _upload(backend, T, x)
    a = KA.allocate(backend, T, size(x))
    copyto!(a, x isa Array{T} ? x : Array{T}(x))
    return a
end


function _device_model(backend, config, dc_host, mask, ::Type{T}) where T
    T in (Float64,Float32) || throw(ArgumentError("choose Float64 or Float32 for device fields"))
    T === Float64 && !KA.supports_float64(backend) &&
        throw(ArgumentError("this backend supports Float32 fields only"))
    nc = isnothing(mask) ? 0 : count(mask)
    nc <= typemax(Int32) || throw(OverflowError("too many masked parameter cells"))
    nx, ny, np = config.nx, config.ny, size(dc_host.cp, 3)
    # A zero cb would silently disconnect an updated node from its curl and current,
    # even when their product with the physical coefficient fits in T.
    interior_cb = @view dc_host.cb[2:nx-1,2:ny-1]
    lo, hi = extrema(interior_cb)
    0 < T(lo) && T(hi) < Inf ||
        throw(ArgumentError("electric update coefficient exceeds the requested field precision"))
    cpml = init_cpml(config)
    upload(a) = _upload(backend, T, a)
    axis_coeffs(b, c, k) = (b=upload(b), c=upload(c), ik=upload(inv.(k)))
    hx = axis_coeffs(cpml.bh_x, cpml.ch_x, cpml.kappa_hx)
    hy = axis_coeffs(cpml.bh_y, cpml.ch_y, cpml.kappa_hy)
    ex = axis_coeffs(cpml.be_x, cpml.ce_x, cpml.kappa_ex)
    ey = axis_coeffs(cpml.be_y, cpml.ce_y, cpml.kappa_ey)
    # Polarizations are scaled by eps0 so Float32 couplings remain well scaled.
    poles(a) = reshape(a, nx, ny, np)
    dc = (ca=upload(dc_host.ca), cb=upload(dc_host.cb),
          c1=upload(poles(dc_host.c1)), c2=upload(T.(poles(dc_host.c2) ./ eps0)),
          cp=upload(T.(poles(dc_host.cp) .* eps0)))
    grid = (nx=nx, ny=ny, p=config.cpml.npml, idx=T(inv(config.dx)),
            idy=T(inv(config.dy)), eps_over_dt=T(eps0/config.dt),
            hdx=T(config.dt/(mu0*config.dx)), hdy=T(config.dt/(mu0*config.dy)))
    slots = isnothing(mask) ? KA.zeros(backend, Int32, 0, 0) :
                             _upload(backend, Int32, _build_idx_map(mask,Int32))
    # Keep a host reference for the rare source increment below.
    return (; grid, dc, slots, hx, hy, ex, ey, nc, max_cb=T(hi),
             source_cb=dc_host.cb, key=_native_grid_key(config))
end

function _device_workspace(backend, config, np, nc, width, channels, kind, ::Type{T}) where T
    nx, ny, nt, p = config.nx, config.ny, config.nt, config.cpml.npml
    alloc(dims...) = KA.allocate(backend, T, dims)
    xy() = alloc(nx, ny, width)
    xstrip() = alloc(2p, ny, width)
    ystrip() = alloc(nx, 2p, width)
    state = (; E=xy(), Hx=xy(), Hy=xy(), P=alloc(nx,ny,np,width),
              ex=xstrip(), ey=ystrip(), hx=xstrip(), hy=ystrip())
    reverse = nc == 0 ? nothing :
              (; wx=xy(), wy=xy(), qx=xy(), qy=xy(),
                 ge=alloc(kind === :sigma ? 0 : nc, width),
                 gs=alloc(kind === :eps_inf ? 0 : nc, width))
    # Each masked cell writes its own zero initial sample in the first
    # forward step. The reverse sweep reads only lanes of the current batch.
    tape = alloc(nc, nc == 0 ? 0 : nt+1, width)
    # Pack shots in the kernel buffers on the CPU. Other devices need one
    # host copy per workspace, reusable after the synchronized forward run.
    staging = backend isa KA.CPU ? nothing :
        (; first_rx=Array{Int32}(undef,nx,ny,width), next_rx=Vector{Int32}(undef,channels),
           nodes=Vector{Int}(undef,width), density=Matrix{T}(undef,nt,width))
    return (; state, reverse, tape, staging, rec=alloc(nt,channels), density=alloc(nt,width),
              nodes=KA.allocate(backend, Int, (width,)),
              first_rx=KA.allocate(backend, Int32, (nx,ny,width)),
              next_rx=KA.allocate(backend, Int32, (channels,)))
end

function _load_device_shots!(buf, configs, waveforms, ids, ::Type{T}, source_cb=nothing) where T
    c = configs[first(ids)]
    channels = sum(s -> length(configs[s].rx_ix), ids)
    width = length(ids)
    (; first_rx, next_rx, nodes, density) = isnothing(buf.staging) ? buf : buf.staging
    fill!(@view(first_rx[:,:,1:width]), 0)
    offset = 0
    correction = nothing
    for (lane, s) in enumerate(ids)
        shot = configs[s]
        nodes[lane] = shot.source.ix + (shot.source.iy-1) * c.nx
        area = c.dx*c.dy
        for n in 1:c.nt
            sample = waveforms[s][n]
            density[n,lane] = floatmin(Float64) <= area < Inf ? T(sample / area) :
                T(_scaled_product_ratio(1.0, Float64(sample), c.dx, c.dy))
            # A density below the normal range can still drive a normal
            # field. Form that increment before rounding the ratio, leaving
            # the usual source and vanishing wavelet tails unchanged.
            if !isnothing(source_cb) && abs(density[n,lane]) < floatmin(T) && !iszero(sample)
                cb = Float64(T(source_cb[nodes[lane]]))
                delta = T(_scaled_product_ratio(cb, Float64(sample), c.dx, c.dy))
                if abs(delta) >= floatmin(T)
                    isnothing(correction) && (correction = zeros(T,c.nt,width))
                    correction[n,lane] = delta
                    density[n,lane] = zero(T)
                end
            end
        end
        for r in reverse(eachindex(shot.rx_ix))
            i, j = shot.rx_ix[r], shot.rx_iy[r]
            next_rx[offset+r] = first_rx[i,j,lane]
            first_rx[i,j,lane] = offset+r
        end
        offset += length(shot.rx_ix)
    end
    all(isfinite,@view(density[:,1:width])) || throw(ArgumentError("source current density exceeds the field precision"))
    # Transfer only the active lanes and channels of a short final batch.
    if !isnothing(buf.staging)
        copyto!(buf.first_rx, 1, first_rx, 1, c.nx*c.ny*width)
        copyto!(buf.next_rx, 1, next_rx, 1, channels)
        copyto!(buf.nodes, 1, nodes, 1, width)
        copyto!(buf.density, 1, density, 1, c.nt*width)
    end
    # Keep the ordinary integer result. A tuple containing an optional
    # matrix allocates even when the batch needs no correction.
    return isnothing(correction) ? channels : (channels,correction)
end

_zero_device_fields!(fields) = foreach(a -> fill!(a, zero(eltype(a))), fields)

function _device_result(loss,gradient,bytes)
    _checked_waveform_loss(loss)
    isnothing(gradient) || _checked_material_gradient(gradient)
    return (;misfit=loss,gradient,trajectory_bytes=bytes)
end

# The kernels finish before the host reads these columns. Keep a view on
# the CPU and transfer only the current batch on other devices.
_host_columns(a::Matrix, n) = view(a, :, 1:n)
_host_columns(a, n) = Array(@view a[:,1:n])

# An arrival at a weak receiver can carry the only derivative of a cell.
# Measure the smallest nonzero field that actually contributes a residual.
# Allow a factor of 256 for local material coefficients. Raising all seeds
# by a power of two lets channels share a transpose even at a weak wavefront.
const _UNIT_SEED = (width=126, boost=0, tape_shift=0, clear_from=0)

function _float32_history_peak(history,last)
    (isnothing(history) || isempty(history)) && return 0f0
    return maximum(abs,selectdim(history,ndims(history),1:last+1))
end

function _float32_seed_span(recorded,residual,density,dtmu,invh,epsdt,max_cb,tape,qtape=nothing)
    smallest, largest = Inf32, 0f0
    low, high = Inf, 0.
    last = 0
    @inbounds for r in axes(recorded,2), n in axes(recorded,1)
        a = abs(recorded[n,r])
        largest = max(largest,a)
        v = abs(residual[n,r])
        iszero(v) && continue
        last = max(last,n)
        low, high = min(low,v), max(high,v)
        iszero(a) || (smallest = min(smallest,a))
    end
    # The source can be stronger than every receiver. A large, exactly
    # matched arrival after the last seed cannot affect the gradient.
    u, r, cb = Float64(dtmu), Float64(invh), Float64(max_cb)
    field = max(1.,Float64(largest),cb*maximum(abs,density;init=0f0))
    # Unused fields near floatmax can still overflow E_old+E_new and
    # turn a zero cotangent into NaN. Clear only this exceptional tail.
    clear_from = last < length(density) && field >= 0x1p127 ? last+2 : 0
    iszero(last) && return (;width=126,boost=0,tape_shift=0,clear_from)
    # The largest coefficient need not be at the source, and a large
    # field may never reach a selected cell. Only near the upper limit,
    # inspect the saved part of the trajectory before reducing a seed.
    if field*max(1.,cb,cb*epsdt) >= 0x1p96
        field = max(1.,Float64(_float32_history_peak(tape,last)),
                    Float64(_float32_history_peak(qtape,last)))
    end
    # Even a small seed cannot prevent overflow in a sum of two fields.
    # Material derivatives are linear in the stored histories.
    tape_shift = field >= 0x1p127 ? -1 : 0
    natural = isfinite(smallest) ? 118 + exponent(smallest) + tape_shift : 126
    width = min(126, exponent(high)-exponent(low))
    # Bound a unit seed times the curl, permittivity and material factors.
    # Leave 30 binary orders when boosting weak channels and at least ten
    # for propagation and sums when a strong shot requires a smaller seed.
    growth = max(cb*r,field*max(1.,cb,cb*epsdt))*max(1.,u*r)
    power = exponent(growth)
    boost = power > 116 ? max(-126,116-power) : min(max(0,width-natural),max(0,96-power))
    span = clamp(min(126,natural) + boost,0,126)
    return (;width=span,boost,tape_shift,clear_from)
end

function _float32_scale_history!(history,span)
    if span.clear_from != 0
        d = ndims(history)
        fill!(selectdim(history,d,span.clear_from:size(history,d)),0f0)
    end
    span.tape_shift == 0 || (history .*= ldexp(1f0,span.tape_shift))
    return nothing
end

# Pack one range of nonzero receiver cotangents into normal Float32 values.
# Each seed participates in one transpose. The caller removes the scale,
# including any common boost, after converting the gradient to Float64.
function _float32_seed_band!(dest,residual,shift,span)
    lo = ldexp(1.,-shift-span.width)
    hi = ldexp(2.,-shift)
    extra = shift+span.boost
    remaining = 0.
    @inbounds for i in eachindex(dest,residual)
        v = residual[i]
        a = abs(v)
        if a < lo
            remaining = max(remaining,a)
            dest[i] = 0f0
        else
            dest[i] = a >= hi ? 0f0 : Float32(ldexp(v,extra))
        end
    end
    return remaining
end

function _device_group(backend, configs, observations, waveforms, ids, model,
                       kind, batch_size, ::Type{T}, gathers=nothing) where T
    c = configs[first(ids)]
    nx, ny, nt = c.nx, c.ny, c.nt
    nc, np = model.nc, size(model.dc.cp, 3)
    width = min(batch_size, length(ids))
    batches = Iterators.partition(ids, width)
    max_channels = maximum(batch -> sum(s -> length(configs[s].rx_ix), batch), batches)
    max_channels <= typemax(Int32) || throw(OverflowError("too many receiver channels in a shot batch"))
    buf = _device_workspace(backend, c, np, nc, width, max_channels, kind, T)
    state = buf.state
    hk!, ek! = _device_h!(backend,(32,4,1)), _device_e!(backend,(32,4,1))
    ebar!, hbar! = _device_e_bar!(backend,(32,4,1)), _device_h_bar!(backend,(32,4,1))
    gradient = nc == 0 ? nothing : zeros(_parameter_stride(kind) * nc)
    shifts = zeros(Int,width)
    # A Float32 transpose needs the residual in Float64 only until that
    # shot's peak is known. Reuse one gather across lanes and batches.
    scratch = T === Float32 && nc > 0 ?
              Matrix{Float64}(undef,nt,maximum(s -> length(configs[s].rx_ix), ids)) : nothing
    loss_parts = (0.0, 0.0)
    for batch in batches
        loaded = _load_device_shots!(buf, configs, waveforms, batch, T, model.source_cb)
        if loaded isa Int
            channels = loaded
            correction = nothing
        else
            channels,extra = loaded
            correction = _upload(backend,T,extra)
        end
        full = (nx,ny,length(batch))
        interior = (nx-2,ny-2,length(batch))
        _zero_device_fields!(state)
        for n in 1:nt
            hk!(state.E,state.Hx,state.Hy,state.hx,state.hy,model.hx,model.hy,model.grid; ndrange=full)
            ek!(state.E,state.Hx,state.Hy,state.P,state.ex,state.ey,model.ex,model.ey,
                model.dc,model.grid,buf.nodes,buf.density,correction,buf.first_rx,buf.next_rx,
                buf.rec,model.slots,buf.tape,n; ndrange=interior)
        end
        KA.synchronize(backend)
        host_records = _host_columns(buf.rec, channels)
        if isnothing(observations)
            all(isfinite,host_records) || throw(DomainError(extrema(host_records),"nonfinite 2D receiver fields"))
            # Convert directly into each owned gather. A single downloaded
            # matrix already belongs to this shot, but a host view does not.
            isnothing(gathers) && return convert(Matrix{Float64},host_records)
            offset = 0
            for s in batch
                nr = length(configs[s].rx_ix)
                shot = length(batch) == 1 ? host_records : view(host_records,:,offset+1:offset+nr)
                gathers[s] = convert(Matrix{Float64},shot)
                offset += nr
            end
            continue
        end
        offset = 0
        pending = nothing
        for (lane,s) in enumerate(batch)
            obs = observations[s]
            cols = offset+1:offset+size(obs,2)
            residual = isnothing(scratch) ? view(host_records,:,cols) : view(scratch,:,1:size(obs,2))
            shot_parts = (0.0, 0.0)
            @inbounds for r in axes(obs, 2), n in axes(obs, 1)
                v = _receiver_residual(Float64(host_records[n,offset+r]),obs[n,r])
                nc == 0 || (residual[n,r] = v)
                shot_parts = _add_receiver_loss(shot_parts, v)
            end
            loss_parts = map(+, loss_parts, shot_parts)
            # Each node reads one seed. Sum in Float64 before choosing a
            # Float32 scale or transferring the residuals to the device.
            if nc != 0
                groups = _collocated_receivers(configs[s])
                if !isnothing(groups)
                    for indices in groups.ranges
                        _combine_receiver_group!(residual, groups.order, indices)
                    end
                end
            end
            if nc != 0 && T !== Float64
                # Shot amplitudes and residual scales can vary across lanes.
                peak = maximum(abs,residual)
                isfinite(peak) || throw(DomainError(peak,"nonfinite receiver residual"))
                shifts[lane] = peak > 0 ? -exponent(peak) : 0
                recorded = view(host_records,:,cols)
                host = isnothing(buf.staging) ? buf : buf.staging
                density = @view host.density[:,lane]
                tape = @view buf.tape[:,:,lane]
                span = _float32_seed_span(recorded,residual,density,c.dt/mu0,
                                          max(model.grid.idx,model.grid.idy),model.grid.eps_over_dt,
                                          model.max_cb,tape)
                more = _float32_seed_band!(recorded,residual,shifts[lane],span)
                _float32_scale_history!(tape,span)
                shifts[lane] += span.boost + span.tape_shift
                if more > 0
                    isnothing(pending) && (pending = Tuple{Int,UnitRange{Int},Int,typeof(span),Matrix{Float64}}[])
                    push!(pending,(lane,cols,-exponent(more),span,copy(residual)))
                end
            end
            offset += size(obs, 2)
        end
        nc == 0 && continue
        all(isfinite,host_records) || throw(DomainError(extrema(host_records),"receiver residual exceeds the adjoint precision"))
        while true
            buf.rec isa Matrix || copyto!(buf.rec, 1, host_records, 1, length(host_records))
            _zero_device_fields!(state)
            adj = buf.reverse
            _zero_device_fields!(adj)
            for n in nt:-1:1
                ebar!(state.E,state.P,state.ex,state.ey,adj.qx,adj.qy,adj.wx,adj.wy,
                      model.ex,model.ey,model.dc,model.grid,buf.first_rx,
                      buf.rec,model.slots,buf.tape,adj.ge,adj.gs,n; ndrange=interior)
                hbar!(state.Hx,state.Hy,state.hx,state.hy,adj.wx,adj.wy,adj.qx,adj.qy,
                      model.hx,model.hy,model.grid; ndrange=full)
            end
            KA.synchronize(backend)
            # Sum shot gradients in Float64. Independent lanes never atomically
            # accumulate into shared parameter cells.
            if kind !== :sigma
                ge = _host_columns(adj.ge, length(batch))
                stride = kind === :both ? 2 : 1
                for lane in axes(ge,2), k in 1:nc
                    gradient[(k-1)*stride+1] += ldexp(Float64(ge[k,lane]), -shifts[lane])
                end
            end
            if kind !== :eps_inf
                gs = _host_columns(adj.gs, length(batch))
                stride = kind === :both ? 2 : 1
                for lane in axes(gs,2), k in 1:nc
                    gradient[k*stride] += ldexp(Float64(gs[k,lane]), -shifts[lane])
                end
            end
            isnothing(pending) && break
            # A completed lane contributes zero on subsequent passes.
            fill!(host_records,0)
            remaining = 0
            for (lane,cols,shift,span,values) in pending
                shifts[lane] = shift + span.boost + span.tape_shift
                more = _float32_seed_band!(view(host_records,:,cols),values,shift,span)
                if more > 0
                    remaining += 1
                    pending[remaining] = (lane,cols,-exponent(more),span,values)
                end
            end
            resize!(pending,remaining)
            iszero(remaining) && (pending = nothing)
        end
    end
    return (; loss_parts, gradient, trajectory_bytes=sizeof(T)*length(buf.tape))
end

function _device_trace(backend, config, dc_host, src, mask, obs, kind, ::Type{T}) where T
    observations = isnothing(obs) ? nothing : (obs,)
    model = _device_model(backend, config, dc_host, mask, T)
    group = _device_group(backend, (config,), observations, (src,), 1:1, model, kind, 1, T)
    isnothing(obs) && return group
    return _device_result(_receiver_loss(group.loss_parts),group.gradient,group.trajectory_bytes)
end


function _device_coefficients(config, eps_inf, deps, tau, sigma, src)
    _validate_forward_inputs(config,eps_inf,deps,tau,sigma,src)
    return _forward_coefficients(config,eps_inf,deps,tau,sigma)
end

function _device_coefficients(config, eps_inf, medium::MultiPoleDebyeMedium, sigma, src)
    _validate_forward_inputs(config,eps_inf,view(medium.deps,:,:,1),view(medium.tau,:,:,1),sigma,src)
    # As on the native path, the coefficients validate every material value first, so that an
    # invalid eps_inf is reported as such and not as a stability violation.
    dc = init_multipole_coeffs(eps_inf,medium,sigma,config.dt,config.nx,config.ny)
    _validate_material_cfl(config, minimum(@view eps_inf[2:end-1,2:end-1]))
    return dc
end

"""
    run_forward!(backend, config, eps_inf, deps, tau, sigma, waveform; precision)
    run_forward_multipole!(backend, config, eps_inf, medium, sigma, waveform; precision)

Run spatially parallel Yee updates on a KernelAbstractions backend. Fields and
compact CPML strips stay on the device throughout the shot. Supply host material
maps and obtain an `nt × nreceiver` Float64 matrix. Field arithmetic defaults
to Float64 on double-capable backends and Float32 on other devices. The
electric forcing coefficient at each updated node must remain finite and
positive in that precision.
"""
function run_forward!(backend::KA.Backend, config::FDTDConfig, eps_inf, deps, tau, sigma,
                      src; precision::Type=_field_precision(backend))
    dc = _device_coefficients(config,eps_inf,deps,tau,sigma,src)
    # Without observations the trace is the gather; state it for inference.
    return _device_trace(backend,config,dc,src,nothing,nothing,:eps_inf,precision)::Matrix{Float64}
end

"""
    run_forward_multipole!(backend, config, eps_inf, medium, sigma, waveform; precision)

Multi-pole counterpart of the backend method of [`run_forward!`](@ref), with
the same device storage, host inputs, returned matrix and `precision` default.
"""
function run_forward_multipole!(backend::KA.Backend, config::FDTDConfig, eps_inf,
                                medium::MultiPoleDebyeMedium, sigma, src; precision::Type=_field_precision(backend))
    dc = _device_coefficients(config,eps_inf,medium,sigma,src)
    return _device_trace(backend,config,dc,src,nothing,nothing,:eps_inf,precision)::Matrix{Float64}
end

"""
    device_gradient(backend, x, config, observed, waveform, eps_bg, deps, tau, sigma_bg, mask, kind; precision)
    device_gradient(backend, x, config, observed, waveform, eps_bg, medium, sigma_bg, mask, kind; precision)

Compute the data misfit and matched discrete adjoint for `:eps_inf`, `:sigma` or
interleaved `:both`. The retained trajectory contains only selected electric
nodes. The return value reports this array's payload in bytes.
"""
function device_gradient(backend::KA.Backend, x, config, obs, src, eps_bg, deps,
                         tau, sigma_bg, mask, kind::Symbol; precision::Type=_field_precision(backend))
    _validate_objective_inputs(x,config,obs,src,eps_bg,deps,tau,sigma_bg,mask,kind)
    ei, sg = _unpack_material_maps(x,eps_bg,sigma_bg,mask,kind;borrow_fixed=true)
    dc = _device_coefficients(config,ei,deps,tau,sg,src)
    return _device_trace(backend,config,dc,src,mask,obs,kind,precision)
end

function device_gradient(backend::KA.Backend, x, config, obs, src, eps_bg,
                         medium::MultiPoleDebyeMedium, sigma_bg, mask, kind::Symbol;
                         precision::Type=_field_precision(backend))
    _validate_objective_inputs(x,config,obs,src,eps_bg,view(medium.deps,:,:,1),
                               view(medium.tau,:,:,1),sigma_bg,mask,kind)
    ei, sg = _unpack_material_maps(x,eps_bg,sigma_bg,mask,kind;borrow_fixed=true)
    dc = _device_coefficients(config,ei,medium,sg,src)
    return _device_trace(backend,config,dc,src,mask,obs,kind,precision)
end

"""
    device_survey(backend, x, configs, observations, waveforms, eps_bg, deps, tau,
                  sigma_bg, mask, kind; batch_size=1, precision, gradient=true)
    device_survey(backend, x, configs, observations, waveforms, eps_bg, medium,
                  sigma_bg, mask, kind; batch_size=1, precision, gradient=true)

Sum the full-waveform misfit over sources and, by default, its discrete adjoint.
At most `batch_size` shots with identical mesh, time sampling and CPML share a
kernel launch. Each has independent wavefields, polarization and CPML memory.
Source clocks and receiver locations or channel counts may differ across shots.
The compact electric trajectory and scratch arrays are reused between batches.
Consecutive groups with the same grid, time step and CPML settings can
share material coefficients and mask indices across different durations.

Return `(; misfit, gradient, trajectory_bytes)`; the byte count is the largest
simultaneous trajectory payload across groups. With `gradient=false`, the
result has `gradient=nothing` and `trajectory_bytes=0`.
"""
function device_survey(backend::KA.Backend, x, configs, observations, waveforms, eps_bg,
                       deps, tau, sigma_bg, mask, kind::Symbol; batch_size::Int=1,
                       precision::Type=_field_precision(backend), gradient::Bool=true)
    return _device_survey(backend, x, configs, observations, waveforms, eps_bg,
                          (deps,tau), deps, tau, sigma_bg, mask, kind, batch_size, precision, gradient)
end

function device_survey(backend::KA.Backend, x, configs, observations, waveforms, eps_bg,
                       medium::MultiPoleDebyeMedium, sigma_bg, mask, kind::Symbol;
                       batch_size::Int=1, precision::Type=_field_precision(backend), gradient::Bool=true)
    return _device_survey(backend, x, configs, observations, waveforms, eps_bg,
                          (medium,), view(medium.deps,:,:,1), view(medium.tau,:,:,1),
                          sigma_bg, mask, kind, batch_size, precision, gradient)
end

_device_grid_key(c) = (c.nx,c.ny,c.dx,c.dy,c.dt,c.nt,c.cpml)

# Native workspaces hold fields and CPML strips. Only a device batch
# stores time samples in shared arrays and requires matching durations.
_native_grid_key(c) = (c.nx,c.ny,c.dx,c.dy,c.dt,c.cpml)

# Reuse only the last read-only model in this call. Every sample buffer
# still belongs to one duration group and the reduction order is unchanged.
function _survey_device_model(previous, backend, c, e, physics, s, wave, mask, precision)
    !isnothing(previous) && previous.key == _native_grid_key(c) && return previous
    dc = _device_coefficients(c, e, physics..., s, wave)
    return _device_model(backend, c, dc, mask, precision)
end

function _device_shot_groups(configs,key=_device_grid_key)
    groups = Vector{Vector{Int}}()
    group_index = Dict{typeof(key(first(configs))),Int}()
    # Views can have Cartesian indices. Group IDs and output slots are linear.
    for s in 1:length(configs)
        slot = get!(group_index, key(configs[s])) do
            push!(groups, Int[])
            length(groups)
        end
        push!(groups[slot], s)
    end
    return groups
end

"""
    run_forward_survey(configs, waveforms, eps_inf, deps, tau, sigma;
                       backend=nothing, precision, batch_size=1)
    run_forward_survey(configs, waveforms, eps_inf, medium::MultiPoleDebyeMedium, sigma; ...)

Predict a vector of receiver gathers in input shot order. Each gather has
one row per time step and one column per receiver, including repeated channels.
The native CPU method shares fields and coefficients across shots with
the same grid, time step and CPML settings, even if their durations differ.
It propagates shots sequentially in Float64. A kernel backend can reuse the
same coefficients across consecutive groups of different durations. Each
batch contains up to `batch_size` shots of equal duration and runs in
Float32 or Float64. The default uses Float64 when the backend supports it,
and Float32 otherwise. Returned host gathers use Float64 for either precision.
"""
function run_forward_survey(configs, waveforms, eps_inf, deps, tau, sigma;
                            backend=nothing, precision::Type=_field_precision(backend), batch_size::Int=1)
    return _forward_survey(configs, waveforms, eps_inf, (deps,tau), sigma, run_forward!,
                           deps, tau, backend, precision, batch_size)
end

function run_forward_survey(configs, waveforms, eps_inf, medium::MultiPoleDebyeMedium, sigma;
                            backend=nothing, precision::Type=_field_precision(backend), batch_size::Int=1)
    return _forward_survey(configs, waveforms, eps_inf, (medium,), sigma, run_forward_multipole!,
                           view(medium.deps,:,:,1), view(medium.tau,:,:,1), backend, precision, batch_size)
end

function _forward_survey(configs, waves, eps_inf, physics, sigma, forward, deps, tau,
                         backend, precision, batch_size)
    Base.require_one_based_indexing(configs, waves)
    isempty(configs) && throw(ArgumentError("at least one shot is required"))
    length(configs) == length(waves) || throw(DimensionMismatch("each shot needs one waveform"))
    batch_size > 0 || throw(ArgumentError("batch_size must be positive"))
    if isnothing(backend)
        batch_size == 1 && precision === Float64 ||
            throw(ArgumentError("batched or Float32 propagation requires a kernel backend"))
        length(configs) == 1 && return [forward(first(configs),eps_inf,physics...,sigma,first(waves))]
    end
    for k in 1:length(configs)
        _validate_forward_inputs(configs[k],eps_inf,deps,tau,sigma,waves[k])
    end
    gathers = Vector{Matrix{Float64}}(undef,length(configs))
    key = isnothing(backend) ? _native_grid_key : _device_grid_key
    model = nothing
    for ids in _device_shot_groups(configs,key)
        k = first(ids)
        if isnothing(backend)
            dc = _device_coefficients(configs[k], eps_inf, physics..., sigma, waves[k])
            _native_shots!(configs, waves, ids, dc) do k, synthetic
                gathers[k] = synthetic
            end
        else
            model = _survey_device_model(model,backend,configs[k],eps_inf,physics,sigma,
                                         waves[k],nothing,precision)
            _device_group(backend,configs,nothing,waves,ids,model,:eps_inf,batch_size,precision,gathers)
        end
    end
    return gathers
end

function _native_shots!(consume::F, configs, waves, ids, dc) where F
    c = configs[first(ids)]
    np = size(dc.cp, 3)
    shape = dc isa DebyeCoeffs ? (c.nx, c.ny) : (c.nx, c.ny, np)
    state, profiles = _wave_workspace(c, shape)
    for k in ids
        k == first(ids) || foreach(a -> fill!(a, 0.0), state)
        synthetic = if dc isa DebyeCoeffs
            _field_mode_2d(_forward_traces, c.dt, configs[k], dc, waves[k], state, profiles)
        else
            _field_mode_2d(_multipole_traces, c.dt, configs[k], waves[k], state, profiles, dc,
                           np == 2 ? Val(2) : np)
        end
        consume(k, synthetic)
    end
    return nothing
end

function _device_survey(backend, x, configs, observations, waveforms, eps_bg, physics,
                        deps, tau, sigma_bg, mask, kind, batch_size, precision, gradient)
    batch_size > 0 || throw(ArgumentError("batch_size must be positive"))
    length(configs) == length(observations) == length(waveforms) ||
        throw(DimensionMismatch("configs, observations and waveforms must have equal lengths"))
    isempty(configs) && throw(ArgumentError("at least one shot is required"))
    Base.require_one_based_indexing(configs, observations, waveforms)
    for s in 1:length(configs)
        c = configs[s]
        _validate_objective_inputs(x,c,observations[s],waveforms[s],eps_bg,deps,tau,sigma_bg,mask,kind)
    end
    ei, sg = _unpack_material_maps(x, eps_bg, sigma_bg, mask, kind; borrow_fixed=true)
    loss_parts = (0.0, 0.0)
    peak_bytes = 0
    total = gradient ? zeros(length(x)) : nothing
    model = nothing
    for ids in _device_shot_groups(configs)
        s = first(ids)
        model = _survey_device_model(model,backend,configs[s],ei,physics,sg,
                                     waveforms[s],gradient ? mask : nothing,precision)
        result = _device_group(backend, configs, observations, waveforms, ids, model,
                               kind, batch_size, precision)
        loss_parts = map(+, loss_parts, result.loss_parts)
        gradient && (total .+= result.gradient)
        peak_bytes = max(peak_bytes, result.trajectory_bytes)
    end
    return _device_result(_receiver_loss(loss_parts),total,peak_bytes)
end
