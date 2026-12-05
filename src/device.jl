# Portable Yee updates and their discrete transpose. Each node gathers its
# neighbors' contributions, so coincident receivers and CPML corners need no atomics.
import KernelAbstractions as KA
using KernelAbstractions: @kernel, @index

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
    i,j = @index(Global, NTuple)
    @inbounds begin
        if i < grid.nx
            d = E[i+1,j] - E[i,j]
            v = d * hx.ik[i]
            k = _hstrip(i,grid.nx,grid.p)
            if k != 0
                v += _stretch!(psi_x,(k,j),hx,i,d)
            end
            Hy[i,j] += grid.hdx * v
        end
        if j < grid.ny
            d = E[i,j+1] - E[i,j]
            v = d * hy.ik[j]
            k = _hstrip(j,grid.ny,grid.p)
            if k != 0
                v += _stretch!(psi_y,(i,k),hy,j,d)
            end
            Hx[i,j] -= grid.hdy * v
        end
    end
end

@kernel function _device_e!(E, Hx, Hy, P, psi_x, psi_y, ex, ey, dc, grid,
                            source_density, first_rx, next_rx, rec, slots, tape, n)
    ii,jj = @index(Global, NTuple)
    i, j = ii+1, jj+1
    @inbounds begin
        dhy = Hy[i,j] - Hy[i-1,j]
        dhx = Hx[i,j] - Hx[i,j-1]
        vx, vy = dhy*ex.ik[i], dhx*ey.ik[j]
        ix, iy = _estrip(i,grid.nx,grid.p), _estrip(j,grid.ny,grid.p)
        if ix != 0
            vx += _stretch!(psi_x,(ix,j),ex,i,dhy)
        end
        if iy != 0
            vy += _stretch!(psi_y,(i,iy),ey,j,dhx)
        end
        forcing = vx*grid.idx - vy*grid.idy
        if i == grid.si && j == grid.sj
            forcing += source_density
        end
        e = dc.ca[i,j]*E[i,j] + dc.cb[i,j]*forcing
        for pole in axes(P,3)
            e += dc.cp[i,j,pole]*P[i,j,pole]
        end
        E[i,j] = e
        for pole in axes(P,3)
            P[i,j,pole] = dc.c1[i,j,pole]*P[i,j,pole] + dc.c2[i,j,pole]*e
        end
        r = first_rx[i,j]
        while r != 0
            rec[n,r] = e
            r = next_rx[r]
        end
        if size(tape,1) > 0
            k = slots[i,j]
            if k != 0
                tape[k,n+1] = e
            end
        end
    end
end

@kernel function _device_e_bar!(Ebar, Pbar, exbar, eybar, qx, qy, wx, wy,
                                ex, ey, dc, grid, first_rx, next_rx, residual,
                                slots, tape, ge, gs, n)
    ii,jj = @index(Global, NTuple)
    i, j = ii+1, jj+1
    @inbounds begin
        eb = Ebar[i,j] + (wx[i-1,j]-wx[i,j]) + (wy[i,j-1]-wy[i,j])
        r = first_rx[i,j]
        while r != 0
            eb += residual[n,r]
            r = next_rx[r]
        end
        for pole in axes(Pbar,3)
            eb += dc.c2[i,j,pole]*Pbar[i,j,pole]
        end
        for pole in axes(Pbar,3)
            Pbar[i,j,pole] = dc.c1[i,j,pole]*Pbar[i,j,pole] + dc.cp[i,j,pole]*eb
        end
        Ebar[i,j] = dc.ca[i,j]*eb
        curlbar = dc.cb[i,j]*eb
        k = slots[i,j]
        if k != 0
            # Differentiate the implicit local Ampere balance, including the
            # source in Enew. Fixed poles need no primal polarization history.
            old, new = tape[k,n], tape[k,n+1]
            ge[k] += grid.eps_over_dt*curlbar*(old-new)
            gs[k] -= (curlbar*(old+new))/2
        end
        bx, by = curlbar*grid.idx, -curlbar*grid.idy
        dxbar, dybar = ex.ik[i]*bx, ey.ik[j]*by
        ix, iy = _estrip(i,grid.nx,grid.p), _estrip(j,grid.ny,grid.p)
        if ix != 0
            dxbar += _stretch_bar!(exbar,(ix,j),ex,i,bx)
        end
        if iy != 0
            dybar += _stretch_bar!(eybar,(i,iy),ey,j,by)
        end
        qx[i,j], qy[i,j] = dxbar, dybar
    end
end

@kernel function _device_h_bar!(Hxbar, Hybar, hxbar, hybar, wx, wy, qx, qy, hx, hy, grid)
    i,j = @index(Global, NTuple)
    @inbounds begin
        if i < grid.nx
            h = Hybar[i,j] + (qx[i,j]-qx[i+1,j])
            Hybar[i,j] = h
            b = h*grid.hdx
            v = b*hx.ik[i]
            ix = _hstrip(i,grid.nx,grid.p)
            if ix != 0
                v += _stretch_bar!(hxbar,(ix,j),hx,i,b)
            end
            wx[i,j] = v
        end
        if j < grid.ny
            h = Hxbar[i,j] + (qy[i,j]-qy[i,j+1])
            Hxbar[i,j] = h
            b = -h*grid.hdy
            v = b*hy.ik[j]
            iy = _hstrip(j,grid.ny,grid.p)
            if iy != 0
                v += _stretch_bar!(hybar,(i,iy),hy,j,b)
            end
            wy[i,j] = v
        end
    end
end

function _upload(backend, T, x)
    a = KA.allocate(backend, T, size(x))
    copyto!(a, Array{T}(x))
    return a
end

function _device_trace(backend, config, dc_host, src, mask, obs, kind, ::Type{T}) where T
    T in (Float64,Float32) || throw(ArgumentError("choose Float64 or Float32 for device fields"))
    nx, ny, nt = config.nx, config.ny, config.nt
    np = size(dc_host.cp,3)
    nrx = length(config.rx_ix)
    differentiate = obs !== nothing
    nc = differentiate ? count(mask) : 0
    cpml = init_cpml(config)
    upload(a) = _upload(backend,T,a)
    axis_coeffs(b,c,k) = (b=upload(b), c=upload(c), ik=upload(inv.(k)))
    hx = axis_coeffs(cpml.bh_x, cpml.ch_x, cpml.kappa_hx)
    hy = axis_coeffs(cpml.bh_y, cpml.ch_y, cpml.kappa_hy)
    ex = axis_coeffs(cpml.be_x, cpml.ce_x, cpml.kappa_ex)
    ey = axis_coeffs(cpml.be_y, cpml.ce_y, cpml.kappa_ey)
    # Store polarization in units of eps0 so the material coupling is well scaled in Float32.
    as_poles(a) = reshape(a,nx,ny,np)
    dc = (ca=upload(dc_host.ca), cb=upload(dc_host.cb),
          c1=upload(as_poles(dc_host.c1)), c2=upload(as_poles(dc_host.c2) ./ eps0),
          cp=upload(as_poles(dc_host.cp) .* eps0))
    grid = (nx=nx, ny=ny, p=config.cpml.npml, si=config.source.ix, sj=config.source.iy,
            idx=T(inv(config.dx)), idy=T(inv(config.dy)), eps_over_dt=T(eps0/config.dt),
            hdx=T(config.dt/(mu0*config.dx)), hdy=T(config.dt/(mu0*config.dy)))
    first_host, next_host = zeros(Int32,nx,ny), zeros(Int32,nrx)
    for r in nrx:-1:1
        i,j = config.rx_ix[r],config.rx_iy[r]
        next_host[r] = first_host[i,j]
        first_host[i,j] = r
    end
    first_rx = _upload(backend,Int32,first_host)
    next_rx = _upload(backend,Int32,next_host)
    slots = differentiate ? _upload(backend,Int32,_build_idx_map(mask)) :
                            KA.zeros(backend,Int32,0,0)
    z(dims...) = KA.zeros(backend,T,dims...)
    E, Hx, Hy, P = z(nx,ny), z(nx,ny), z(nx,ny), z(nx,ny,np)
    xpsi() = z(2grid.p,ny)
    ypsi() = z(nx,2grid.p)
    psiex, psiey, psihx, psihy = xpsi(), ypsi(), xpsi(), ypsi()
    rec = z(nt,nrx)
    tape = z(nc, differentiate ? nt+1 : 0)
    hk! = _device_h!(backend,(32,4))
    ek! = _device_e!(backend,(32,4))
    for n in eachindex(src)
        hk!(E,Hx,Hy,psihx,psihy,hx,hy,grid; ndrange=(nx,ny))
        ek!(E,Hx,Hy,P,psiex,psiey,ex,ey,dc,grid,T(src[n]/(config.dx*config.dy)),
            first_rx,next_rx,rec,slots,tape,n; ndrange=(nx-2,ny-2))
    end
    KA.synchronize(backend)
    traces = Float64.(Array(rec))
    differentiate || return traces
    residual = traces .- obs
    r_device = upload(residual)
    ge, gs = z(nc), z(nc)
    # The reverse state starts at zero. Reuse the fields and strip buffers.
    for field in (E,Hx,Hy,P,psiex,psiey,psihx,psihy)
        fill!(field,zero(T))
    end
    wx, wy, qx, qy = z(nx,ny), z(nx,ny), z(nx,ny), z(nx,ny)
    ebar! = _device_e_bar!(backend,(32,4))
    hbar! = _device_h_bar!(backend,(32,4))
    for n in nt:-1:1
        ebar!(E,P,psiex,psiey,qx,qy,wx,wy,ex,ey,dc,grid,first_rx,next_rx,
              r_device,slots,tape,ge,gs,n; ndrange=(nx-2,ny-2))
        hbar!(Hx,Hy,psihx,psihy,wx,wy,qx,qy,hx,hy,grid; ndrange=(nx,ny))
    end
    KA.synchronize(backend)
    gradient = if kind === :both
        vec(permutedims(hcat(Float64.(Array(ge)), Float64.(Array(gs)))))
    else
        Float64.(Array(kind === :eps_inf ? ge : gs))
    end
    return (misfit=sum(abs2,residual)/2, gradient=gradient, trajectory_bytes=sizeof(T)*length(tape))
end

function _device_coefficients(config, eps_inf, deps, tau, sigma, src)
    _validate_forward_inputs(config,eps_inf,deps,tau,sigma,src)
    return _forward_coefficients(config,eps_inf,deps,tau,sigma)
end

function _device_coefficients(config, eps_inf, medium::MultiPoleDebyeMedium, sigma, src)
    _validate_forward_inputs(config,eps_inf,view(medium.deps,:,:,1),view(medium.tau,:,:,1),sigma,src)
    _validate_material_cfl(config, minimum(@view eps_inf[2:end-1,2:end-1]))
    return init_multipole_coeffs(eps_inf,medium,sigma,config.dt,config.nx,config.ny)
end

"""
    run_forward!(backend, config, eps_inf, deps, tau, sigma, waveform; precision=Float64)
    run_forward_multipole!(backend, config, eps_inf, medium, sigma, waveform; precision=Float64)

Run spatially parallel Yee updates on a KernelAbstractions backend. Fields and
compact CPML strips stay on the device throughout the shot. Supply host material
maps and obtain an `nt × nreceiver` Float64 matrix. Choose Float32 explicitly on
devices without double precision.
"""
function run_forward!(backend::KA.Backend, config::FDTDConfig, eps_inf, deps, tau, sigma,
                      src; precision::Type=Float64)
    dc = _device_coefficients(config,eps_inf,deps,tau,sigma,src)
    return _device_trace(backend,config,dc,src,nothing,nothing,:eps_inf,precision)
end

function run_forward_multipole!(backend::KA.Backend, config::FDTDConfig, eps_inf,
                                medium::MultiPoleDebyeMedium, sigma, src; precision::Type=Float64)
    dc = _device_coefficients(config,eps_inf,medium,sigma,src)
    return _device_trace(backend,config,dc,src,nothing,nothing,:eps_inf,precision)
end

"""
    device_gradient(backend, x, config, observed, waveform, eps_bg, deps, tau, sigma_bg, mask, kind; precision=Float64)
    device_gradient(backend, x, config, observed, waveform, eps_bg, medium, sigma_bg, mask, kind; precision=Float64)

Compute the data misfit and matched discrete adjoint for `:eps_inf`, `:sigma` or
interleaved `:both`. The retained trajectory contains only selected electric
nodes. The return value reports this array's payload in bytes.
"""
function device_gradient(backend::KA.Backend, x, config, obs, src, eps_bg, deps,
                         tau, sigma_bg, mask, kind::Symbol; precision::Type=Float64)
    _validate_objective_inputs(x,config,obs,src,eps_bg,deps,tau,sigma_bg,mask,kind)
    ei, sg = _unpack_material_maps(x,eps_bg,sigma_bg,mask,kind)
    dc = _device_coefficients(config,ei,deps,tau,sg,src)
    return _device_trace(backend,config,dc,src,mask,obs,kind,precision)
end

function device_gradient(backend::KA.Backend, x, config, obs, src, eps_bg,
                         medium::MultiPoleDebyeMedium, sigma_bg, mask, kind::Symbol;
                         precision::Type=Float64)
    _validate_objective_inputs(x,config,obs,src,eps_bg,view(medium.deps,:,:,1),
                               view(medium.tau,:,:,1),sigma_bg,mask,kind)
    ei, sg = _unpack_material_maps(x,eps_bg,sigma_bg,mask,kind)
    dc = _device_coefficients(config,ei,medium,sg,src)
    return _device_trace(backend,config,dc,src,mask,obs,kind,precision)
end
