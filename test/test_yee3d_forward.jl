module Yee3DForwardTests
using GPRADFWI, KernelAbstractions, LinearAlgebra, Test

@testset "Physical 3D grid, point and constitutive limits" begin
    g = YeeGrid3D(8,9,10;spacing=(.009,.012,.017),npml=(2,0,3))
    @test size(g)==(8,9,10)
    @test g.dt ≈ .95sqrt(eps0*mu0)/sqrt(sum(inv(h)^2 for h in g.spacing)) rtol=5eps()
    @test_throws ArgumentError YeeGrid3D(3,3,2;spacing=.01)
    @test_throws ArgumentError YeeGrid3D(7,8,9;spacing=.01,npml=(4,0,1))
    @test_throws ArgumentError YeeGrid3D(7,8,9;spacing=(.01,0.,.02))
    @test_throws ArgumentError YeePoint3D(1,2,3,:Hx2)
    @test_throws DimensionMismatch DebyeModel3D(1.,0.;strengths=(1.,2.),relaxation_times=(1.,))
    @test_throws DomainError DebyeModel3D(1.,0.;strengths=(-1.,),relaxation_times=(1.,))
    src = YeePoint3D(3,4,5,:Ez)
    @test_throws DimensionMismatch forward3d(g,DebyeModel3D(ones(7,9,10),0.),src,[src],[1.])
    @test_throws DomainError forward3d(g,DebyeModel3D(.5,0.),src,[src],[1.])
    @test_throws ArgumentError forward3d(g,DebyeModel3D(2.,0.),YeePoint3D(1,4,5,:Ez),[src],[1.])
    @test_throws ArgumentError forward3d(g,DebyeModel3D(2.,0.),src,[YeePoint3D(3,4,10,:Ez)],[1.])
    @test_throws ArgumentError forward3d(g,DebyeModel3D(2.,0.),src,[src],[NaN])

    for ratio in (1e-18,1e-9,1e-4,.9,2.,50.,1e12)
        # Independent high-precision integrals of the two piecewise-linear
        # basis functions against the exponential relaxation Green function.
        r = BigFloat(ratio)
        a = exp(-r)
        delta = 1-a
        expected = Float64.((a,delta,delta/r-a,1-delta/r))
        found = GPRADFWI._yee3_relaxation(ratio,1.)
        @test all(x -> isapprox(x[1],x[2];rtol=4e-13,atol=0),zip(found,expected))
        @test all(>=(0),found)
    end

    # The pole difference is below Float32's subnormal range, but its
    # normalized Ampere coefficient is representable in the same precision.
    tiny = YeeGrid3D(3,3,3;spacing=1.,dt=1e-41)
    m = DebyeModel3D(1e-28,0.;strengths=1e-14,relaxation_times=1e7)
    coeff = GPRADFWI._yee3_coefficients(tiny,m,Float32)
    @test coeff.cp[1] ≈ 1e-20 rtol=eps(Float32)
end

@testset "Uniform scalar and independent voxel material storage" begin
    for p in (0,2), count in (0,1,3,9)
        g = YeeGrid3D(8,9,10;spacing=(.01,.012,.013),npml=p)
        ds = ntuple(i -> .5/i,count)
        times = ntuple(i -> i==2 ? 0. : .4e-9/i,count)
        scalar = DebyeModel3D(3.4,.007;strengths=ds,relaxation_times=times)
        voxel = DebyeModel3D(fill(3.4,size(g)),.007;strengths=ds,relaxation_times=times)
        src = YeePoint3D(3,4,5,:Ex)
        rx = [src,YeePoint3D(4,5,5,:Hy),YeePoint3D(4,4,6,:Ey)]
        wave = [2e-7*sin(t) for t in 1:22]
        for T in (Float32,Float64)
            dense = forward3d(g,voxel,src,rx,wave;precision=T)
            host = forward3d(g,scalar,src,rx,wave;precision=T)
            ka = forward3d(g,scalar,src,rx,wave;precision=T,backend=KernelAbstractions.CPU())
            @test host == dense
            @test ka == host
        end
    end
end

function test_yee3d_gather_backend(backend)
    @testset "Layered voxel parameters and coincident six-component receivers" begin
        g=YeeGrid3D(11,9,12;spacing=(.012,.009,.015),npml=(1,2,0))
        dims=size(g)
        region(i,j,k)=i+2j+k÷3 > 15
        e=[region(i,j,k) ? 3.1 : nextfloat(3.1) for i in 1:g.nx,j in 1:g.ny,k in 1:g.nz]
        de=[region(i,j,k) ? 1.1 : 0.7 for i in 1:g.nx,j in 1:g.ny,k in 1:g.nz]
        m=DebyeModel3D(e,.004;strengths=de,relaxation_times=2.5e-10)
        prepared=GPRADFWI._yee3_prepare(g,m,nothing,Float64;compact=true)
        @test eltype(prepared.dc.id)===UInt8
        @test length(prepared.dc.ca)==2
        @test size(prepared.dc.id)==dims
        # More than 255 distinct sets use the original dense voxel path.
        continuum=reshape(3 .+ collect(1:prod(dims))./1e5,dims)
        dense=GPRADFWI._yee3_prepare(g,DebyeModel3D(continuum,0.),nothing,Float64;compact=true)
        @test size(dense.dc.ca)==dims
        @test !hasproperty(dense.dc,:id)

        source=YeePoint3D(6,4,5,:Ey)
        wave=1e-7.*[sin(.43t)*exp(-.15t) for t in 1:20]
        c=(:Ex,:Ey,:Ez,:Hx,:Hy,:Hz)
        crowded=[YeePoint3D(i,j,k,u) for k in 2:g.nz-1 for i in 2:g.nx-1 for j in 2:g.ny-1 for u in c]
        append!(crowded,[source,crowded[11],source,crowded[end-9]])
        isolated=[crowded[9],source,crowded[11],source]
        # The extra instantaneous zero strengths force dense independent
        # coefficient arrays while preserving the physical material exactly.
        dm=DebyeModel3D(e,.004;strengths=(de,ntuple(_->0.,8)...),
                        relaxation_times=(2.5e-10,ntuple(_->0.,8)...))
        for T in (Float32,Float64), rx in (isolated,crowded)
            T===Float64 && !KernelAbstractions.supports_float64(backend) && continue
            ref=forward3d(g,dm,source,rx,wave;precision=T)
            actual=forward3d(g,m,source,rx,wave;backend,precision=T)
            @test actual ≈ ref rtol=50eps(T)
            first,repeat=rx===isolated ? (2,4) : (length(rx)-3,length(rx)-1)
            @test actual[:,first]==actual[:,repeat]
        end
    end
end

test_yee3d_gather_backend(KernelAbstractions.CPU())

@testset "One electric dipole on each axis drives the two transverse magnetic fields" begin
    h = (.01,.013,.016)
    g = YeeGrid3D(9,10,11;spacing=h,npml=0)
    m = DebyeModel3D(2.6,.003;strengths=(1.8,.7),relaxation_times=(.12e-9,0.))
    J = 2.7e-7
    for u in 1:3
        a,b = mod1(u+1,3),mod1(u+2,3)
        E,H = (:Ex,:Ey,:Ez),(:Hx,:Hy,:Hz)
        pos = CartesianIndex(4,5,6)
        minus(axis) = pos - CartesianIndex(ntuple(k->Int(k==axis),3))
        at(p,c) = YeePoint3D(Tuple(p)...,c)
        src = at(pos,E[u])
        rx = [src,at(pos,H[u]),at(pos,H[a]),at(minus(b),H[a]),
              at(pos,H[b]),at(minus(a),H[b]),src]
        data = forward3d(g,m,src,rx,[J,0.])
        r = BigFloat(g.dt)/BigFloat(.12e-9)
        retention = exp(-r)
        v = (1-retention)/r
        wo,wn = Float64(v-retention),Float64(1-v)
        D = 3.3 + 1.8wn + .003g.dt/(2eps0)
        cb,ca = g.dt/(eps0*D),(3.3-1.8wo-.003g.dt/(2eps0))/D
        E1 = -cb*J/prod(h)
        Hpositive = g.dt/mu0 * E1
        curl = -2Hpositive*(inv(h[a])^2+inv(h[b])^2)
        E2 = ca*E1+cb*curl+Float64(1-retention)*1.8wn*E1/D
        @test data[1,1] ≈ E1 rtol=8eps()
        @test all(iszero,data[1,2:6])
        @test data[2,:] ≈ [E2,0,Hpositive/h[b],-Hpositive/h[b],-Hpositive/h[a],Hpositive/h[a],E2] rtol=12eps()
        @test data[:,1]==data[:,7]
    end
end

@testset "Instantaneous susceptibility, PEC edges and ragged survey restart" begin
    g = YeeGrid3D(13,12,14;spacing=(.01,.012,.013),npml=(1,2,3))
    props = [2.3+.2sin(i/3)+.15cos(k/5) for i in 1:g.nx,j in 1:g.ny,k in 1:g.nz]
    m = DebyeModel3D(props,.002;strengths=(.7,1.3,.25),relaxation_times=(0.,.2e-9,0.))
    equivalent = DebyeModel3D(props .+ .95,.002;strengths=1.3,relaxation_times=.2e-9)
    s1,s2 = YeePoint3D(4,5,5,:Ex),YeePoint3D(7,6,6,:Ey)
    rx1 = [s1,s2,YeePoint3D(4,5,6,:Hz),s1,YeePoint3D(1,4,7,:Ey)]
    rx2 = [YeePoint3D(5,6,4,:Ez),s2,YeePoint3D(7,6,6,:Hx)]
    w = 2e-7.*[sin(.3n)*exp(-.08n) for n in 1:32]
    waveforms = (w,-w[1:11],w)
    sources,receivers = (s1,s2,s1),(rx1,rx2,rx1)
    cpu = forward3d_survey(g,m,sources,receivers,waveforms)
    ka = forward3d_survey(g,m,sources,receivers,waveforms;backend=KernelAbstractions.CPU())
    for k in 1:3
        repeated = forward3d(g,equivalent,sources[k],receivers[k],waveforms[k])
        @test cpu[k] ≈ repeated rtol=4e-14
        @test ka[k] ≈ cpu[k] rtol=4e-14
    end
    @test cpu[1]==cpu[3]
    @test all(iszero,cpu[1][:,5])
    @test length(waveforms[2])==size(cpu[2],1)==11
    @test eltype(forward3d(g,m,s1,rx1,w;precision=Float32))===Float32
    @test forward3d(g,m,s1,rx1,w;precision=Float32) ≈ cpu[1] rtol=5e-6

    initial = (E=ntuple(_->ones(size(g)),3),H=ntuple(_->zeros(size(g)),3))
    before = deepcopy(initial)
    total = forward3d_survey(g,m,[s1,s1],[rx1,rx1],[zero(w),zero(w)];initial_fields=initial)
    @test initial==before
    @test total[1]==total[2]
    @test !iszero(norm(total[1][:,1]))
    @test all(iszero,total[1][:,5])
end

# Dense auxiliary fields and the Levi-Civita symbol give an independent
# reference for the compact six-face CPML and the two staggered vector curls.
function dense_curl!(out,input,memory,g,magnetic)
    dims = size(g)
    for I in CartesianIndices(dims), u in 1:3
        active = magnetic ? all(a->a==u || I[a]<dims[a],1:3) :
                 (I[u]<dims[u] && all(a->a==u || 1<I[a]<dims[a],1:3))
        active || continue
        result = 0.0
        for axis in 1:3, field in 1:3
            sign = (u-axis)*(axis-field)*(field-u)÷2
            iszero(sign) && continue
            step = CartesianIndex(ntuple(a -> Int(a==axis),3))
            link = magnetic ? input[field][I+step]-input[field][I] :
                              input[field][I]-input[field][I-step]
            x = I[axis]-1 + (magnetic ? .5 : 0.)
            thickness = g.npml[axis]
            depth = thickness-min(x,dims[axis]-1-x)
            kappa,psi = 1.0,0.0
            if depth>0
                d=depth/thickness
                smax=-(g.order+1)*log(g.reflection)/(2eta0*thickness*g.spacing[axis])
                sigma=smax*d^g.order
                kappa=1+(g.kappa_max-1)*d^g.order
                alpha=g.alpha_max*(1-d)
                decay=exp(-g.dt*(sigma/kappa+alpha)/eps0)
                coupling=(1-decay)*sigma/(kappa*(sigma+kappa*alpha))
                psi=decay*memory[u,axis,I] - coupling*link
                memory[u,axis,I]=psi
            end
            result += sign*(link/kappa+psi)/g.spacing[axis]
        end
        out[u][I]=result
    end
    return nothing
end

@testset "Full curl and compact CPML versus dense unsplit convolutions" begin
    g = YeeGrid3D(8,9,10;spacing=(.009,.013,.014),npml=(2,3,1),alpha_max=.025)
    n = size(g)
    e = ntuple(u->[.1sin(.6i+.8j+.2k+u) for i in 1:n[1], j in 1:n[2], k in 1:n[3]],3)
    h = ntuple(u->[.0003cos(.2i-.3j+.4k+u) for i in 1:n[1], j in 1:n[2], k in 1:n[3]],3)
    ei = [3+.1sin(.2i-.3j+.5k) for i in 1:n[1],j in 1:n[2],k in 1:n[3]]
    sigma = [0.001abs(sin(.2i+.3j-.1k)) for i in 1:n[1],j in 1:n[2],k in 1:n[3]]
    m = DebyeModel3D(ei,sigma)
    src = YeePoint3D(3,5,6,:Ey)
    rx = YeePoint3D[]
    for I in CartesianIndices(n), u in 1:3
        if I[u]<n[u]
            push!(rx,YeePoint3D(Tuple(I)...,(:Ex,:Ey,:Ez)[u]))
        end
        if all(a->a==u || I[a]<n[a],1:3)
            push!(rx,YeePoint3D(Tuple(I)...,(:Hx,:Hy,:Hz)[u]))
        end
        I[u]<n[u] && all(a->a==u || 1<I[a]<n[a],1:3) || (e[u][I]=0)
        all(a->a==u || I[a]<n[a],1:3) || (h[u][I]=0)
    end
    wave = [1e-7,-.4e-7,.08e-7,0.,0.,0.]
    field = forward3d(g,m,src,rx,wave;initial_fields=(E=e,H=h))
    psiH,psiE = (zeros(3,3,n...) for _ in 1:2)
    curl = ntuple(_->zeros(n),3)
    electric = findall(r->r.component in (:Ex,:Ey,:Ez),rx)
    magnetic = setdiff(eachindex(rx),electric)
    for t in eachindex(wave)
        dense_curl!(curl,e,psiH,g,true)
        for u in 1:3
            h[u] .-= (g.dt/mu0) .* curl[u]
            fill!(curl[u],0)
        end
        dense_curl!(curl,h,psiE,g,false)
        curl[2][src.ix,src.iy,src.iz] -= wave[t]/prod(g.spacing)
        for I in CartesianIndices(n),u in 1:3
            D = eps0*ei[I]+g.dt*sigma[I]/2
            e[u][I] = ((eps0*ei[I]-g.dt*sigma[I]/2)*e[u][I]+g.dt*curl[u][I])/D
            curl[u][I]=0.
        end
        function sample(p)
            names = (:Ex,:Ey,:Ez,:Hx,:Hy,:Hz)
            component = findfirst(==(p.component),names)
            return (component<=3 ? e[component] : h[component-3])[p.ix,p.iy,p.iz]
        end
        oracle = sample.(rx)
        @test field[t,electric] ≈ oracle[electric] rtol=2e-14
        @test field[t,magnetic] ≈ oracle[magnetic] rtol=2e-14
    end
end
end
