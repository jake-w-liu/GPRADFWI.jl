module Yee3DForwardTests
using GPRADFWI, KernelAbstractions, LinearAlgebra, Test

@testset "A voxel map keeps its pole count independently of element type" begin
    g = YeeGrid3D(4,4,4;spacing=.01)
    p = YeePoint3D(2,2,2,:Ez)
    a(x) = fill!(Array{Union{Missing,Float64}}(undef,size(g)),x)
    d,t = a(1.6),a(2e-10)
    model(d,t) = DebyeModel3D(3.9,.003;strengths=d,relaxation_times=t)
    trace(m) = forward3d(g,m,p,[p],[2.7e-7,0.,0.])
    one_pole = model(d,t)
    @test length(one_pole.strengths)==1
    @test trace(one_pole)==trace(model(Float64.(d),Float64.(t)))
    stack = model(cat(d,d;dims=4),cat(t,t;dims=4))
    @test length(stack.strengths)==2
    @test trace(stack)==trace(model([1.6,1.6],[2e-10,2e-10]))
    d[1] = missing
    @test one_pole.strengths[1][1]==1.6
    @test_throws ArgumentError model(d,t)
    @test_throws DimensionMismatch model(ones(2,2),ones(2,2))
    @test_throws DimensionMismatch model(ones(1,1,1,1,1),ones(1,1,1,1,1))
end

@testset "Physical 3D grid, point and constitutive limits" begin
    g = YeeGrid3D(8,9,10;spacing=(.009,.012,.017),npml=(2,0,3))
    @test size(g)==(8,9,10)
    @test g.dt ≈ .95sqrt(eps0*mu0)/sqrt(sum(inv(h)^2 for h in g.spacing)) rtol=5eps()
    @test_throws ArgumentError YeeGrid3D(3,3,2;spacing=.01)
    @test_throws ArgumentError YeeGrid3D(7,8,9;spacing=.01,npml=(4,0,1))
    @test_throws ArgumentError YeeGrid3D(7,8,9;spacing=(.01,0.,.02))
    for grading in ((;reflection=big"1e-400"), (;reflection=1-big"1e-55"),
                    (;kappa_max=big"1e400"), (;alpha_max=big"1e400"),
                    (;kappa_max=1-big"1e-55"), (;alpha_max=-big"1e-400"))
        @test_throws ArgumentError YeeGrid3D(5,5,5;spacing=.01,npml=1,grading...)
    end
    graded=YeeGrid3D(5,5,5;spacing=.01,npml=1,reflection=big"1e-9",kappa_max=big"2.5",alpha_max=big"0.03")
    @test (graded.reflection,graded.kappa_max,graded.alpha_max)==(1e-9,2.5,.03)
    @test_throws ArgumentError YeePoint3D(1,2,3,:Hx2)
    @test_throws DimensionMismatch DebyeModel3D(1.,0.;strengths=(1.,2.),relaxation_times=(1.,))
    # A 2D map, or a pole list of 2D maps, is rejected as a dimension error.
    @test_throws DimensionMismatch DebyeModel3D(ones(5,5),0.)
    @test_throws DimensionMismatch DebyeModel3D(1.,0.;strengths=[ones(5,5)],relaxation_times=(1e-9,))
    @test_throws DomainError DebyeModel3D(1.,0.;strengths=(-1.,),relaxation_times=(1.,))
    src = YeePoint3D(3,4,5,:Ez)
    @test_throws DimensionMismatch forward3d(g,DebyeModel3D(ones(7,9,10),0.),src,[src],[1.])
    @test_throws DomainError forward3d(g,DebyeModel3D(.5,0.),src,[src],[1.])
    @test_throws ArgumentError forward3d(g,DebyeModel3D(2.,0.),YeePoint3D(1,4,5,:Ez),[src],[1.])
    @test_throws ArgumentError forward3d(g,DebyeModel3D(2.,0.),src,[YeePoint3D(3,4,10,:Ez)],[1.])
    @test_throws ArgumentError forward3d(g,DebyeModel3D(2.,0.),src,[src],[NaN])
    steep=YeeGrid3D(7,7,7;spacing=.01,npml=2,order=800)
    point=YeePoint3D(3,3,3,:Ex)
    @test all(isfinite,GPRADFWI._yee3_axis_profile(steep,1,true,Float64).c)
    @test iszero(forward3d(steep,DebyeModel3D(1.,0.),point,[point,YeePoint3D(3,2,3,:Hx)],zeros(3)))
    @test_throws DomainError forward3d(YeeGrid3D(7,7,7;spacing=.01),DebyeModel3D(1.,0.),
                                       point,[point],[3e32];precision=Float32)

    # Independent high-precision integrals of the two piecewise-linear basis
    # functions against the exponential relaxation Green function, densely
    # across dt/tau. Both weights are differences of numbers near one for
    # small dt/tau; the old series switch at 1e-3 lost up to 2e-13 just above it.
    for ratio in (1e-18,1e-9,1e-4,9.99e-4,1.02e-3,.9,.999,1.,1.001,2.,50.,1e12,exp10.(range(-6,3;length=721))...)
        r = setprecision(256) do
            big(ratio)
        end
        expected = setprecision(256) do
            a = exp(-r)
            delta = 1-a
            Float64.((a,delta,delta/r-a,1-delta/r))
        end
        found = GPRADFWI._yee3_relaxation(ratio,1.)
        @test all(x -> isapprox(x[1],x[2];rtol=16eps(),atol=0),zip(found,expected))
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

include("test_yee3d_gather.jl")
include("test_yee3d_invariants.jl")

test_yee3d_gather_backend(KernelAbstractions.CPU())
for backend in (nothing,KernelAbstractions.CPU())
    test_yee3d_similarities(backend)
    test_yee3d_energy_balance(backend)
    test_yee3d_shot_isolation(backend)
end

@testset "CFL bound at open normal edges and fixed tangential edges" begin
    dims = (7,6,8)
    spacing = (.01,.013,.019)
    limit = sqrt(eps0*mu0*3.5)/sqrt(sum(h->1/h^2,spacing))
    active = CartesianIndex(1,3,4)  # only the outgoing normal Ex edge is updated
    eps_inf = fill(11.,dims)
    eps_inf[active] = 1.25
    eps_inf[end,end,end] = 1e-9  # no outgoing active edge at this corner
    instant = zeros(dims); instant[active] = 2.25
    material = DebyeModel3D(eps_inf,3.;strengths=(instant,1e4),relaxation_times=(0.,1.))
    src = YeePoint3D(Tuple(active)...,:Ex)
    pulse = [1e-8,-1e-8]
    valid = YeeGrid3D(dims...;spacing,dt=(1-1e-8)*limit)
    unstable = YeeGrid3D(dims...;spacing,dt=(1+1e-8)*limit)
    @test all(isfinite,forward3d(valid,material,src,[src],pulse))
    @test_throws DomainError forward3d(unstable,material,src,[src],pulse)
    material.strengths[1][active] = 0.
    @test_throws DomainError forward3d(valid,material,src,[src],pulse)
end

@testset "Native serial time loop uses shot-sized input and receiver storage" begin
    grid = YeeGrid3D(5,5,5;spacing=.01,npml=(1,0,1))
    model = DebyeModel3D(3.,.004;strengths=(1.,.5),relaxation_times=(grid.dt/800,2grid.dt))
    src = YeePoint3D(2,3,3,:Ez)
    rx = [src]
    storage(w) = @allocated forward3d(grid,model,src,rx,w)
    short,long = zeros(32),zeros(1024)
    storage(short); storage(long)
    extra_bytes = storage(long)-storage(short)
    payload = (length(long)-length(short))*(length(rx)+1)*sizeof(Float64)
    @test extra_bytes <= 2payload + 1024
end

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

@testset "3D host shots restart from caller fields without component-sized temporaries" begin
    # Stay below the threshold for a threaded time step.
    grid = YeeGrid3D(15,13,10;spacing=.01,npml=2)
    model = DebyeModel3D(3.2,.004;strengths=.8,relaxation_times=3grid.dt)
    p = YeePoint3D(2,3,4,:Ey)
    rx = [p,YeePoint3D(1,3,4,:Ey),YeePoint3D(3,4,5,:Hz)]
    initial = (E=ntuple(c->fill(Float64(c),size(grid)),3),
               H=ntuple(c->fill(c/400,size(grid)),3))
    before = deepcopy(initial)
    wave = [1e-6,0.,-1e-6]
    survey(n) = forward3d_survey(grid,model,fill(p,n),fill(rx,n),fill(wave,n);initial_fields=initial)
    first_shot = only(survey(1))
    @test !iszero(first_shot) && iszero(first_shot[:,2])
    @test survey(4) == fill(first_shot,4)
    @test initial == before
    # Three more shots need small recorders and traces, less than one field.
    bytes(n) = @allocated survey(n)
    bytes(1)
    bytes(4)
    @test bytes(4)-bytes(1) < sizeof(initial.E[1])
end

@testset "3D restarts from indexed and permuted host fields" begin
    grid = YeeGrid3D(15,13,10;spacing=.01,npml=2)
    model = DebyeModel3D(3.,.004)
    p = YeePoint3D(3,3,4,:Ez)
    rx = [p,YeePoint3D(2,3,4,:Hy),YeePoint3D(1,3,4,:Ez)]
    a = reshape(collect(1.:prod(size(grid))),size(grid))
    original = copy(a)
    e = view(a,collect(grid.nx:-1:1),:,:)
    h = PermutedDimsArray(permutedims(a./400,(2,1,3)),(2,1,3))
    fields = (E=(e,e,e),H=(h,h,h))
    dense = (E=ntuple(_->copy(e),3),H=ntuple(_->copy(h),3))
    survey(n) = forward3d_survey(grid,model,fill(p,n),fill(rx,n),fill(zeros(2),n);
                                 initial_fields=fields)
    ref = forward3d(grid,model,p,rx,zeros(2);initial_fields=dense)
    @test survey(4) == fill(ref,4)
    @test !iszero(ref) && iszero(ref[:,3])
    @test a == original && h == dense.H[1]
    # Extra shots need small recorders and traces, less than two components.
    bytes(n) = @allocated survey(n)
    bytes(1)
    bytes(4)
    @test bytes(4)-bytes(1) < 2sizeof(a)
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

@testset "The forward solver's plane-by-plane 3D step gives the native step's bits" begin
    # Enzyme differentiates `_yee3_native_step!` (component by component over
    # the grid); the forward solver advances the three components plane by
    # plane with vectorizable tiles. Both must give the same state.
    rng = MersenneTwister(5)
    g = YeeGrid3D(30, 26, 22; spacing=(0.01, 0.012, 0.009), npml=(5, 4, 3))
    layered = fill(4.0, size(g)); layered[:, :, 12:end] .= 6.0
    for (model, point) in ((DebyeModel3D(4 .+ rand(rng, size(g)...), 0.004; strengths=(2.0, 0.5),
                                         relaxation_times=(3e-10, 2e-9)), YeePoint3D(15, 13, 11, :Ey)),
                           (DebyeModel3D(layered, 0.005; strengths=(4.0,), relaxation_times=(3e-10,)),
                            YeePoint3D(15, 13, 6, :Ex)),
                           (DebyeModel3D(4 .+ rand(rng, size(g)...), 0.0), YeePoint3D(3, 3, 3, :Ez)))
        ctx = GPRADFWI._yee3_prepare(g, model, nothing, Float64; compact=true)
        a = GPRADFWI._yee3_state(nothing, ctx.g, length(model.strengths), Float64)
        b = GPRADFWI._yee3_state(nothing, ctx.g, length(model.strengths), Float64)
        src = GPRADFWI._yee3_point(g, point; source=true)
        wave = sin.(0.3 .* (1:60)) .* exp.(-((1:60) .- 20) .^ 2 ./ 50)
        density = GPRADFWI._yee3_density(wave, prod(g.spacing), Float64)
        for n in eachindex(density)
            GPRADFWI._flush_subnormals(() -> GPRADFWI._yee3_native_step!(a, ctx.dc, ctx.dc, ctx.profiles, ctx.g, src, density[n]))
            GPRADFWI._flush_subnormals(() -> GPRADFWI._yee3_fast_step!(b, ctx.dc, ctx.dc, ctx.profiles, ctx.g, src, density[n]))
        end
        same = true
        for f in propertynames(a)
            x, y = getproperty(a, f), getproperty(b, f)
            if x isa AbstractArray
                same &= x == y
            elseif x isa Tuple
                same &= all(((u, v),) -> !(u isa AbstractArray) || u == v, zip(x, y))
            end
        end
        @test same
    end
end
