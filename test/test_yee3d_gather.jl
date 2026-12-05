using GPRADFWI, KernelAbstractions, Test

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
