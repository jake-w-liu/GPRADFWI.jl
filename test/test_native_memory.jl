using Test, GPRADFWI

@testset "AD memory primitives follow native element offsets" begin
    G = GPRADFWI
    receivers = [typemax(Int), -7, 0, typemin(Int)]
    field = [2.5, -3.0, 19.25, 11.25]
    GC.@preserve receivers field begin
        indices = G._parts(receivers)
        samples = G._parts(field)
        for i in eachindex(receivers)
            @test G._ldci(indices..., i - 1) == receivers[i]
            @test G._ld(samples..., i - 1) == field[i]
            @test G._ldc(samples..., i - 1) == field[i]
        end
        G._st(samples..., 2, -0.75)
        @test field == [2.5, -3.0, -0.75, 11.25]
    end
end

struct Float32OnlyYeeBackend <: GPRADFWI.KA.Backend end
GPRADFWI.KA.supports_float64(::Float32OnlyYeeBackend) = false

@testset "Native 3D field allocation and portable precision checks" begin
    # Each Float32 field occupies 1 MiB, enough to exercise accelerator-backed
    # fills if a native CPU allocation accidentally enters the portable backend.
    grid = YeeGrid3D(64,64,64;spacing=.02)
    model = DebyeModel3D(2.0,0.0)
    point = YeePoint3D(32,32,32,:Ez)
    wave = [1e-6]
    expected = -grid.dt*only(wave)/(2eps0*prod(grid.spacing))
    field = only(forward3d(grid,model,point,[point],wave;precision=Float32))
    @test field isa Float32
    @test field ≈ expected rtol=4eps(Float32)
    @test_throws ArgumentError forward3d(grid,model,point,[point],wave;
                                        backend=Float32OnlyYeeBackend(),precision=Float64)
end

@testset "Native forward and hand adjoint at a collocated receiver" begin
    c = create_config(nx=7, ny=7, dx=0.01, fc=4e8, npml=0, src_ix=4, src_iy=4,
                      rx_ix_list=[4], rx_iy=4, nt=1)
    e, d, t, s = (fill(v, c.nx, c.ny) for v in (4.0, 1.0, 1e-10, 0.003))
    wave, observations = [1e-5], zeros(1,1)
    mask = falses(c.nx, c.ny)
    mask[4,4] = true

    # On the first step the curl and old polarization vanish. The source
    # alone drives E, and only the dielectric term varies with eps_inf.
    denominator = eps0 * (4 + c.dt/(1e-10 + c.dt/2)) + 0.003*c.dt/2
    expected_field = only(wave)*c.dt / (c.dx*c.dy*denominator)
    expected_slope = -expected_field^2 * eps0/denominator
    @test only(run_forward!(c,e,d,t,s,wave)) ≈ expected_field rtol=4eps()

    args = (c, observations, wave, e, d, t, s, mask, :eps_inf)
    gradient = only(hand_adjoint_gradient([4.0], args...))
    @test gradient ≈ expected_slope rtol=16eps()
    h = 1e-4
    central = (forward_misfit([4+h], args...) - forward_misfit([4-h], args...))/(2h)
    @test gradient ≈ central rtol=3e-9 # second-order error in h/4

    if Sys.iswindows() && Sys.ARCH === :i686 && VERSION == v"1.13.5" &&
       pkgversion(GPRADFWI.Enzyme) == v"0.13.221" &&
       pkgversion(GPRADFWI.Enzyme.API.Enzyme_jll) == v"0.0.310+0"
        # Both calls used to enter an incompatible LLVM backend on this build.
        @test_throws ArgumentError ad_gradient(x -> sum(abs2,x),[3.0])
        @test_throws ArgumentError checkpointed_gradient([4.0],args...;block_size=1)
    else
        @test ad_gradient(x -> sum(abs2,x),[3.0]) == [6.0]
        @test only(checkpointed_gradient([4.0],args...;block_size=1).gradient) ≈ expected_slope rtol=16eps()
    end
end
