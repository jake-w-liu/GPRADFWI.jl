using Test, GPRADFWI

@testset "A subnormal material coefficient can drive a normal field" begin
    # At the first step the only contribution is -cb * J. Round cb to the
    # field precision before multiplication, including the subnormal case.
    p = YeePoint3D(2,2,2,:Ez)
    for n in (4,24)
        g = YeeGrid3D(n,n,n; spacing=1.,dt=1e-35)
        m = DebyeModel3D(1e15,0.)
        cb = Float32(g.dt / (eps0 * 1e15))
        @test issubnormal(cb)
        expected = -cb * Float32(1e38)
        @test abs(expected) > 0.1
        prior = get_zero_subnormals()
        @test only(forward3d(g,m,p,[p],[1e38];precision=Float32)) ≈ expected rtol=2eps(Float32)
        @test get_zero_subnormals() == prior
    end
end

@testset "A finite weighted residual with a wide observation" begin
    # With zero drive the data term is w*y^2/2, independent of the material.
    p = YeePoint3D(2,2,2,:Ez)
    g = YeeGrid3D(4,4,4; spacing=1.)
    m = DebyeModel3D(4.,0.)
    mask = falses(size(g))
    mask[2,2,2] = true
    for value in (big(1) << 1024, (big(1) << 1024)//1, big(2.0)^1024)
        y = GPRADFWI._R3WideSample(value)
        @test GPRADFWI._r3_scaled_residual(0.,y,-515) == -0x1p509
    end
    for gradient_backend in (:adjoint, :enzyme)
        fit = run_fwi3d(g,m,[p],[p],[[0.]],[fill(big(2.0)^1024,1,1)],mask;
                        shot_weights=[0x1p-1030],max_iter=0,verbose=false,gradient_backend)
        @test only(fit.loss_history) == 0x1p1017
        @test iszero(only(fit.grad_norm_history))
    end
end
