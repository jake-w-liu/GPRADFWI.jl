using Test, GPRADFWI

@testset "The voxel volume is independent of a tiny or large face area" begin
    p = YeePoint3D(2,2,2,:Ez)
    m = DebyeModel3D(4.,0.)
    mask = falses(4,4,4)
    mask[2,2,2] = true
    # The xy product rounds to zero, infinity or a subnormal with lost bits.
    # The full volume and the first electric field are normal in all cases.
    for (x,y,z,w) in ((0x1p-560,0x1p-560,0x1p600,1.), (0x1p550,0x1p550,0x1p-575,0x1p1010),
                      (0x1p-530,1.03125*0x1p-540,0x1p570,1.)), h in ((x,y,z),(x,z,y))
        g = YeeGrid3D(4,4,4;spacing=h)
        field = -big(g.dt)*w/(4big(eps0)*prod(big.(h)))
        @test only(forward3d(g,m,p,[p],[w])) ≈ Float64(field) rtol=8eps()
        for method in (gradient3d,ad_gradient3d)
            shot = method(g,m,p,[p],[w],zeros(1,1);mask)
            # Only rounding in the first Ampere update and its pullback.
            @test shot.misfit ≈ Float64(field^2/2) rtol=16eps()
            @test only(shot.gradient.eps_inf) ≈ Float64(-field^2/4) rtol=32eps()
        end
    end
end

@testset "A small CPML conductivity cancels in the gain" begin
    # At half depth and unit kappa, alpha=0 gives c=expm1(-sigma*dt/eps0).
    # The numerator of the unsimplified ratio is subnormal or rounds to zero.
    for spacing in ((0x1p335,0x1p-370,1.),(0x1p510,0x1p-400,1.))
        g = YeeGrid3D(4,4,4;spacing,npml=1,kappa_max=1.)
        peak = -(g.order+1)*log(big(g.reflection))/(2big(eta0)*spacing[1])
        expected = Float64(expm1(-peak*big(.5)^g.order*g.dt/big(eps0)))
        @test abs(expected) > floatmin()
        profile = GPRADFWI._yee3_axis_profile(g,1,true,Float64)
        @test profile.c[1] ≈ expected rtol=8eps()
        @test profile.c[g.nx-1] == profile.c[1]
    end
end

@testset "Finite weighted 3D gradients at both ends of the source range" begin
    g = YeeGrid3D(4,4,4;spacing=1.,dt=4eps0)
    p = YeePoint3D(2,2,2,:Ez)
    m = DebyeModel3D(4.,0.)
    mask = falses(size(g))
    mask[2,2,2] = true
    # E=-a. Differentiating the physical weighted loss gives (-L/2,-L).
    for (a,w) in ((0x1p-900,0x1p1000),(0x1p800,0x1p-1000),(0x1p-1021,0x1p1023),
                  (0x1p1010,0x1p-1000),(1.,1.))
        loss = Float64(big(a)^2*w/2)
        # The objective rounds the weighted norm before squaring it. Only
        # the odd binary exponent introduces a rounded factor of sqrt(2).
        expected_loss = if w == 0x1p1023
            rounded_norm = Float64(big(a)*sqrt(big(w)))
            Float64(big(rounded_norm)^2/2)
        else
            loss
        end
        for (gradient_backend,keep_forward_bytes) in ((:adjoint,0),(:adjoint,10000),(:enzyme,0))
            fit = run_fwi3d(g,m,[p],[p],[[a]],[zeros(1,1)],mask;param_type=:material,
                            shot_weights=[w],max_iter=0,verbose=false,gradient_backend,keep_forward_bytes)
            @test only(fit.loss_history) == expected_loss
            @test fit.gradient ≈ [-loss/2,-loss] rtol=8eps()
        end
    end
end

@testset "Inactive Yee anchors have no material update or gradient" begin
    g = YeeGrid3D(4,4,4;spacing=1.,dt=4eps0)
    p = YeePoint3D(2,2,2,:Ez)
    mask = falses(size(g))
    mask[2,2,2] = mask[end,end,end] = true
    for (T,bad) in ((Float32,1e50),(Float64,nextfloat(0.)))
        e = fill(4.,size(g))
        e[end,end,end] = bad
        model = DebyeModel3D(e,0.)
        # The unused coefficient rounds to zero or infinity. Its anchor
        # carries no electric edge, so both material derivatives vanish.
        for backend in (nothing,GPRADFWI.KA.CPU())
            @test only(forward3d(g,model,p,[p],[1.];backend,precision=T)) == -1.
            shot = gradient3d(g,model,p,[p],[1.],zeros(1,1);mask,backend,precision=T)
            @test shot.gradient.eps_inf == [-.25,0.]
            @test shot.gradient.sigma == [-.5,0.]
        end
        if T===Float64
            ad = ad_gradient3d(g,model,p,[p],[1.],zeros(1,1);mask)
            @test ad.gradient.eps_inf ≈ [-.25,0.] rtol=8eps()
            @test ad.gradient.sigma ≈ [-.5,0.] rtol=8eps()
        else
            # An Ex edge on the same table entry still requires a finite
            # positive coefficient, even though the dipole drives Ez.
            model.eps_inf[1,2,2] = bad
            @test_throws ArgumentError forward3d(g,model,p,[p],[1.];precision=T)
        end
    end
end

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
