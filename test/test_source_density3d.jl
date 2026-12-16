using GPRADFWI, Test

@testset "Tiny 3D source with a non-binary receiver datum" begin
    p = YeePoint3D(2,2,2,:Ey)
    h, w = 1e100, 1e-30
    grid = YeeGrid3D(4,4,4; spacing=h)
    model = DebyeModel3D(2.,0.)
    mask = falses(size(grid))
    mask[2,2,2] = true
    obs = fill(1//3,1,1)
    result = ad_gradient3d(grid,model,p,[p],[w],obs;mask)
    # First step, initially at rest. Use the exact observation and form the
    # source density in high precision. Allow rounding in the scaled pullback.
    E = -BigFloat(grid.dt)*w/(2*BigFloat(eps0)*BigFloat(h)^3)
    residual = E - 1//3
    ge = -residual*E/2
    @test result.misfit ≈ Float64(residual^2/2) rtol=4eps()
    @test only(result.gradient.eps_inf) ≈ Float64(ge) rtol=64eps()
    @test only(result.gradient.sigma) ≈ Float64(ge*grid.dt/(2*BigFloat(eps0))) rtol=64eps()
end

@testset "A weak tail uses the warmed 3D sweep" begin
    function current(nt)
        t = collect(0:nt-1)
        wave = 1e-6 .* exp.(-((t .- 15) ./ 5) .^ 2) .* cos.(0.4 .* (t .- 15))
        return GPRADFWI._yee3_density(wave,.01^3,Float64)
    end
    @test typeof(current(20)) === typeof(current(300))
end

@testset "Normal 3D fields from a tiny source density" begin
    p = YeePoint3D(2,2,2,:Ey)
    model = DebyeModel3D(2.,0.)
    mask = falses(4,4,4)
    mask[2,2,2] = true
    for (T,h,w) in ((Float32,1e7,1e-25),(Float32,1e7,1e-19),
                    (Float64,1e100,1e-30),(Float64,1e100,1e-15))
        grid = YeeGrid3D(4,4,4;spacing=h)
        # No curl, polarization or previous field on the first step.
        E = -BigFloat(grid.dt)*w/(2*BigFloat(eps0)*BigFloat(h)^3)
        @test abs(T(E)) >= floatmin(T)
        for backend in (nothing,GPRADFWI.KA.CPU())
            records = forward3d_survey(grid,model,[p,p,p],[[p],[p],[p]],
                [[w,1.],[0.,-w],[1.]];backend,precision=T)
            @test records[1][1] ≈ T(E) rtol=8eps(T)
            @test records[2][2] ≈ T(-E) rtol=8eps(T)
            @test records[3][1] ≈ T(E/w) rtol=8eps(T)
        end
        if T === Float64
            for method in (gradient3d,ad_gradient3d)
                g = method(grid,model,p,[p],[w],ones(1,1);mask).gradient
                ge = -(E-1)*E/2
                @test only(g.eps_inf) ≈ Float64(ge) rtol=64eps()
                @test only(g.sigma) ≈ Float64(ge*grid.dt/(2*BigFloat(eps0))) rtol=64eps()
            end
        end
    end
end

@testset "Tiny 3D densities preserve the coefficient pullback" begin
    p = YeePoint3D(2,2,2,:Ey)
    model = DebyeModel3D(2.,0.)
    mask = falses(4,4,4)
    mask[2,2,2] = true
    h = 1e100
    grid = YeeGrid3D(4,4,4;spacing=h)
    for (w,datum) in ((1e-100,1.),(1e-45,1e-40),(1e-65,1e-10),(1e-100,1e140))
        E = -BigFloat(grid.dt)*w/(2*BigFloat(eps0)*BigFloat(h)^3)
        ge = -(E-datum)*E/2
        g = ad_gradient3d(grid,model,p,[p],[w],fill(datum,1,1);mask).gradient
        @test only(g.eps_inf) ≈ Float64(ge) rtol=64eps()
        @test only(g.sigma) ≈ Float64(ge*grid.dt/(2*BigFloat(eps0))) rtol=64eps()
    end
end

@testset "A later matched pulse must not erase an earlier 3D gradient" begin
    p = YeePoint3D(2,2,2,:Ey)
    grid = YeeGrid3D(4,4,4; spacing=1e100)
    model = DebyeModel3D(2.,0.)
    mask = falses(size(grid))
    mask[2,2,2] = true
    for (w,datum) in ((1e-30, 1.), (1e-30, 1e-40), (1e-5, 1e-40))
        wave = [w,1e200]
        obs = forward3d(grid,model,p,[p],wave)
        obs[1] = datum
        # The second residual vanishes. Differentiate the first field
        # in high precision before rounding the physical gradients.
        E = -BigFloat(grid.dt)*w/(2*BigFloat(eps0)*BigFloat(grid.spacing[1])^3)
        ge = -(E-datum)*E/2
        gs = ge*grid.dt/(2*BigFloat(eps0))
        for method in (gradient3d,ad_gradient3d)
            g = method(grid,model,p,[p],wave,obs;mask).gradient
            # Allow rounding through the scaled drive and material pullback.
            @test only(g.eps_inf) ≈ Float64(ge) rtol=64eps()
            @test only(g.sigma) ≈ Float64(gs) rtol=64eps()
        end
    end
end

@testset "An underflowed split factor cannot signal an ordinary current" begin
    p = YeePoint3D(2,2,2,:Ey)
    grid = YeeGrid3D(4,4,4; spacing=0x1p80)
    model = DebyeModel3D(2.,0.)
    for sign in (-1,1)
        w = sign*0x1.8p-64
        E = -BigFloat(grid.dt)*w/(2*BigFloat(eps0)*BigFloat(grid.spacing[1])^3)
        @test iszero(Float32(E))
        for backend in (nothing,GPRADFWI.KA.CPU())
            trace = forward3d(grid,model,p,[p],[w];backend,precision=Float32)
            @test only(trace) == Float32(E)
        end
    end
end
