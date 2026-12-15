using GPRADFWI, Test

@testset "Regularizers accumulate before rounding tiny edge squares" begin
    # Twelve checkerboard edges each contribute 2^-1076, one quarter
    # of the least positive Float64. The disconnected pair can add one
    # normal term. Its position must not hide the twelve tiny terms.
    mask = falses(8,5)
    mask[2:4,2:4] .= true
    mask[6:7,4] .= true
    idx = GPRADFWI._build_idx_map(mask)
    volume = falses(8,5,3)
    volume[:,:,2] .= mask
    grid = YeeGrid3D(8,5,3; spacing=1.)
    edges = GPRADFWI._r3_edges(grid,volume,findall(vec(volume)))
    scaled = [(i,j,(0.5,1)) for (i,j,_) in edges]
    @test length(edges) == 13
    for shift in (0,27), extra in (false,true)
        # At shift 27 both factors of the 3D product are normal.
        weight = ldexp(1.,-2shift)
        delta = ldexp(1.,shift-538)
        jump = extra ? ldexp(1.,shift-511) : 0.
        x = ones(22)
        x[2:2:18] .= delta .* isodd.(1:9)
        x[20],x[22] = 0.,jump
        expected = 3nextfloat(0.) + (extra ? floatmin(Float64) : 0.)
        @test GPRADFWI._weighted_penalty(weight,x,idx,mask;stride=2,param_idx=2) == expected
        for geometry in (edges,reverse(edges),scaled)
            g = zeros(22)
            @test GPRADFWI._r3_penalty!(nothing,x,geometry,weight,2,2) == expected
            @test GPRADFWI._r3_penalty!(g,x,geometry,weight,2,2) == expected
            @test g[10] == 8weight*delta
            @test g[22] == 2weight*jump
            @test all(iszero,g[1:2:end])
        end
    end
end

@testset "2D weighted squares outside the unweighted range" begin
    c = create_config(nx=6,ny=6,dx=.01,fc=400e6,npml=1,nt=1,src_ix=3,src_iy=3,
                      rx_ix_list=[3],rx_iy=3)
    e = fill(2.,6,6); z = zero(e)
    mask = falses(6,6); mask[3:4,3] .= true
    medium = MultiPoleDebyeMedium(zeros(6,6,2),zeros(6,6,2))
    # One edge with no data residual. Evaluate the square and derivative as
    # exact rationals before rounding the physical results to Float64.
    Q = Rational{BigInt}
    for (kind,high,weight) in ((:sigma,1e-180,1e308),(:eps_inf,1e155,1e-300),(:eps_inf,1e308,1e-310))
        eps, sigma = copy(e), copy(z)
        map = kind == :sigma ? sigma : eps
        map[4,3] = high
        delta = Q(high) - Q(map[3,3])
        expected = Float64(Q(weight)*delta^2)
        g = Float64(2Q(weight)*delta)
        for b in (0,4096)
            options = (;lambda=weight,keep_forward_bytes=b,max_iter=0,verbose=false)
            result = run_fwi(c,zeros(1,1),zeros(1),eps,z,z,sigma,mask;param_type=kind,options...)
            @test only(result.loss_history) ≈ expected
            @test only(result.grad_norm_history) ≈ hypot(g,g)
            if kind == :eps_inf
                poles = run_fwi_multipole([c],[zeros(1,1)],[zeros(1)],eps,medium,sigma,mask;
                                          upper_bound=floatmax(Float64),options...)
                @test only(poles.loss_history) ≈ expected
                @test only(poles.grad_norm_history) ≈ hypot(g,g)
            end
        end
    end
    # An unused conductivity damping weight must not change an eps-only line search.
    mask[4,3] = false
    e[3,3] = 1e155
    fit(unused) = run_fwi(c,zeros(1,1),[1e153],e,z,z,z,mask;max_iter=1,verbose=false,
                          lambda_damp_sigma=unused)
    @test fit(1.).loss_history == fit(0.).loss_history
end

@testset "3D weighted edges outside the intermediate range" begin
    Q = Rational{BigInt}
    for (lambda,delta,geometry) in ((1e308,1e-180,1.), (1e-300,1e155,1.),
                                    (1e-310,1e308,1.), (1e-250,1e150,1e-100),
                                    (1e250,1e-180,1e100))
        expected = Float64(Q(lambda)*Q(geometry)*Q(delta)^2)
        derivative = Float64(2Q(lambda)*Q(geometry)*Q(delta))
        grad = zeros(2)
        for output in (nothing,grad)
            value = GPRADFWI._r3_penalty!(output,[0.,delta],[(1,2,geometry)],lambda,1,1)
            # Allow rounding of three normalized products against the exact result.
            @test value ≈ expected rtol=4eps(Float64)
        end
        @test grad ≈ [-derivative,derivative] rtol=4eps(Float64)
    end
    # Zero data leave just one unit edge in the public objective.
    grid = YeeGrid3D(5,5,5;spacing=1.)
    p = YeePoint3D(3,3,3,:Ez)
    mask = falses(size(grid)); mask[3:4,3,3] .= true
    sigma = zeros(size(grid)); sigma[4,3,3] = 1e-180
    for keep_forward_bytes in (0,4096)
        fit = run_fwi3d(grid,DebyeModel3D(4.,sigma),[p],[p],[zeros(2)],[zeros(2,1)],mask;
                        param_type=:sigma,lambda_sigma=1e308,max_iter=0,verbose=false,keep_forward_bytes)
        @test only(fit.loss_history) ≈ 1e-52 rtol=4eps(Float64)
        @test only(fit.grad_norm_history) ≈ hypot(2e128,2e128) rtol=4eps(Float64)
    end
end

@testset "Physical weights of anisotropic 3D edges" begin
    p = YeePoint3D(3,3,3,:Ez)
    mask = falses(5,5,5); mask[3:4,3,3] .= true
    perm = fill(4.,size(mask)); perm[4,3,3] = 5.
    for (h,lambda) in (((1e160,1.,1.),1e160), ((1e-170,1.,1.),1e-170),
                       ((1e160,1e-100,1e-100),1e300), ((1e-170,1e80,1e80),1e-300))
        grid = YeeGrid3D(5,5,5; spacing=h)
        # A single x edge, unit jump, zero data. Integrate the square
        # exactly as face area divided by edge length.
        Q = Rational{BigInt}
        expected = Float64(Q(lambda)*Q(h[2])*Q(h[3])/Q(h[1]))
        fit = run_fwi3d(grid,DebyeModel3D(perm,0.),[p],[p],[zeros(1)],[zeros(1,1)],mask;
                        lambda,max_iter=0,verbose=false)
        # Rounding of the three geometric factors, weight and norm.
        @test only(fit.loss_history) ≈ expected rtol=6eps(Float64)
        @test only(fit.grad_norm_history) ≈ hypot(2expected,2expected) rtol=6eps(Float64)
    end
end

@testset "Subnormal damping in an accepted update" begin
    cells = [(3,3),(4,3),(3,4),(4,4)]
    configs = [create_config(nx=6,ny=6,dx=.01,fc=400e6,npml=1,nt=1,
                    src_ix=i,src_iy=j,rx_ix_list=[i],rx_iy=j) for (i,j) in cells]
    e = fill(2.,6,6)
    z = zero(e)
    mask = falses(6,6)
    mask[3:4,3:4] .= true
    # Four accepted displacements of 1/4 give a squared norm of 1/4.
    # Each separate weighted square rounds to zero, even at half an ulp.
    unit = nextfloat(0.)
    for kind in (:eps_inf,:sigma,:both)
        fit = run_fwi_multisource(configs,[zeros(1,1) for _ in cells],[[1.] for _ in cells],
            e,z,z,z,mask;gradient_backend=:adjoint,param_type=kind,upper_bound=2.25,
            upper_bound_sigma=.25,lambda_damp=4unit,lambda_damp_sigma=8unit,max_iter=1,verbose=false)
        @test fit.eps_inf_est[mask] == fill(kind === :sigma ? 2. : 2.25,4)
        @test fit.sigma_est[mask] == fill(kind === :eps_inf ? 0. : .25,4)
        @test fit.loss_reg_eps_history == [0.,kind === :sigma ? 0. : unit]
        @test fit.loss_reg_sigma_history == [0.,kind === :eps_inf ? 0. : 2unit]
    end
end

@testset "Finite large quadratic regularization weights" begin
    # A constant model and a zero residual have exactly zero objective and
    # derivative for every finite weight, also when twice the weight overflows.
    c = create_config(nx=6,ny=6,dx=.01,fc=400e6,npml=1,nt=2,src_ix=3,src_iy=3,
                      rx_ix_list=[3],rx_iy=3)
    maps = (fill(4.,6,6),zeros(6,6),zeros(6,6),fill(.002,6,6))
    mask = falses(6,6); mask[3:4,3] .= true
    @testset "2D damping" begin
        fit = run_fwi(c,zeros(2,1),zeros(2),maps...,mask;gradient_backend=:adjoint,param_type=:both,
                      lambda_damp=1e308,max_iter=1,verbose=false)
        @test fit.loss_history == fit.grad_norm_history == [0.]
    end
    @testset "3D neighboring cells" begin
        g = YeeGrid3D(5,5,5;spacing=1.)
        p = YeePoint3D(3,3,3,:Ez)
        mask3 = falses(size(g)); mask3[3:4,3,3] .= true
        m = DebyeModel3D(4.,.002)
        fit = run_fwi3d(g,m,[p],[p],[zeros(2)],[zeros(2,1)],mask3;lambda=1e308,
                        gradient_backend=:adjoint,max_iter=1,verbose=false)
        @test fit.loss_history == fit.grad_norm_history == [0.]
        # The derivative also remains representable for a small nonzero jump.
        x = [4.,nextfloat(4.)]
        for geometry in (1.,2.)
            grad = zeros(2)
            value = GPRADFWI._r3_penalty!(grad,x,[(1,2,geometry)],1e308,1,1)
            w = big(1e308) * geometry
            dx = big(x[1])-big(x[2])
            @test value == Float64(w*dx^2)
            @test grad == Float64.([2w*dx,-2w*dx])
        end
    end
end
