using GPRADFWI, Test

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
