using Test, LinearAlgebra, GPRADFWI

@testset "Passive under-resolved Debye poles" begin
    c = create_config(nx=32,ny=30,dx=.01,fc=600e6,npml=0,
                      src_ix=15,src_iy=14,rx_iy=14,rx_ix_list=[15,18],nt=1400)
    e = fill(4.,c.nx,c.ny)
    d = fill(3.,size(e))
    s = zero(e)
    pulse = zeros(c.nt)
    pulse[1] = 1e-9
    for ratio in (.01,.1,.49,.51,.99,1.,2.)
        tau = ratio*c.dt
        t = fill(tau,size(e))
        coeff = GPRADFWI.init_debye_coeffs(e,d,t,s,c.dt,c.nx,c.ny)
        # Independently integrate an initially polarized cell at fixed E=0,
        # applying each trapezoidal polarization substep at high precision.
        expected = setprecision(128) do
            left, ta = BigFloat(c.dt), BigFloat(tau)
            P = one(ta)
            while left > 0
                h = min(left,ta)
                P *= (2ta-h)/(2ta+h)
                left -= h
            end
            Float64(P)
        end
        @test coeff.c1[1] ≈ expected rtol=3e-14
        @test coeff.c2[1]/eps0 ≈ 3*(1-expected) rtol=2e-15
        for theta in (0.01,.5,1.8,3.0)
            chi = discrete_debye_susceptibility([3.],[tau],theta/c.dt,c.dt)
            @test imag(chi) <= 0   # e^{+iωt}: negative imaginary susceptibility dissipates
            @test chi ≈ 3*(1-expected)/(1-expected*cis(-theta)) rtol=2e-14
        end
        single = run_forward!(c,e,d,t,s,pulse)
        medium = MultiPoleDebyeMedium(reshape(copy(d),c.nx,c.ny,1),reshape(t,c.nx,c.ny,1))
        multi = run_forward_multipole!(c,e,medium,s,pulse)
        @test norm(single-multi) <= 5e-13*norm(single)
        @test maximum(abs,single[end-99:end,:]) <= maximum(abs,single[1:100,:])
    end
end
