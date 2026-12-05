using Test, LinearAlgebra, GPRADFWI

# A discrete sine transform diagonalizes the PEC rectangle's Laplacian.
# Integrate curl(H) and total displacement for each spatial mode and
# recover E from D = eps0*eps_inf*E + sum(P), independently of Yee stencils.
function _pec_modal_gather(c, wave, eps_inf, sigma, de, tau)
    phi(m,i,n) = sqrt(2/(n-1))*sinpi(m*(i-1)/(n-1))
    retention = map(tau) do t
        n = floor(Int,c.dt/t)
        h = c.dt - n*t
        3.0^(-n)*(1-h/(2t))/(1+h/(2t))
    end
    drive = eps0 .* de .* (1 .- retention)
    denom = eps0*eps_inf + sum(drive) + c.dt*sigma/2
    data = zeros(c.nt,length(c.rx_ix))
    for q in 1:c.ny-2, m in 1:c.nx-2
        src = phi(m,c.source.ix,c.nx)*phi(q,c.source.iy,c.ny)/(c.dx*c.dy)
        rx = [phi(m,i,c.nx)*phi(q,j,c.ny) for (i,j) in zip(c.rx_ix,c.rx_iy)]
        k2 = (2sinpi(m/(2(c.nx-1)))/c.dx)^2 + (2sinpi(q/(2(c.ny-1)))/c.dy)^2
        e, displacement, curl_h = 0.0, 0.0, 0.0
        polarization = zeros(length(de))
        for n in eachindex(wave)
            curl_h -= c.dt*k2*e/mu0
            displacement += c.dt*(curl_h + src*wave[n] - sigma*e/2)
            e = (displacement - dot(retention,polarization))/denom
            displacement -= c.dt*sigma*e/2
            polarization .= retention .* polarization .+ drive .* e
            for r in eachindex(rx)
                data[n,r] += rx[r]*e
            end
        end
    end
    return data
end

function test_2d_modal_response(backend=nothing; precision=Float64)
    @testset "Rectangular PEC eigenmodes, $(typeof(backend)), $precision" begin
        nx, ny, nt = 10, 9, 51
        dx, dy = 0.018, 0.009
        dt = 0.82/(c0*hypot(inv(dx),inv(dy)))
        c = FDTDConfig(nx,ny,dx,dy,dt,nt,CPMLParams(npml=0),SourceConfig(5e8,4,5,0.0),
                       [4,8,2,8],[5,3,7,3])
        wave = [0.0008sin(0.61n)*exp(-0.3n) for n in 1:nt]
        eps_inf, sigma = 1.8, 0.017
        strengths, times = [0.55,0.28,0.92], dt .* [0.47,2.6,15.4]
        E, S = fill(eps_inf,nx,ny), fill(sigma,nx,ny)
        poles(x) = cat((fill(v,nx,ny) for v in x)...;dims=3)
        medium = MultiPoleDebyeMedium(poles(strengths),poles(times))
        exact(e,s) = _pec_modal_gather(c,wave,e,s,strengths,times)
        truth, obs = exact(eps_inf,sigma), exact(1.08eps_inf,0.9sigma)
        args = (c,E,medium,S,wave)
        rec = isnothing(backend) ? run_forward_multipole!(args...) :
              run_forward_multipole!(backend,args...;precision)
        @test norm(rec-truth)/norm(truth) < (precision === Float64 ? 2e-14 : 2e-6)

        # The sum of per-cell derivatives is the response to a uniform
        # perturbation. Difference the independent modal loss along each axis.
        f(e,s) = sum(abs2,exact(e,s)-obs)/2
        he, hs = 1e-5eps_inf, 1e-5sigma
        derivative = [(f(eps_inf+he,sigma)-f(eps_inf-he,sigma))/(2he),
                      (f(eps_inf,sigma+hs)-f(eps_inf,sigma-hs))/(2hs)]
        mask = falses(nx,ny)
        mask[2:end-1,2:end-1] .= true
        x = vec(permutedims(hcat(E[mask],S[mask])))
        grad_args = (x,c,obs,wave,E,medium,S,mask,:both)
        result = isnothing(backend) ? checkpointed_gradient(grad_args...;block_size=7) :
                 device_gradient(backend,grad_args...;precision)
        for i in 1:2
            @test sum(@view result.gradient[i:2:end]) ≈ derivative[i] rtol=(precision === Float64 ? 1e-7 : 1e-5)
        end
    end
end
