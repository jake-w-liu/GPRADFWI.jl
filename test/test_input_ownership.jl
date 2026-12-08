# Inputs that a caller may reuse are not shared with the returned objects,
# and both coordinate scales are checked whatever the parameter type.
@testset "Input ownership and coordinate scales" begin
    rx = [4, 7, 10]
    config = create_config(nx=16, ny=14, dx=0.01, fc=600e6, npml=3, nt=40, src_ix=8, src_iy=6,
                           rx_iy=6, rx_ix_list=rx)
    rx .+= 1
    @test config.rx_ix == [4, 7, 10]
    nx, ny = config.nx, config.ny
    e, d, t, s = fill(4.0, nx, ny), fill(2.0, nx, ny), fill(0.3e-9, nx, ny), fill(0.004, nx, ny)
    wave = create_source(config)
    truth = copy(e); truth[7:9, 7:9] .= 6.0
    obs = run_forward!(config, truth, d, t, s, wave)
    mask = falses(nx, ny); mask[6:10, 6:10] .= true
    fit = run_fwi(config, obs, wave, e, d, t, s, mask; max_iter=1, gradient_backend=:adjoint, verbose=false)
    @test fit.deps_est == d && fit.deps_est !== d
    fit.deps_est[1, 1] = 99.0
    @test d[1, 1] == 2.0
    # The same for the multi-pole inversion and the maps it returns.
    medium = MultiPoleDebyeMedium(cat(d, d; dims=3), cat(t, 4t; dims=3))
    multi = run_fwi_multipole([config], [obs], [wave], e, medium, s, mask; max_iter=0, verbose=false)
    @test multi.sigma == s && multi.sigma !== s
    @test multi.medium.deps == medium.deps && multi.medium.deps !== medium.deps
    @test multi.medium.tau == medium.tau && multi.medium.tau !== medium.tau
    multi.sigma[1, 1] = 99.0; multi.medium.deps[1, 1, 1] = 99.0; multi.medium.tau[1, 1, 1] = 99.0
    @test s[1, 1] == 0.004 && medium.deps[1, 1, 1] == 2.0 && medium.tau[1, 1, 1] == 0.3e-9
    # The scale of the unknown that a parameter type leaves out is still checked.
    for (kind, bad) in ((:sigma, (; eps_scale=NaN)), (:eps_inf, (; sigma_scale=-1.0)), (:eps_inf, (; eps_scale=0.0)))
        @test_throws ArgumentError run_fwi(config, obs, wave, e, d, t, s, mask; param_type=kind, max_iter=0,
                                           gradient_backend=:adjoint, verbose=false, bad...)
    end
end
