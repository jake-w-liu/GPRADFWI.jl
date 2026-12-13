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

@testset "2D callbacks can reuse the input survey after the initial evaluation" begin
    shots = [create_config(nx=12, ny=10, dx=.01, nt=12, fc=500e6, npml=1,
                           src_ix=i, src_iy=4, rx_iy=4, rx_ix_list=[4, 7]) for i in (4, 7)]
    waves = [[.001; zeros(11)] for _ in shots]
    mask = falses(12,10)
    mask[4:5,4] .= true
    e, d, t, s = map(v -> fill(v, size(mask)), (4., 1.2, .2e-9, .003))
    truth = copy(e)
    truth[mask] .= 5.
    function solve(multi, reuse, bytes)
        c, w, m = deepcopy(shots), copy.(waves), copy(mask)
        initial = copy(e)
        medium = MultiPoleDebyeMedium(cat(d,d; dims=3), cat(t,2t; dims=3))
        physics = multi ? (medium,) : (copy(d),t)
        obs = run_forward_survey(c, w, truth, physics..., s)
        function reset(state)
            state.iteration == 0 || return
            fill!(state.params, NaN)
            c[1] = c[2]
            c[2].rx_ix[1] = 5
            w[1] .= 0.
            obs[2] .= 0.
            initial[7,4] = 9.
            (multi ? medium.deps : physics[1]) .= 0.
            m[4,4], m[6,4] = false, true
        end
        kw = (;max_iter=2, verbose=false, keep_forward_bytes=bytes, callback=reuse ? reset : nothing)
        if multi
            return run_fwi_multipole(c,obs,w,initial,medium,s,m;kw...)
        end
        return run_fwi_multisource(c,obs,w,initial,physics...,s,m;gradient_backend=:adjoint,kw...)
    end
    for multi in (false,true), budget in (0,2^20)
        control = solve(multi,false,budget)
        changed = solve(multi,true,budget)
        @test control.n_iter > 0
        @test changed.loss_history == control.loss_history
        @test changed.grad_norm_history == control.grad_norm_history
        @test changed.eps_inf_est == control.eps_inf_est
        @test multi ? changed.medium.deps == control.medium.deps : changed.deps_est == control.deps_est
    end
    # A termination callback alone can also reuse the initial maps.
    final = run_fwi(first(shots),zeros(12,2),zeros(12),e,d,t,s,mask;
                    max_iter=0,verbose=false,gradient_backend=:adjoint,
                    on_stop=why -> (e[7,4]=8.; d[7,4]=0.))
    @test final.eps_inf_est[7,4] == 4.
    @test final.deps_est[7,4] == 1.2
end
