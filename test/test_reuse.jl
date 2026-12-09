using Test, LinearAlgebra, GPRADFWI

# Measure inside a function so the count excludes top-level dispatch.
warmed_bytes(f) = (f(); @allocated f())
warmed_count(f) = (f(); @allocations f())

# Workspaces reused between shots or evaluations must reproduce a fresh call
# exactly: every reused array is reset or overwritten before it is read.
@testset "Reused 3D Enzyme workspace" begin
    grid = YeeGrid3D(13,11,10; spacing=(0.012,0.009,0.010),npml=(2,2,1))
    dims = size(grid)
    model = DebyeModel3D(3.7,0.004;strengths=2.1,relaxation_times=0.25e-9)
    mask = falses(dims)
    mask[3,4,5] = mask[6,5,5] = mask[7,6,4] = true
    sources = [YeePoint3D(3,4,5,:Ey),YeePoint3D(8,6,5,:Ex)]
    rx = [[sources[1],YeePoint3D(5,5,5,:Ex),YeePoint3D(5,4,4,:Hx)],
          [YeePoint3D(6,5,6,:Ez),YeePoint3D(4,5,6,:Hz)]]
    t = collect(0:36)
    pulse = 1e-6 .* exp.(-((t.-6)./3).^2) .* cos.(0.5 .* (t.-6))
    waves = [pulse,pulse[1:23]]
    ei = fill(3.7,dims)
    ei[mask] .+= [0.35,-0.2,0.16]
    truth = DebyeModel3D(ei,0.006;strengths=model.strengths,relaxation_times=model.relaxation_times)
    obs = [forward3d(grid,truth,sources[k],rx[k],waves[k]) for k in 1:2]
    spans = (8,5)

    ctx = GPRADFWI._yee3_prepare(grid,model,nothing,Float64)
    workspace = GPRADFWI._ad3_workspace(ctx,1)
    reused(k) = GPRADFWI._ad3_gradient(grid,model,sources[k],rx[k],waves[k],obs[k],mask,true,spans[k],
                                       nothing,1.,0.;workspace,prepared=ctx)
    fresh(k) = ad_gradient3d(grid,model,sources[k],rx[k],waves[k],obs[k];mask,block_size=spans[k],pole_gradients=true)
    # The second shot is shorter, has fewer blocks and leaves stale boundaries behind.
    for k in (1,2,1)
        a,b = reused(k),fresh(k)
        @test a.misfit == b.misfit
        @test a.gradient == b.gradient
        @test a.stats == b.stats
    end
    # A fresh call allocates the wavefield, its shadow and every stored block
    # boundary but the last, which a reused workspace already holds.
    stats = fresh(1).stats
    @test stats.checkpoints == 4
    saved = (@allocated fresh(1)) - (@allocated reused(1))
    @test saved >= (stats.checkpoints+1)*stats.state_bytes
    # The time step indexes workspace arrays without bounds checks.
    other = GPRADFWI._ad3_workspace(GPRADFWI._yee3_prepare(grid,DebyeModel3D(3.7,0.004),nothing,Float64),0)
    @test_throws DimensionMismatch GPRADFWI._ad3_gradient(grid,model,sources[1],rx[1],waves[1],obs[1],mask,true,
                                                         spans[1],nothing,1.,0.;workspace=other,prepared=ctx)

    # The driver's reused workspaces give the compact adjoint's gradient for
    # ragged weighted shots at every block length.
    weights = [2.,.5]
    ref = run_fwi3d(grid,model,sources,rx,waves,obs,mask;param_type=:both,shot_weights=weights,
                    max_iter=1,verbose=false)
    enzyme(block_size;max_iter=1) = run_fwi3d(grid,model,sources,rx,waves,obs,mask;param_type=:both,
                                              shot_weights=weights,gradient_backend=:enzyme,block_size,
                                              max_iter,verbose=false)
    for block_size in (nothing,5,40)
        fit = enzyme(block_size)
        @test first(fit.loss_history) == first(ref.loss_history)
        @test first(fit.grad_norm_history) ≈ first(ref.grad_norm_history) rtol=3e-11
        # The first update moves the model by 1.4%, so gradients within
        # 3e-11 of each other give models within 5e-13.
        @test fit.x ≈ ref.x rtol=1e-12
    end
    # The block length reaches the shots: one block stores no boundary, and
    # five-step blocks store six for the 37-step shot.
    @test (@allocated enzyme(5;max_iter=0)) - (@allocated enzyme(40;max_iter=0)) >= 6*stats.state_bytes
    @test_throws ArgumentError run_fwi3d(grid,model,sources,rx,waves,obs,mask;block_size=5,max_iter=0,verbose=false)
    @test_throws ArgumentError run_fwi3d(grid,model,sources,rx,waves,obs,mask;gradient_backend=:enzyme,
                                         block_size=0,max_iter=0,verbose=false)
end

@testset "Reused 2D block scratch" begin
    nx,ny = 30,26
    shots = [create_config(;nx,ny,dx=0.01,fc=600e6,npml=4,src_ix=sx,src_iy=7,rx_iy=7,
                           rx_ix_list=[9,13,17,21],nt) for (sx,nt) in ((10,64),(19,45))]
    eps_bg = [4.0 + 0.01i - 0.02j for i in 1:nx, j in 1:ny]
    deps = fill(1.5,nx,ny); tau = fill(0.3e-9,nx,ny); sigma = fill(3e-3,nx,ny)
    mask = falses(nx,ny); mask[13:16,12:14] .= true
    truth = copy(eps_bg); truth[mask] .+= 0.7
    waves = map(create_source,shots)
    obs = [run_forward!(c,truth,deps,tau,sigma,w) for (c,w) in zip(shots,waves)]
    x = eps_bg[mask]
    medium = MultiPoleDebyeMedium(cat(deps ./ 2,deps ./ 3;dims=3),cat(tau,3 .* tau;dims=3))
    obs_poles = [run_forward_multipole!(c,truth,medium,sigma,w) for (c,w) in zip(shots,waves)]

    scratch = Any[]
    single(k;kw...) = checkpointed_gradient(x,shots[k],obs[k],waves[k],eps_bg,deps,tau,sigma,mask;kw...)
    poles(k;kw...) = checkpointed_gradient(x,shots[k],obs_poles[k],waves[k],eps_bg,medium,sigma,mask;kw...)
    # Shots with other block counts, and a polarization array of another rank,
    # pass through the same scratch.
    for gradient in (single,poles,single), k in (1,2,1)
        a,b = gradient(k;scratch),gradient(k)
        @test a.misfit == b.misfit
        @test a.gradient == b.gradient
        @test a.stats == b.stats
    end
    # A fresh call allocates every stored boundary but the last and a shadow
    # of the wavefield. A warmed scratch already holds them.
    # 64 steps in default blocks of round(sqrt(64/1.8)) = 6 steps: 11 blocks, 10 stored boundaries.
    schedule = single(1).schedule
    @test schedule.checkpoints == 10
    saved = (@allocated single(1)) - (@allocated single(1;scratch))
    @test saved >= schedule.checkpoints*schedule.state_bytes
    # The four-property gradient keeps the same arrays in its own scratch.
    material_scratch = Any[]
    debye(k;kw...) = debye_gradient(shots[k],obs[k],waves[k],eps_bg,deps,tau,sigma,mask;kw...)
    for k in (1,2,1)
        a,b = debye(k;scratch=material_scratch),debye(k)
        @test a.misfit == b.misfit
        @test a.gradient == b.gradient
        @test a.stats == b.stats
    end
    saved = (@allocated debye(1)) - (@allocated debye(1;scratch=material_scratch))
    @test saved >= schedule.checkpoints*schedule.state_bytes
end

@testset "Time steps and boundary copies allocate nothing" begin
    config = create_config(;nx=30,ny=26,dx=0.01,fc=600e6,npml=4,src_ix=10,src_iy=7,rx_iy=7,rx_ix_list=[9,13,17],nt=8)
    nx,ny = config.nx,config.ny
    eps_inf = fill(4.0,nx,ny); deps = fill(1.5,nx,ny); tau = fill(0.3e-9,nx,ny); sigma = fill(3e-3,nx,ny)
    state,profiles = GPRADFWI._wave_workspace(config)
    dc = GPRADFWI._forward_coefficients(config,eps_inf,deps,tau,sigma)
    @test warmed_bytes(() -> GPRADFWI._wave_step!(state,dc,profiles,config,1.0)) == 0
    # A block boundary is copied array by array into storage that exists.
    boundary = map(similar,state)
    @test warmed_bytes(() -> GPRADFWI._copy_arrays!(boundary,state)) == 0

    medium = MultiPoleDebyeMedium(cat(deps ./ 2,deps ./ 3;dims=3),cat(tau,3 .* tau;dims=3))
    poles,pole_profiles = GPRADFWI._wave_workspace(config,(nx,ny,2))
    mc = init_multipole_coeffs(eps_inf,medium,sigma,config.dt,nx,ny)
    polarization = GPRADFWI._multipole_polarization(mc)
    @test warmed_bytes(() -> GPRADFWI._multipole_step!(poles,mc,pole_profiles,config,1.0,polarization)) == 0
    pole_boundary = map(similar,poles)
    @test warmed_bytes(() -> GPRADFWI._copy_arrays!(pole_boundary,poles)) == 0

    grid = YeeGrid3D(13,11,10; spacing=(0.012,0.009,0.010),npml=(2,2,1))
    for model in (DebyeModel3D(3.7,0.004),
                  DebyeModel3D(fill(3.7,size(grid)),0.004;strengths=(2.1,0.4),relaxation_times=(0.25e-9,1.1e-9)))
        ctx = GPRADFWI._yee3_prepare(grid,model,nothing,Float64)
        field = GPRADFWI._yee3_state(ctx.backend,ctx.g,length(model.strengths),Float64)
        source = GPRADFWI._yee3_point(grid,YeePoint3D(5,5,5,:Ez);source=true)
        @test warmed_bytes(() -> GPRADFWI._yee3_native_step!(field,ctx.dc,ctx.profiles,ctx.g,source,1.0)) == 0
        boundaries = typeof(field)[]
        @test warmed_bytes(() -> GPRADFWI._ad3_save!(boundaries,1,field)) == 0
    end
end

@testset "Optimizer iterations allocate only what the callbacks return" begin
    n = 400
    a = collect(range(1.0,10.0;length=n)); b = sin.(1:n)
    terms(x) = (v = 0.5*sum(i -> a[i]*(x[i]-b[i])^2,eachindex(x)); (total=v,data=v,reg_eps=0.0,reg_sigma=0.0))
    gradient(x) = a .* (x .- b)
    solve(iterations) = GPRADFWI._projected_lbfgs(terms,gradient,zeros(n),fill(-0.5,n),fill(0.75,n);
                                                 max_iter=iterations,verbose=false)
    @test length(solve(6).loss_history) == 7
    @test length(solve(16).loss_history) == 17
    # Each accepted iteration receives one gradient vector from the callback
    # (an Array and its Memory) and appends to seven histories, whose storage
    # grows geometrically. Sixteen allocations per iteration leave room for
    # both and for curvature pairs stored after a change of the active set.
    # Boxed iterates cost about ninety.
    per_iteration = (warmed_count(() -> solve(16)) - warmed_count(() -> solve(6))) / 10
    @test per_iteration <= 16
end
