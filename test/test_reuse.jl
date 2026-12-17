using Test, LinearAlgebra, GPRADFWI

# Measure inside a function so the count excludes top-level dispatch.
warmed_bytes(f) = (f(); @allocated f())
warmed_count(f) = (f(); @allocations f())

include("test_staged_trajectory.jl")

@testset "Each 3D shot uses its initial weight in the objective and gradient" begin
    g=YeeGrid3D(11,9,8;spacing=.01,npml=2)
    s=YeePoint3D(5,4,4,:Ey)
    m=DebyeModel3D(4.,.004)
    rx=[s,YeePoint3D(6,4,4,:Ey)]
    mask=falses(size(g))
    mask[5,4,4]=true
    w=[1e-6*sin(.48i)*exp(-.05i) for i in 1:35]
    data=forward3d(g,DebyeModel3D(5.,.004),s,rx,w)
    for backend in (:adjoint,:enzyme)
        weights=[1.,0.]
        change(z) = (z.iteration==0 && (weights .= [2.,1.]); nothing)
        solve(a,cb=nothing) = run_fwi3d(g,m,[s,s],rx,[w,w],[data,data],mask;shot_weights=a,
            gradient_backend=backend,param_type=:material,max_iter=1,callback=cb,verbose=false)
        fit=solve(weights,change)
        @test weights==[2.,1.]
        @test fit.n_iter==1
        ref=gradient3d(g,fit.model,s,rx,w,data;mask)
        @test last(fit.loss_history) ≈ ref.misfit rtol=1e-12
        @test fit.gradient ≈ [only(ref.gradient.eps_inf),only(ref.gradient.sigma)] rtol=1e-11
        row=solve([1. 0.])
        @test row.gradient==fit.gradient
        @test row.loss_history==fit.loss_history
    end
end

@testset "Mixed scalar and map poles use local values without per-voxel allocations" begin
    g=YeeGrid3D(20,21,22;spacing=.01)
    t=fill(3e-10,size(g))
    t[2]=0.
    d=fill(1.2,size(g))
    d[2]=0.4
    model=DebyeModel3D(4.,.003;strengths=(d,0.7),relaxation_times=(t,1e-9))
    dense=DebyeModel3D(4.,.003;strengths=(d,fill(.7,size(g))),relaxation_times=(t,fill(1e-9,size(g))))
    @test GPRADFWI._yee3_instant_eps(model,2)==4.4
    @test GPRADFWI._yee3_instant_eps(model,1)==4.
    @test warmed_bytes(()->GPRADFWI._yee3_validate_model(g,model)) < length(t)
    sens(m,indices)=GPRADFWI._r3_pole_sens(g,m,indices,GPRADFWI.KA.CPU(),Float64,true)
    @test sens(model,3:length(t))==sens(dense,3:length(t))
    @test_throws DomainError sens(model,1:3)
end

@testset "Standalone 3D gradients can borrow a dense gather, inversion plans own it" begin
    grid=YeeGrid3D(6,6,6;spacing=.01)
    p=YeePoint3D(3,3,3,:Ez)
    wave=[1e-7,0.,0.]
    data=reshape([1.,2.,3.],:,1)
    plan(obs;kwargs...)=GPRADFWI._r3_plan(grid,p,[p],wave,obs,GPRADFWI.KA.CPU(),Float64;kwargs...)
    saved=plan(data)
    @test saved.observed !== data
    @test plan(data;borrow=true).observed === data
    @test plan(Float32.(data);borrow=true).observed == data
    before=copy(data)
    gradient3d(grid,DebyeModel3D(4.,0.),p,[p],wave,data)
    @test data==before
    fill!(data,0.)
    @test saved.observed==before
end

@testset "One Enzyme receiver layout for ragged 3D surveys" begin
    g = YeeGrid3D(5,6,7;spacing=.01)
    src = YeePoint3D(2,3,4,:Ex)
    rx = [src,YeePoint3D(4,2,3,:Hz),src,YeePoint3D(1,3,4,:Ey)]
    # A change of container rank must not trigger compilation inside a batch.
    for receivers in (rx,reshape(rx,2,2),Tuple(rx),view(reshape(rx,2,2),:,:))
        _,points = GPRADFWI._r3_inputs(g,src,receivers,[1e-6],zeros(1,4))
        layout = GPRADFWI._ad3_receivers(size(g),points)
        @test layout.offset isa Vector{Int}
        @test layout.component isa Vector{Int}
        @test layout.offset == [101,68,101,100]
        @test layout.component == [1,6,1,2]
    end
end

@testset "Sparse 3D host masks use storage proportional to selected cells" begin
    grid=YeeGrid3D(100,80,64;spacing=.01,npml=4)
    mask=falses(size(grid))
    mask[28:73,24:57,22:44].=true
    cells=findall(vec(mask))
    for m in (mask,Array(mask),view(mask,:,:,:))
        @test GPRADFWI._r3_mask_cells(grid,m)==cells
    end
    @test warmed_bytes(()->GPRADFWI._r3_mask_cells(grid,mask)) < 2*sizeof(cells)
    @test warmed_bytes(()->GPRADFWI._r3_domain(grid,mask,nothing)) < 2*sizeof(cells)
    device=GPRADFWI._r3_domain(grid,mask,GPRADFWI.KA.CPU())
    @test device.slots[cells]==eachindex(cells)
    @test all(iszero,device.slots[.!mask])
    fill!(mask,false)
    @test device.cells==cells==device.device_cells
    @test_throws ArgumentError GPRADFWI._r3_mask_cells(grid,mask)
end

@testset "Pole gradients own their columns and restore Float32 scales" begin
    for T in (Float32,Float64)
        data=T[1 2; -3 4; 5 -6]
        shifts=T===Float32 ? [2 -2; 0 4; -1 3] : nothing
        columns=GPRADFWI._r3_pole_gradient(data,shifts,2)
        fill!(data,0)
        expected=T===Float32 ? ([4.,-3.,2.5],[0.5,64.,-48.]) : ([1.,-3.,5.],[2.,4.,-6.])
        @test columns==expected
        @test columns isa NTuple{2,Vector{Float64}}
    end
end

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
    # The states that a sweep reports as held are the boundaries that it stored and its
    # working state, for one and two levels, one block, one step per block and a short record.
    for (block,segment) in ((5,nothing),(5,15),(4,4),(3,12),(37,nothing),(1,6),(40,nothing))
        counted = GPRADFWI._ad3_workspace(ctx,1)
        sweep = GPRADFWI._ad3_gradient(grid,model,sources[1],rx[1],waves[1],obs[1],mask,true,block,nothing,1.,0.;
                                       segment_size=segment,workspace=counted,prepared=ctx)
        @test length(counted.boundaries) == max(sweep.stats.checkpoints-1,0)
    end
    # Without kept forward stages every hand-adjoint gradient runs its own forward solve and
    # reverses into the shared workspace. The iterates are those of the kept stages bit for bit.
    kept(bytes) = run_fwi3d(grid,model,sources,rx,waves,obs,mask;param_type=:both,shot_weights=weights,
                            max_iter=3,verbose=false,keep_forward_bytes=bytes)
    stored,recomputed = kept(4*2^30),kept(0)
    @test stored.n_iter == 3
    @test stored.x == recomputed.x && stored.loss_history == recomputed.loss_history &&
          stored.grad_norm_history == recomputed.grad_norm_history
end

@testset "Coefficient pullbacks preserve mask order and the pole dimension" begin
    e=reshape(collect(1.:80.),10,8)
    poles=cat(e,e .+ 100.;dims=3)
    medium=MultiPoleDebyeMedium(poles,poles .* 1e-10)
    mask=falses(size(e))
    mask[8,2]=mask[2,3]=mask[7,6]=true
    bars=(ca=e,cb=-e,cp=poles)
    fields=(e,medium)
    (a,m),selected,b=GPRADFWI._pullback_inputs(mask,fields,bars)
    @test selected==trues(3,1)
    @test vec(a)==[18.,22.,57.]
    @test b.ca==a && b.cb==-a
    @test size(b.cp)==(3,1,2)
    @test b.cp[:,1,1]==vec(a) && b.cp[:,1,2]==vec(a).+100.
    @test m.deps==b.cp && m.tau==b.cp .* 1e-10
    mask[2:9,2:7].=true
    @test GPRADFWI._pullback_inputs(mask,fields,bars)===(fields,mask,bars)
end

@testset "Only a fixed 2D map may share the input storage" begin
    m = falses(16,12)
    m[3,2] = m[9,5] = true
    bg = fill(3.0,size(m))
    # Even if the two input maps alias, inserting a parameter must change
    # only its channel. Direct AD always gets two independent copies.
    for kind in (:eps_inf,:sigma,:both)
        x = kind === :both ? [4.0,0.01,5.0,0.02] : [4.0,5.0]
        args = (x,bg,bg,m,kind)
        e,s = GPRADFWI._unpack_material_maps(args...;borrow_fixed=true)
        direct = GPRADFWI._unpack_material_maps(args...)
        @test e !== s && (e,s) == direct
        @test (e === bg) == (kind === :sigma)
        @test (s === bg) == (kind === :eps_inf)
        @test all(a -> a !== bg, direct)
        @test all(==(3.0),bg)
    end
end

@testset "2D record capacity across unequal shots" begin
    for (npoles, properties) in ((1,false), (2,false), (1,true))
        scratch = Any[]
        function resize_shots()
            bytes = 0
            for n in (15000,11000,15000)
                record = GPRADFWI._reuse_record!(scratch,1,n,npoles,properties)
                bytes += sum(sizeof,record)
            end
            return bytes
        end
        @test resize_shots() == 8*(2+npoles+properties)*41000
        @test warmed_bytes(resize_shots) == 0
    end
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
    # Blocks of six steps: the 64-step shot stores 10 boundaries and the 45-step shot 7.
    single(k;kw...) = checkpointed_gradient(x,shots[k],obs[k],waves[k],eps_bg,deps,tau,sigma,mask;block_size=6,kw...)
    poles(k;kw...) = checkpointed_gradient(x,shots[k],obs_poles[k],waves[k],eps_bg,medium,sigma,mask;kw...)
    # Shots with other block counts, and a polarization array of another rank,
    # pass through the same scratch.
    for gradient in (single,poles,single), k in (1,2,1)
        a,b = gradient(k;scratch),gradient(k)
        @test a.misfit == b.misfit
        @test a.gradient == b.gradient
        @test a.stats == b.stats
    end
    # A fresh call allocates every stored boundary but the last, the record of a
    # block and a shadow of the wavefield. A warmed scratch already holds them.
    schedule = single(1).schedule
    @test schedule.checkpoints == 10
    saved = (@allocated single(1)) - (@allocated single(1;scratch))
    @test saved >= schedule.checkpoints*schedule.state_bytes + schedule.record_bytes
    # By default the record of the 64 steps fits, and the shot is one block.
    default = checkpointed_gradient(x,shots[1],obs[1],waves[1],eps_bg,deps,tau,sigma,mask;scratch)
    @test default.schedule.nblocks == 1 && default.stats.replayed_steps == 0
    @test default.gradient ≈ single(1).gradient rtol=1e-13
    # The four-property gradient keeps the same arrays in its own scratch (blocks of six steps).
    material_scratch = Any[]
    debye(k;kw...) = debye_gradient(shots[k],obs[k],waves[k],eps_bg,deps,tau,sigma,mask;block_size=6,kw...)
    for k in (1,2,1)
        a,b = debye(k;scratch=material_scratch),debye(k)
        @test a.misfit == b.misfit
        @test a.gradient == b.gradient
        @test a.stats == b.stats
    end
    saved = (@allocated debye(1)) - (@allocated debye(1;scratch=material_scratch))
    @test saved >= schedule.checkpoints*schedule.state_bytes
end

@testset "A reused 2D forward workspace starts at rest" begin
    c = create_config(nx=30, ny=26, dx=0.01, fc=600e6, npml=4, nt=21,
                      src_ix=8, src_iy=7, rx_ix_list=[3,8], rx_iy=7)
    scratch = Any[]
    workspace() = GPRADFWI._ad_workspace(c,scratch)
    state, cp = workspace()
    foreach(a -> fill!(a, 1.0), state)
    @test workspace() === (state,cp)
    @test all(iszero,state)
    @test warmed_bytes(workspace) < sizeof(state.Ez)
    e,d,t,s = map(v -> fill(v,c.nx,c.ny), (4.0,1.2,0.25e-9,0.003))
    mask = falses(size(e))
    mask[2:10,3:9] .= true
    # Equal shapes alone do not imply equal CPML profiles.
    other = FDTDConfig(c.nx,c.ny,c.dx,c.dy,0.8c.dt,c.nt,c.cpml,c.source,c.rx_ix,c.rx_iy)
    changed = FDTDConfig(c.nx,c.ny,c.dx,c.dy,c.dt,c.nt,CPMLParams(npml=4,order=2),
                         c.source,c.rx_ix,c.rx_iy)
    for shot in (c, other, c, changed, c), block_size in (4,c.nt)
        args = (e[mask],shot,zeros(shot.nt,2),ones(shot.nt),e,d,t,s,mask)
        @test checkpointed_gradient(args...;block_size,scratch) ==
              checkpointed_gradient(args...;block_size)
    end
end

@testset "A 2D scratch serves one call at a time" begin
    G = GPRADFWI
    cfg = create_config(nx=24, ny=20, dx=0.01, fc=600e6, npml=2, src_ix=12, src_iy=10,
                        rx_ix_list=[4, 12, 20], rx_iy=11, nt=40)
    eps, d, t, s = fill(4.0, 24, 20), fill(1.0, 24, 20), fill(0.3e-9, 24, 20), fill(0.005, 24, 20)
    mask = falses(24, 20); mask[10:14, 8:12] .= true
    wave = create_source(cfg)
    obs = run_forward!(cfg, eps .+ mask, d, t, s, wave)
    x = eps[mask]
    scratch = Any[]
    serial = checkpointed_gradient(x, cfg, obs, wave, eps, d, t, s, mask; scratch)
    # While another call holds the scratch, every gradient that takes one refuses it.
    G._claim_scratch(scratch)
    @test_throws ArgumentError checkpointed_gradient(x, cfg, obs, wave, eps, d, t, s, mask; scratch)
    @test_throws ArgumentError debye_gradient(cfg, obs, wave, eps, d, t, s, mask; scratch)
    medium = MultiPoleDebyeMedium(reshape(d, 24, 20, 1), reshape(t, 24, 20, 1))
    @test_throws ArgumentError checkpointed_gradient(x, cfg, obs, wave, eps, medium, s, mask; scratch)
    G._release_scratch(scratch)
    @test checkpointed_gradient(x, cfg, obs, wave, eps, d, t, s, mask; scratch).gradient == serial.gradient
    # A call that fails after claiming its scratch releases it.
    @test_throws ArgumentError checkpointed_gradient(x, cfg, obs, wave, eps, d, t, s, mask; block_size=0, scratch)
    @test checkpointed_gradient(x, cfg, obs, wave, eps, d, t, s, mask; scratch).gradient == serial.gradient
end

@testset "Retained 2D forward-stage payload" begin
    for width in (0,2)
        c = create_config(nx=9,ny=7,dx=.013,fc=4e8,npml=width,src_ix=3,src_iy=3,
                          rx_ix_list=[3,5],rx_iy=3,nt=4)
        e = fill(2.,9,7)
        z = zero(e)
        mask = falses(size(e))
        mask[3:5,3] .= true
        runs,nc = GPRADFWI._hand_cell_runs(mask)
        shot = GPRADFWI._hand_shot_forward(c,zeros(c.nt,2),zeros(c.nt),e,z,z,z,runs,nc)
        coefficient_bytes = sum(name -> sizeof(getproperty(shot.dc,name)),propertynames(shot.dc))
        retained = sizeof(shot.traces) + sizeof(shot.residual) + sum(sizeof,shot.state) +
                   sum(sizeof,shot.profiles) + coefficient_bytes
        @test GPRADFWI._hand_stage_bytes(c,nc) == retained
    end
end

@testset "Kept 2D forward stages" begin
    nx,ny,nt = 60,60,400
    shots = [create_config(;nx,ny,dx=0.01,fc=600e6,npml=5,nt,src_ix=15+5k,src_iy=10,rx_iy=10,
                           rx_ix_list=collect(10:5:50)) for k in 1:6]
    eps_bg = fill(4.0,nx,ny); deps = fill(1.5,nx,ny); tau = fill(0.3e-9,nx,ny); sigma = fill(3e-3,nx,ny)
    truth = copy(eps_bg); truth[25:35,25:35] .= 6.0
    waves = map(create_source,shots)
    obs = [run_forward!(c,truth,deps,tau,sigma,w) for (c,w) in zip(shots,waves)]
    mask = falses(nx,ny); mask[6:55,6:55] .= true
    fit(n=2;kw...) = run_fwi_multisource(shots[1:n],obs[1:n],waves[1:n],eps_bg,deps,tau,sigma,mask;
                                         gradient_backend=:adjoint,lambda=1e-3,verbose=false,kw...)
    same(a,b) = a.eps_inf_est == b.eps_inf_est && a.loss_history == b.loss_history &&
                a.grad_norm_history == b.grad_norm_history &&
                isequal(a.step_alpha_history,b.step_alpha_history)   # the first step length is NaN
    # The stages kept between an objective and its gradient reproduce the plain
    # solves bit for bit. A rejected first trial leaves no stage for its iterate,
    # whose gradient then runs both stages in the kept history buffers.
    kept,plain = fit(;max_iter=6),fit(;max_iter=6,keep_forward_bytes=0)
    @test same(kept,plain)
    @test kept.n_iter == 6 && any(>(0),kept.line_search_backtracks)
    # The budget counts the stages of all shots together.
    stage = GPRADFWI._hand_stage_bytes(shots[1],count(mask))
    trajectory = sizeof(Float64)*count(mask)*(nt+1)
    @test trajectory < stage < trajectory + 10*sizeof(Float64)*nx*ny + sizeof(Float64)*nt*9
    budget = 2stage - 5*sizeof(eps_bg)  # common time step, one coefficient set
    @test same(fit(;max_iter=2,keep_forward_bytes=budget),fit(;max_iter=2,keep_forward_bytes=budget-1))
    @test_throws ArgumentError fit(;max_iter=0,keep_forward_bytes=-1)
    # Live memory after the first objective and gradient. Without kept stages it
    # does not grow with the number of shots; with them every further shot adds
    # its trajectory, which is the documented price of the saved forward solve.
    # The growth is taken per shot over four further shots, so that a temporary
    # that a platform still holds at the callback (macOS on ARM held more than one
    # trajectory) does not decide the test. Two kept trajectories per shot, or a
    # budget that is ignored, still fail it.
    function live(n;kw...)
        bytes = Ref(0)
        fit(n;max_iter=0,callback=_ -> (GC.gc(true); bytes[] = Base.gc_live_bytes()),kw...)
        return bytes[]
    end
    per_shot(;kw...) = (live(2;kw...); live(6;kw...); (live(6;kw...) - live(2;kw...))/4)
    @test per_shot(;keep_forward_bytes=0) < 0.5trajectory
    @test 0.6trajectory < per_shot() < 1.6trajectory
end

@testset "Hand trials reuse fields and share only time-step-compatible coefficients" begin
    nx,ny=128,96
    configs=[create_config(;nx,ny,nt=32,dx=.005,fc=5e8,npml=5,src_ix=61+k,src_iy=46,
                           rx_ix_list=[64,64,66,69],rx_iy=48) for k in 1:5]
    waves=[sin.(.18 .* (1:c.nt)) .* exp.(-((1:c.nt) .- 10).^2 ./ 60) for c in configs]
    e=fill(4.,nx,ny); d=fill(1.2,nx,ny); t=fill(0.3e-9,nx,ny); s=fill(.003,nx,ny)
    truth=copy(e); truth[61:68,47:52].=6
    obs=[run_forward!(c,truth,d,t,s,w) for (c,w) in zip(configs,waves)]
    mask=falses(nx,ny); mask[55:74,39:58].=true
    fit(it; kw...)=run_fwi_multisource(configs,obs,waves,e,d,t,s,mask;max_iter=it,lambda=1e-3,
                                     verbose=false,gradient_backend=:adjoint,kw...)
    result=fit(3)
    @test result.n_iter == 3
    @test all(iszero,result.line_search_backtracks)
    # One new material pair and five coefficient maps per trial. Even with
    # receiver, optimizer and reverse scratch, the growth must stay below
    # the twenty bulk field maps alone that five fresh shots would need.
    extra=warmed_bytes(()->fit(3))-warmed_bytes(()->fit(0))
    @test extra < 3*5*4*sizeof(e)
    for mixed in (false,true)
        if mixed
            c=first(configs)
            configs[1]=FDTDConfig(nx,ny,c.dx,c.dy,.8c.dt,c.nt,c.cpml,c.source,c.rx_ix,c.rx_iy)
        end
        kept=fit(4;param_type=:both,sigma_scale=.005)
        plain=fit(4;param_type=:both,sigma_scale=.005,keep_forward_bytes=0)
        @test all(k->isequal(getproperty(kept,k),getproperty(plain,k)),propertynames(kept))
    end
    # The callback may reuse its vector of configurations for a new survey.
    reference=fit(2)
    change(state) = (configs[1]=configs[2])
    @test fit(2;callback=change).loss_history == reference.loss_history
end

@testset "Trace output cannot overwrite gradient inputs" begin
    c = create_config(nx=7,ny=6,dx=.01,fc=5e8,npml=1,nt=2,src_ix=3,src_iy=3,rx_ix_list=[3],rx_iy=3)
    e = fill(2.,7,6); d = fill(.8,size(e)); t = fill(3c.dt,size(e)); s = fill(.003,size(e))
    mask = falses(size(e)); mask[3:4,3] .= true
    medium = MultiPoleDebyeMedium(cat(d,.5d;dims=3),cat(t,2t;dims=3))
    for physics in ((d,t),(medium,))
        x, obs, wave = e[mask], zeros(2,1), [1e-5,3e-5]
        args = (x,c,obs,wave,e,physics...,s,mask)
        for traces in (obs,reshape(wave,2,1),reshape(x,2,1))
            @test_throws ArgumentError checkpointed_gradient(args...;block_size=1,traces)
        end
        @test iszero(obs) && wave == [1e-5,3e-5] && x == e[mask]
        traces = similar(obs)
        result = checkpointed_gradient(args...;block_size=1,traces)
        @test result.misfit ≈ sum(abs2,traces)/2 > 0
    end
end

@testset "Forward and AD traces at the subnormal boundary" begin
    c = create_config(nx=7,ny=6,dx=.01,fc=5e8,npml=1,nt=2,src_ix=3,src_iy=3,rx_ix_list=[3],rx_iy=3)
    e = fill(2.,7,6); z = zero(e); wave = [1e-5,3e-5]
    mask = falses(size(e)); mask[3,3] = true
    # The explicit waveform is independent of the source frequency. A positive
    # subnormal frequency or CPML scale is valid in the caller's mode.
    for (cp,src) in ((c.cpml,SourceConfig(nextfloat(0.),3,3,0.)),
                     (CPMLParams(npml=1,sigma_fac=nextfloat(0.)),c.source))
        config = FDTDConfig(c.nx,c.ny,c.dx,c.dy,c.dt,c.nt,cp,src,c.rx_ix,c.rx_iy)
        fit(b) = run_fwi(config,zeros(2,1),wave,e,z,z,z,mask;max_iter=0,verbose=false,keep_forward_bytes=b)
        @test fit(0).loss_history == fit(4096).loss_history
        data = run_forward!(config,e,z,z,z,wave)
        @test first(run_forward_snapshots(config,e,z,z,z,wave,[2])) == data
        hand = hand_adjoint_gradient(e[mask],config,zero(data),wave,e,z,z,z,mask;return_value=true)
        @test hand.misfit == compute_misfit(data,zero(data))
    end
    # In the time loop a subnormal dt is zero. No magnetic update can
    # propagate the source to its neighbour, including inside a CPML strip.
    c = FDTDConfig(5,5,1e-60,1e-60,1e-308,2,CPMLParams(npml=2),SourceConfig(6e8,2,3,0.),[3],[3])
    e = fill(1e-140,5,5); z = zero(e)
    medium = MultiPoleDebyeMedium(zeros(5,5,2),zeros(5,5,2))
    mask = falses(5,5); mask[3,3] = true
    for b in (0,4096)
        fit = run_fwi_multipole([c],[zeros(2,1)],[[1e250,0.]],e,medium,z,mask;
                                max_iter=0,lower_bound=1e-142,verbose=false,keep_forward_bytes=b)
        @test fit.loss_history == [0.]
    end
    # The last electric update underflows to a negative zero. == alone
    # would miss the sign change from adding the AD step's zero bracket.
    c = create_config(nx=3,ny=3,dx=.01,fc=6e8,npml=0,nt=4,src_ix=2,src_iy=2,rx_ix_list=[2],rx_iy=2)
    e = fill(1e20,3,3); d = fill(1e11,3,3); t = fill(c.dt,3,3)
    s = fill(2*eps0*1e20/c.dt*(1+1e-9),3,3)
    mask = falses(3,3); mask[2,2] = true
    w = [7.583666606573167e-287,-5.308566624601215e-287,3.7918333032865834e-288,-0.0]
    traces = zeros(4,1)
    checkpointed_gradient(e[mask],c,zeros(4,1),w,e,d,t,s,mask;traces)
    @test isequal(traces,run_forward!(c,e,d,t,s,w))
end

@testset "A subnormal step has the same forward field and adjoint on every native path" begin
    previous = get_zero_subnormals()
    # In the native field loop the magnetic step is zero. The neighboring
    # receiver stays at rest. The source still sees the nonzero electric
    # coefficient computed before the change of floating-point mode.
    c = FDTDConfig(5,5,1e-60,1e-60,1e-308,2,CPMLParams(npml=2),SourceConfig(6e8,2,3,0.),[3],[3])
    e = fill(1e-140,5,5)
    z = zero(e)
    medium = MultiPoleDebyeMedium(zeros(5,5,2),zeros(5,5,2))
    mask = falses(size(e))
    mask[3,3] = true
    w = [1e250,0.]
    obs = zeros(c.nt,1)
    for (forward,physics) in ((run_forward!,(z,z)),(run_forward_multipole!,(medium,)))
        objective(x) = forward_misfit(x,c,obs,w,e,physics...,z,mask,:eps_inf)
        @test forward(c,e,physics...,z,w) == obs
        @test objective(e[mask]) == 0.
        @test ad_gradient(objective,e[mask]) == [0.]
        cp = checkpointed_gradient(e[mask],c,obs,w,e,physics...,z,mask;block_size=1)
        @test cp.misfit == 0. && cp.gradient == [0.]
        @test get_zero_subnormals() == previous
    end
    for diagnostics in (false,true)
        h = hand_adjoint_gradient(c,obs,w,e,z,z,z,mask;diagnostics,return_value=true)
        @test h.misfit == 0. && h.gradient == [0.]
        @test get_zero_subnormals() == previous
    end
    # For a source receiver the second curl contribution is zero or
    # too small to affect the field. The derivative of E^2 is -2E^2/eps_inf.
    mask[3,3] = false
    mask[2,3] = true
    for (dt,amplitude) in ((nextfloat(0.),1e17),(1e-308,1e17),(1e-308,1e25),(1e-307,1e25))
        source = FDTDConfig(c.nx,c.ny,c.dx,c.dy,dt,c.nt,c.cpml,c.source,[2],[3])
        drive = [amplitude,0.]
        field = big(dt)*amplitude/(big(eps0)*e[2,3]*big(c.dx)*c.dy)
        expected = Float64(-2field^2/e[2,3])
        # Allow rounding of the coefficient, source and two products per sample.
        for diagnostics in (false,true)
            h = hand_adjoint_gradient(source,obs,drive,e,z,z,z,mask;diagnostics,return_value=true)
            @test h.misfit ≈ Float64(field^2) rtol=16eps()
            @test only(h.gradient) ≈ expected rtol=16eps()
            @test get_zero_subnormals() == previous
        end
        for physics in ((z,z),(medium,))
            loss(x) = forward_misfit(x,source,obs,drive,e,physics...,z,mask,:eps_inf)
            @test loss(e[mask]) ≈ Float64(field^2) rtol=16eps()
            @test only(ad_gradient(loss,e[mask])) ≈ expected rtol=16eps()
            for block_size in (1,2)
                cp = checkpointed_gradient(e[mask],source,obs,drive,e,physics...,z,mask;block_size)
                @test cp.misfit ≈ Float64(field^2) rtol=16eps()
                @test only(cp.gradient) ≈ expected rtol=16eps()
                # Reassociation can avoid an intermediate overflow at
                # 1e25. The smaller drive never needs another sweep.
                replay = cp.schedule.replayed_steps
                @test cp.stats.replayed_steps == replay ||
                      (amplitude == 1e25 && cp.stats.replayed_steps == c.nt+2replay)
            end
            @test get_zero_subnormals() == previous
        end
    end
    # A large source can have a finite conductivity derivative even
    # when the permittivity derivative would exceed Float64 range.
    source = FDTDConfig(c.nx,c.ny,c.dx,c.dy,c.dt,c.nt,c.cpml,c.source,[2],[3])
    cb = big(c.dt)/(big(eps0)*e[2,3])
    field = cb * 1e150 / (big(c.dx)*c.dy)
    sigma = hand_adjoint_gradient(source,obs,[1e150,0.],e,z,z,z,mask,:sigma)
    @test only(sigma) ≈ Float64(-2cb*field^2) rtol=16eps()
    # Here the high-seed coefficient derivative itself exceeds Float64
    # range, independently of reassociation. A second sweep is necessary.
    e .= 4.
    source = FDTDConfig(c.nx,c.ny,1e-150,1e-150,c.dt,c.nt,CPMLParams(npml=0),c.source,[2],[3])
    drive = [1e-7,0.]
    density = big(drive[1]) / big(source.dx)^2
    field = big(c.dt)*density / (big(eps0)*e[2,3])
    @test 2field*density < floatmax(Float64) < 2field*density*0x1p128
    scratch = Any[]
    for physics in ((z,z),(medium,)), block_size in (1,2)
        cp = checkpointed_gradient(e[mask],source,obs,drive,e,physics...,z,mask;block_size,scratch)
        @test only(cp.gradient) ≈ Float64(-2field^2/e[2,3]) rtol=16eps()
        @test cp.stats.replayed_steps == c.nt+2cp.schedule.replayed_steps
        @test get_zero_subnormals() == previous
    end
    # With ordinary permittivity, cb*residual can underflow before the
    # permittivity pullback cancels the time step. A second receiver has
    # an unrelated residual of one at the first sample.
    data = [0. 1.; 0. 0.]
    for dt in (1e-308,1e-307), amplitude in (1e150,1e281,1e291)
        source = FDTDConfig(c.nx,c.ny,.01,.01,dt,c.nt,CPMLParams(npml=0),c.source,[2,3],[3,3])
        drive = [amplitude,0.]
        cb = big(dt)/(big(eps0)*e[2,3])
        field = cb * amplitude / big(source.dx)^2
        # The first and second conductivity derivatives are -cb*E/2
        # and -3cb*E/2, from differentiating cb and ca*cb.
        expected = Float64.([-2field^2/e[2,3], -2cb*field^2])
        for diagnostics in (false,true)
            h = hand_adjoint_gradient(source,data,drive,e,z,z,z,mask,:both;diagnostics,return_value=true)
            @test all(isapprox.(h.gradient,expected;rtol=16eps()))
            @test get_zero_subnormals() == previous
        end
    end
end

@testset "The default single-shot bounds honor the caller's floating-point mode" begin
    c = create_config(nx=7,ny=6,dx=.01,fc=500e6,npml=1,nt=1,
                      src_ix=3,src_iy=3,rx_ix_list=[3],rx_iy=3)
    e = fill(4.,7,6)
    z = zero(e)
    mask = falses(size(e))
    mask[3,3] = true
    w = [1e-4]
    obs = run_forward!(c,fill(5.,size(e)),z,z,z,w)
    previous = get_zero_subnormals()
    for mode in (false,true)
        try
            set_zero_subnormals(mode)
            fit = run_fwi(c,obs,w,e,z,z,z,mask;gradient_backend=:adjoint,max_iter=1,verbose=false)
            @test get_zero_subnormals() == mode
            # E=K/eps at the first sample gives a first displacement 4*(1-4/5)/2.
            @test only(fit.eps_inf_est[mask]) ≈ 4.4 rtol=16eps()
        finally
            set_zero_subnormals(previous)
        end
    end
end

@testset "AD gradients with the first trials" begin
    nx,ny,nt = 40,36,260
    shots = [create_config(;nx,ny,dx=0.01,fc=600e6,npml=5,nt,src_ix=12+6k,src_iy=9,rx_iy=9,
                           rx_ix_list=collect(8:4:32)) for k in 1:3]
    eps_bg = fill(4.0,nx,ny); deps = fill(1.5,nx,ny); tau = fill(0.3e-9,nx,ny); sigma = fill(3e-3,nx,ny)
    truth = copy(eps_bg); truth[17:23,15:21] .= 6.0
    waves = map(create_source,shots)
    obs = [run_forward!(c,truth,deps,tau,sigma,w) for (c,w) in zip(shots,waves)]
    mask = falses(nx,ny); mask[12:28,10:26] .= true
    cells = count(mask)
    cfg = shots[1]
    nr = length(cfg.rx_ix)
    # The forward parts write the receiver traces of the forward solve bit for bit, in
    # one block and in eight (the last of one step), and the gradient does not change.
    for kind in (:eps_inf,:sigma,:both), block_size in (nothing,37)
        e,c = eps_bg[mask] .+ 0.5, sigma[mask] .+ 1e-3
        x = kind === :both ? vec(permutedims(hcat(e,c))) : kind === :sigma ? c : e
        maps = GPRADFWI._unpack_material_maps(x,eps_bg,sigma,mask,kind)
        traces = fill(NaN,nt,nr)
        plain = checkpointed_gradient(x,cfg,obs[1],waves[1],eps_bg,deps,tau,sigma,mask,kind;block_size)
        kept = checkpointed_gradient(x,cfg,obs[1],waves[1],eps_bg,deps,tau,sigma,mask,kind;block_size,traces)
        @test traces == run_forward!(cfg,maps[1],deps,tau,maps[2],waves[1])
        @test kept.gradient == plain.gradient && kept.misfit == plain.misfit
    end
    medium = MultiPoleDebyeMedium(cat(deps ./ 2,deps ./ 3;dims=3),cat(tau,3 .* tau;dims=3))
    e = eps_bg[mask] .+ 0.4
    moved = copy(eps_bg); moved[mask] .= e
    obs_poles = [run_forward_multipole!(c,truth,medium,sigma,w) for (c,w) in zip(shots,waves)]
    traces = fill(NaN,nt,nr)
    checkpointed_gradient(e,cfg,obs_poles[1],waves[1],eps_bg,medium,sigma,mask;block_size=37,traces)
    @test traces == run_forward_multipole!(cfg,moved,medium,sigma,waves[1])
    @test_throws DimensionMismatch checkpointed_gradient(e,cfg,obs[1],waves[1],eps_bg,deps,tau,sigma,mask;
                                                         traces=zeros(nt-1,nr))
    @test_throws DimensionMismatch checkpointed_gradient(e,cfg,obs_poles[1],waves[1],eps_bg,medium,sigma,mask;
                                                         traces=zeros(nt,nr+1))

    # The bookkeeping of the first trials, with a stand-in for the shot gradients that
    # counts its calls: shot k writes traces of x[1]+k and returns k*x[1] in every entry.
    observations = [zeros(c.nt,length(c.rx_ix)) for c in shots[1:2]]
    stage = GPRADFWI._ADFirstTrial(shots[1:2])
    calls = Ref(0)
    standin(x) = (k,traces) -> (calls[] += 1; fill!(traces,x[1]+k); fill(k*x[1],length(x)))
    misfit!(x,f=standin(x)) = GPRADFWI._ad_first_trial_misfit!(f,stage,x,observations)
    gradient!(x) = GPRADFWI._ad_first_trial_gradient!(stage,x)
    x0,x1,x2,x3,x4 = [1.0,2.0],[1.5,2.0],[1.25,2.0],[1.1,2.0],[1.05,2.0]
    # The start: the misfit is that of the traces, 0.5*(2^2+3^2) per sample, and the
    # gradient call takes the stored gradients.
    @test misfit!(x0) == 0.5*13*nt*nr && calls[] == 2
    @test sum(sizeof,stage.traces) + sizeof(stage.gradient) ==
          GPRADFWI._ad_first_trial_bytes(shots[1:2],length(x0))
    @test sizeof(stage.x) == sizeof(x0) && stage.x !== x0
    help = sprint(show, MIME"text/plain"(), @doc run_fwi_multisource)
    @test !occursin("peak memory stays at the level of one source",join(split(help)," "))
    @test gradient!(x0) == [3.0,3.0] && calls[] == 2
    # A rejected first trial ran the gradients; the backtracking trial solves the forward
    # problems, and its point has no stored gradient.
    @test misfit!(x1) isa Float64 && calls[] == 4
    @test misfit!(x2) === nothing && calls[] == 4
    @test gradient!(x2) === nothing
    # After a rejected first trial, the next first trial solves the forward problems; once
    # one is accepted, the first trial after it runs the gradients again.
    @test misfit!(x3) === nothing && calls[] == 4
    @test gradient!(x3) === nothing
    @test misfit!(x4) isa Float64 && calls[] == 6
    @test gradient!(x4) == [3*1.05,3*1.05]
    # A nonfinite misfit or gradient leaves the objective to the forward solves and stores
    # nothing; other errors propagate.
    @test misfit!(x4,(k,traces) -> throw(DomainError(NaN,"nonfinite"))) === nothing
    @test gradient!(x4) === nothing
    @test_throws ArgumentError misfit!(x4,(k,traces) -> throw(ArgumentError("other")))

    # The drivers: the iterates equal those without the stored gradients bit for bit. The
    # run rejects the first trial of iteration 9, solves the forward problems for the
    # first trial of iteration 10 and stores the gradients again from iteration 11.
    same(a,b) = a.eps_inf_est == b.eps_inf_est && a.loss_history == b.loss_history &&
                a.grad_norm_history == b.grad_norm_history && a.line_search_backtracks == b.line_search_backtracks &&
                isequal(a.step_alpha_history,b.step_alpha_history)   # the first step length is NaN
    fit(;kw...) = run_fwi_multisource(shots,obs,waves,eps_bg,deps,tau,sigma,mask;gradient_backend=:checkpointed,
                                      lambda=1e-3,verbose=false,kw...)
    stored,plain = fit(;max_iter=12),fit(;max_iter=12,keep_forward_bytes=0)
    @test same(stored,plain) && stored.n_iter == 12
    @test findall(>(0),stored.line_search_backtracks) == [10]   # entry 1 is the start
    joint = (;param_type=:both,max_iter=3,lambda_sigma=1e-3)
    @test same(fit(;joint...),fit(;joint...,keep_forward_bytes=0))
    poles(;kw...) = run_fwi_multipole(shots,obs_poles,waves,eps_bg,medium,sigma,mask;lambda=1e-3,verbose=false,
                                      max_iter=4,kw...)
    @test same(poles(),poles(;keep_forward_bytes=0))
    @test_throws ArgumentError poles(;keep_forward_bytes=-1)
    # With one thread, the objective of the start comes from the gradients: no forward
    # survey runs. The shots of a survey share one set of fields and coefficients, so the
    # start saves what the survey allocates, less what the stored trials keep instead:
    # the traces and the gradient, which count against the budget, and a copy of the trial
    # point. The 2 KiB cover the headers of the seven arrays and structs of the stage
    # (0.6 KiB) and the few hundred bytes by which repeated starts differ. A start that
    # also ran the survey, or never used the stored gradients, saves nothing.
    if GPRADFWI._shot_pool()[2] == 1
        budget = GPRADFWI._ad_first_trial_bytes(shots,cells)
        @test budget == sizeof(Float64)*(cells + 3*nt*nr)
        x_start = eps_bg[mask]
        survey_bytes(forward,data,physics) =
            warmed_bytes(() -> GPRADFWI._native_survey_misfit(forward,x_start,shots,data,waves,eps_bg,physics,
                                                              sigma,mask,:eps_inf))
        one_pole, two_poles = survey_bytes(run_forward!,obs,(deps,tau)), survey_bytes(run_forward_multipole!,obs_poles,(medium,))
        @test min(one_pole,two_poles) >= 4*nx*ny*sizeof(Float64)   # at least the fields of the one worker
        saved(survey) = survey - budget - sizeof(x_start) - 2048
        start(;kw...) = warmed_bytes(() -> fit(;max_iter=0,kw...))
        @test start(;keep_forward_bytes=budget-1) - start(;keep_forward_bytes=budget) >= saved(one_pole)
        start_poles(;kw...) = warmed_bytes(() -> poles(;max_iter=0,kw...))
        @test start_poles(;keep_forward_bytes=0) - start_poles() >= saved(two_poles)
    end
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

@testset "Active-set resets reuse the five L-BFGS pairs" begin
    n = 7200
    a = collect(range(1.0,1000.0; length=n))
    b = sin.(1:n)
    function terms(x)
        v = 0.5 * sum(i -> a[i]*(x[i]-b[i])^2, eachindex(x))
        return (total=v, data=v, reg_eps=0.0, reg_sigma=0.0)
    end
    gradient(x) = a .* (x .- b)
    x0, lo, hi = zeros(n), fill(-0.5,n), fill(0.75,n)
    solve() = GPRADFWI._projected_lbfgs(terms,gradient,x0,lo,hi; max_iter=80,verbose=false)
    result = solve()
    @test length(result.loss_history) == 81
    @test all(lo .<= result.x .<= hi)
    @test all(diff(result.loss_history) .< 0)
    # Measure one gradient on this allocator. Its size class can exceed the
    # payload, especially for large vectors on macOS. Budget 81 gradients,
    # scale, six work vectors, ten history vectors and four for overhead.
    vector_bytes = warmed_bytes(() -> gradient(x0))
    @test vector_bytes >= sizeof(x0)
    @test warmed_bytes(solve) <= (81 + 1 + 6 + 10 + 4) * vector_bytes
end

@testset "L-BFGS beyond its memory of five pairs" begin
    # A strictly convex quadratic far inside wide bounds. The reference is the textbook two-loop
    # recursion with the last five pairs and unit steps, which the test requires the solver to accept.
    n = 12
    a = collect(range(1.0, 6.0; length=n))
    b = [sin(1.7k) for k in 1:n]
    value(x) = 0.5 * sum(a .* (x .- b) .^ 2)
    grad(x) = a .* (x .- b)
    terms(x) = (v = value(x); (total=v, data=v, reg_eps=0.0, reg_sigma=0.0))
    iterates = Vector{Float64}[]
    fit = GPRADFWI._projected_lbfgs(terms, grad, zeros(n), fill(-1e3, n), fill(1e3, n); max_iter=12, verbose=false,
                                    callback=r -> push!(iterates, r.params))
    @test length(iterates) == 13 && all(iszero, fit.line_search_backtracks)
    x = zeros(n)
    g = grad(x)
    S, Y = Vector{Float64}[], Vector{Float64}[]
    for k in 1:12
        q = copy(g)
        alphas = zeros(length(S))
        for j in length(S):-1:1
            alphas[j] = dot(S[j], q) / dot(S[j], Y[j])
            q .-= alphas[j] .* Y[j]
        end
        isempty(S) || (q .*= dot(S[end], Y[end]) / dot(Y[end], Y[end]))
        for j in 1:length(S)
            q .+= (alphas[j] - dot(Y[j], q) / dot(S[j], Y[j])) .* S[j]
        end
        # First step: the length at which a linear model of the objective reaches zero, at most one.
        step = isempty(S) ? min(1.0, value(x) / dot(g, g)) : 1.0
        xn = x .- step .* q
        gn = grad(xn)
        push!(S, xn .- x); push!(Y, gn .- g)
        length(S) > 5 && (popfirst!(S); popfirst!(Y))
        x, g = xn, gn
        @test iterates[k+1] ≈ x atol=1e-12
    end
    # Seven of the twelve steps use a memory from which older pairs were dropped.
    @test value(x) < 1e-8 * value(zeros(n))
end

@testset "Native objective shares compatible coefficients but resets every shot" begin
    nx,ny = 64,48
    cs = [create_config(;nx,ny,nt=15,dx=.005,fc=500e6,npml=4,src_ix=20+i,
                        src_iy=16,rx_ix_list=[21,24,24],rx_iy=16) for i in 1:5]
    waves = [[.01;zeros(14)] for _ in cs]
    waves[end] .= 0.
    obs = [fill(.02i,15,3) for i in eachindex(cs)]
    e,d,t,s = map(v -> fill(v,nx,ny), (4.,1.5,.3e-9,.004))
    mask = falses(nx,ny)
    mask[20:25,16:18] .= true
    x = e[mask]
    medium = MultiPoleDebyeMedium(cat(d,d;dims=3),cat(t,2t;dims=3))
    for (forward,physics) in ((run_forward!,(d,t)),(run_forward_multipole!,(medium,)))
        loss() = GPRADFWI._native_survey_misfit(forward,x,cs,obs,waves,e,physics,s,mask,:eps_inf)
        direct() = foldl(+, (compute_misfit(forward(c,e,physics...,s,w),o)
                             for (c,w,o) in zip(cs,waves,obs)))
        @test loss() == direct() > 0
        # Sharing the five or more coefficient maps of five shots saves at
        # least ten map allocations after allowing for packing and tasks.
        @test warmed_bytes(direct) - warmed_bytes(loss) >= 10sizeof(e)
        waves[end][1] = NaN
        @test_throws ArgumentError loss()
        waves[end][1] = 0.
        c = cs[3]
        cs[3] = FDTDConfig(nx,ny,c.dx,c.dy,.7c.dt,c.nt,c.cpml,c.source,c.rx_ix,c.rx_iy)
        @test loss() == direct()
        cs[3] = c
    end
end

@testset "Native 2D trials copy only the maps they update" begin
    c = create_config(nx=96,ny=84,dx=.01,fc=500e6,npml=4,nt=3,
                      src_ix=21,src_iy=21,rx_iy=21,rx_ix_list=[21,22])
    configs, data, waves = [c], [zeros(3,2)], [[.001,0.,0.]]
    e = fill(4.,c.nx,c.ny)
    z = zero(e)
    s = fill(.004,size(e))
    mask = falses(size(e))
    mask[21,21] = true
    loss(x,kind) = GPRADFWI._native_survey_misfit(run_forward!,x,configs,data,waves,e,(z,z),s,mask,kind)
    fit(kind) = run_fwi_multisource(configs,data,waves,e,z,z,s,mask;
                                     gradient_backend=:adjoint,param_type=kind,max_iter=0,verbose=false)
    both = [4.,.004]
    joint = warmed_bytes(() -> loss(both,:both))
    kept = warmed_bytes(() -> fit(:both))
    for (kind,x) in ((:eps_inf,[4.]),(:sigma,[.004]))
        @test loss(x,kind) == loss(both,:both) == only(fit(kind).loss_history)
        # One selected cell keeps differences in optimizer storage negligible.
        @test joint - warmed_bytes(() -> loss(x,kind)) >= sizeof(e) ÷ 2
        @test kept - warmed_bytes(() -> fit(kind)) >= sizeof(e) ÷ 2
    end
end

@testset "Native fields and coefficients survive changes of shot length" begin
    nx,ny = 80,64
    config(k,nt) = create_config(;nx,ny,dx=.01,fc=500e6,npml=4,nt,src_ix=5+k,
                                 src_iy=6,rx_iy=6,rx_ix_list=[6,8,8])
    cs = [config(k,nt) for (k,nt) in enumerate((12,9,13,8,11))]
    waves = [[.001k;zeros(c.nt-1)] for (k,c) in pairs(cs)]
    fill!(waves[end],0.)
    obs = [fill(.02k,c.nt,3) for (k,c) in pairs(cs)]
    e,d,t,s = map(v -> fill(v,nx,ny),(4.,1.5,.3e-9,.004))
    medium = MultiPoleDebyeMedium(cat(d,d;dims=3),cat(t,2t;dims=3))
    mask = falses(nx,ny)
    mask[6,6] = true
    x = e[mask]
    for (forward,physics) in ((run_forward!,(d,t)),(run_forward_multipole!,(medium,)))
        direct() = [forward(c,e,physics...,s,w) for (c,w) in zip(cs,waves)]
        survey() = run_forward_survey(cs,waves,e,physics...,s)
        loss() = GPRADFWI._native_survey_misfit(forward,x,cs,obs,waves,e,physics,s,mask,:eps_inf)
        expected = direct()
        @test isequal(survey(),expected)
        @test iszero(expected[end])
        @test loss() == foldl(+,map(compute_misfit,expected,obs)) > 0
        # The five shots can share at least five read-only coefficient maps.
        # Leave room for tasks, receiver arrays and one workspace per worker.
        separate = warmed_bytes(direct)
        @test separate - warmed_bytes(survey) > 10sizeof(e)
        @test separate - warmed_bytes(loss) > 10sizeof(e)
        waves[2][1] = Inf
        @test_throws ArgumentError loss()
        @test_throws ArgumentError survey()
        waves[2][1] = .002
        c = cs[3]
        cs[3] = FDTDConfig(nx,ny,c.dx,c.dy,.7c.dt,c.nt,c.cpml,c.source,c.rx_ix,c.rx_iy)
        @test survey() == direct()
        @test loss() == foldl(+,map(compute_misfit,direct(),obs))
        cs[3] = c
    end
end
