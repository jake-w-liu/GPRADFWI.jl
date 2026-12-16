using Test, LinearAlgebra, GPRADFWI, Enzyme

include("test_native_memory.jl")

# The memory trace of examples/memory_count.jl: debug registers on Windows (x86-64), built with a C compiler.
traceable() = Sys.iswindows() && Sys.ARCH === :x86_64 && !isnothing(Sys.which(get(ENV, "GPR_CC", "gcc")))

# The gradient of the production step through the generic block sweep, which
# Enzyme records in full. It is the reference for the window step.
function _reference_gradient(x, cfg, obs, wave, e, d, t, s, mask, kind; block_size)
    G = GPRADFWI
    schedule = checkpoint_schedule(cfg; block_size)
    eps_inf, sigma = G._unpack_material_maps(x, e, s, mask, kind)
    dc = G._forward_coefficients(cfg, eps_inf, d, t, sigma)
    state, profiles = G._wave_workspace(cfg)
    sweep = G._checkpoint_blocks(G._wave_step!, state, (; dc.ca, dc.cb, dc.cp), (; dc.c1, dc.c2),
                                 profiles, cfg, wave, obs, schedule)
    g = zeros(length(x))
    Enzyme.autodiff(Enzyme.Reverse, G._material_pairing, Enzyme.Active, Enzyme.Duplicated(x, g),
                    Enzyme.Const(e), Enzyme.Const(d), Enzyme.Const(t), Enzyme.Const(s), Enzyme.Const(mask),
                    Enzyme.Const(kind), Enzyme.Const(cfg.dt), Enzyme.Const(sweep.dmaterial))
    return (; sweep.misfit, gradient=g)
end

# A mask with zero-based axes.
struct _ShiftedMask <: AbstractMatrix{Bool}
    data::BitMatrix
end
Base.size(m::_ShiftedMask) = size(m.data)
Base.axes(m::_ShiftedMask) = map(n -> Base.IdentityUnitRange(0:n-1), size(m.data))
Base.getindex(m::_ShiftedMask, i::Int, j::Int) = m.data[i+1, j+1]

function _window_problem(nx, ny, p, nt)
    cfg = create_config(nx=nx, ny=ny, dx=0.01, fc=600e6, npml=p, src_ix=div(nx, 2), src_iy=div(ny, 2),
                        rx_ix_list=[3, div(nx, 2), nx - 2], rx_iy=div(ny, 2) + 1, nt=nt)
    eps = [3.5 + 0.02i - 0.01j for i in 1:nx, j in 1:ny]
    deps, tau, sigma = fill(1.2, nx, ny), fill(0.25e-9, nx, ny), fill(0.003, nx, ny)
    tau[2, 2] = 0.0      # instantaneous pole
    deps[3, 3] = 0.0     # nondispersive cell
    return (; cfg, eps, deps, tau, sigma, wave=create_source(cfg))
end

# Windows in the interior, across each CPML strip, in a corner, on the source cell,
# next to the fixed outer nodes and over all updated cells.
function _window_masks(nx, ny, p, source)
    masks = Pair{String,BitMatrix}[]
    add!(name, f) = (m = falses(nx, ny); f(m); push!(masks, name => m))
    cx, cy = div(nx, 2), div(ny, 2)
    add!("interior", m -> (m[cx-2:cx+2, cy-1:cy+3] .= true))
    add!("x-strip", m -> (m[2:max(2, p + 2), 3:ny-3] .= true))
    add!("y-strip", m -> (m[4:nx-4, max(2, ny - max(1, p)):ny-1] .= true))
    add!("corner", m -> (m[nx-p-1:nx-1, 2:p+2] .= true))
    add!("source", m -> (m[source...] = true))
    add!("edge", m -> (m[2, 2] = true))
    add!("all", m -> (m[2:nx-1, 2:ny-1] .= true))
    return masks
end

@testset "Window time step of the reverse sweep" begin
    G = GPRADFWI
    widths = ((24, 20, 0), (24, 20, 1), (24, 20, 2), (31, 27, 5))

    @testset "Fields and record of $(nx)x$(ny), CPML $p" for (nx, ny, p) in widths
        pb = _window_problem(nx, ny, p, 45)
        cfg = pb.cfg
        dc = G._forward_coefficients(cfg, pb.eps, pb.deps, pb.tau, pb.sigma)
        material, pol = (; dc.ca, dc.cb, dc.cp), (; dc.c1, dc.c2)
        for (name, mask) in _window_masks(nx, ny, p, (cfg.source.ix, cfg.source.iy))
            reference, profiles = G._wave_workspace(cfg)
            state, _ = G._wave_workspace(cfg)
            window = G._ad_window(cfg, mask)
            cells = G._ad_window_cells(window)
            record = (; e=zeros(cells), q=zeros(cells), p=zeros(cells))
            rows = (; buffer=zeros(nx), work=zeros(nx))
            prof = G._ad_profiles(cfg, profiles)
            before = (Ez=zeros(nx, ny), Pz=zeros(nx, ny))
            G._flush_subnormals() do
                for n in 1:cfg.nt
                    before.Ez .= reference.Ez
                    before.Pz .= reference.Pz
                    G._wave_step!(reference, material, profiles, cfg, pb.wave[n], pol)
                    G._ad_step!(state, material, map(copy, material), pol, prof, cfg, rows, window, record, 0, pb.wave[n])
                end
            end
            # Every array of the state, CPML memories included, bit for bit.
            @test all(k -> isequal(state[k], reference[k]), keys(reference))
            # The record of the last step holds the old field and polarization of the window.
            w = window
            @test cells == length(w.ilo:w.ihi) * length(w.jlo:w.jhi)
            @test record.e == vec(before.Ez[w.ilo:w.ihi, w.jlo:w.jhi])
            @test record.p == vec(before.Pz[w.ilo:w.ihi, w.jlo:w.jhi])
        end
    end

    @testset "Gradients of $(nx)x$(ny), CPML $p" for (nx, ny, p) in widths
        pb = _window_problem(nx, ny, p, 45)
        cfg = pb.cfg
        for (name, mask) in _window_masks(nx, ny, p, (cfg.source.ix, cfg.source.iy))
            truth = copy(pb.eps)
            truth[mask] .+= 0.3
            obs = run_forward!(cfg, truth, pb.deps, pb.tau, pb.sigma, pb.wave)
            for kind in (:eps_inf, :sigma, :both)
                x = kind === :both ? vec(permutedims(hcat(pb.eps[mask], pb.sigma[mask]))) :
                    kind === :sigma ? pb.sigma[mask] : pb.eps[mask]
                args = (cfg, obs, pb.wave, pb.eps, pb.deps, pb.tau, pb.sigma, mask, kind)
                reference = _reference_gradient(x, args...; block_size=7)
                for block_size in (nothing, 7, 1)
                    result = checkpointed_gradient(x, args...; block_size)
                    # Same step, same products: the sums differ in the last bits only.
                    @test result.gradient ≈ reference.gradient rtol=1e-13
                    @test result.misfit ≈ reference.misfit rtol=1e-13
                end
                if kind === :eps_inf
                    hand = hand_adjoint_gradient(x, args[1:8]...)
                    @test checkpointed_gradient(x, args...).gradient ≈ hand rtol=1e-11
                end
            end
        end
    end

    @testset "Default schedule and record bytes" begin
        pb = _window_problem(31, 27, 5, 64)
        mask = falses(31, 27)
        mask[12:17, 10:16] .= true
        schedule = checkpoint_schedule(pb.cfg, mask)
        @test schedule.window_cells == 42
        @test schedule.nblocks == 1 && schedule.block_size == 64
        @test schedule.record_bytes == 3 * 8 * 42 * 64
        blocks = checkpoint_schedule(pb.cfg, mask; block_size=10)
        @test blocks.nblocks == 7 && blocks.checkpoints == 6 && blocks.replayed_steps == 60
        @test blocks.record_bytes == 3 * 8 * 42 * 10
        @test checkpoint_schedule(pb.cfg, falses(31, 27)).record_bytes == 0
        @test_throws DimensionMismatch checkpoint_schedule(pb.cfg, falses(30, 27))
        # A mask whose indices do not start at 1 is rejected, as by checkpointed_gradient.
        @test_throws ArgumentError checkpoint_schedule(pb.cfg, _ShiftedMask(mask))
        @test_throws ArgumentError checkpoint_schedule(pb.cfg, mask; block_size=0)
        # A record over the 256 MiB budget: blocks of round(sqrt(nt*S/R)) steps.
        large = create_config(nx=400, ny=300, dx=0.005, fc=600e6, npml=10, src_ix=200, src_iy=150,
                              rx_ix_list=[100], rx_iy=150, nt=4000)
        wide = falses(400, 300)
        wide[50:350, 50:250] .= true
        s = checkpoint_schedule(large, wide)
        R, S = 3 * 8 * 301 * 201, GPRADFWI._wave_state_bytes(large)
        @test R * 4000 > 2^28
        @test s.block_size == round(Int, sqrt(4000 * S / R))
    end

    @testset "The reverse sweep stores no field values" begin
        # Enzyme allocates its records of numbers with malloc, outside Julia's heap. A
        # child process traces these allocations (Windows only), so that the bytes of a
        # gradient include every record. On 160 x 130 cells, 750 further steps add the explicit
        # record of the window and less than a hundredth of one field per step beyond
        # it; Enzyme's sweep of the production step, which records the fields, adds more
        # than one field per step.
        if traceable()
            child = joinpath(@__DIR__, "ad_tape_child.jl")
            output = read(`$(Base.julia_cmd()) --startup-file=no --threads=1,0 --project=$(Base.active_project()) $child`, String)
            value(name) = parse(Int, last(split(only(filter(startswith(name * " "), split(output, '\n'))))))
            @test value("traced calls") > 0
            @test value("blocks") == 1
            @test value("record") == 3 * 8 * 100 * 1500
            @test value("half record") == 3 * 8 * 100 * 750
            beyond = (value("bytes") - value("record")) - (value("half bytes") - value("half record"))
            @test 0 <= beyond < 750 * value("field") / 100
            @test value("production bytes") > 200 * value("field")
        else
            @info "Skipping the count of Enzyme's records: the memory trace needs Windows on an x86-64 processor and a C compiler"
            @test_skip false
        end
        # Julia's own allocations do not grow with the steps either: twice the steps in
        # blocks of the same length allocate a few bytes more per step.
        nx, ny = 62, 54
        mask = falses(nx, ny)
        mask[20:50, 15:40] .= true
        bytes = map((60, 120)) do nt
            pb = _window_problem(nx, ny, 5, nt)
            truth = copy(pb.eps)
            truth[mask] .+= 0.3
            obs = run_forward!(pb.cfg, truth, pb.deps, pb.tau, pb.sigma, pb.wave)
            args = (pb.eps[mask], pb.cfg, obs, pb.wave, pb.eps, pb.deps, pb.tau, pb.sigma, mask)
            scratch = Any[]
            checkpointed_gradient(args...; block_size=10, scratch)
            checkpointed_gradient(args...; block_size=10, scratch)
            @allocated checkpointed_gradient(args...; block_size=10, scratch)
        end
        @test (bytes[2] - bytes[1]) / 60 < 400
    end

    @testset "Pole gradients and several poles, $(nx)x$(ny), CPML $p" for (nx, ny, p) in ((24, 20, 0), (24, 20, 1), (31, 27, 5))
        pb = _window_problem(nx, ny, p, 45)
        cfg = pb.cfg
        for npoles in (1, 2)
            medium = MultiPoleDebyeMedium(cat((fill(0.8 / q, nx, ny) for q in 1:npoles)...; dims=3),
                                          cat((fill(0.2e-9 * 10.0^(q - 1), nx, ny) for q in 1:npoles)...; dims=3))
            dc = init_multipole_coeffs(pb.eps, medium, pb.sigma, cfg.dt, nx, ny)
            pol = G._multipole_polarization(dc)
            material = (; dc.ca, dc.cb, dc.cp)
            for (name, mask) in _window_masks(nx, ny, p, (cfg.source.ix, cfg.source.iy))
                # Fields of the multipole window step against `_multipole_step!`.
                reference, profiles = G._wave_workspace(cfg, (nx, ny, npoles))
                state, _ = G._wave_workspace(cfg, (nx, ny, npoles))
                w = G._ad_window(cfg, mask)
                cells = G._ad_window_cells(w)
                record = (; e=zeros(cells), q=zeros(cells), p=zeros(npoles * cells), n=Float64[])
                rows = (; buffer=zeros(nx), work=zeros(nx))
                prof = G._ad_profiles(cfg, profiles)
                G._flush_subnormals() do
                    for n in 1:cfg.nt
                        G._multipole_step!(reference, material, profiles, cfg, pb.wave[n], pol)
                        G._ad_step!(state, material, map(copy, material), pol, prof, cfg, rows, w, record, 0,
                                    pb.wave[n], Val(npoles))
                    end
                end
                @test all(k -> isequal(state[k], reference[k]), keys(reference))
                # Gradient of the multipole method against the Enzyme sweep of `_multipole_step!`.
                truth = copy(pb.eps)
                truth[mask] .+= 0.3
                obs = run_forward_multipole!(cfg, truth, medium, pb.sigma, pb.wave)
                x = pb.eps[mask]
                new = checkpointed_gradient(x, cfg, obs, pb.wave, pb.eps, medium, pb.sigma, mask)
                st, pr = G._wave_workspace(cfg, (nx, ny, npoles))
                old = G._checkpoint_blocks(G._multipole_step!, st, material, pol, pr, cfg, pb.wave, obs,
                                           checkpoint_schedule(cfg; block_size=7, npoles))
                g = zeros(length(x))
                Enzyme.autodiff(Enzyme.Reverse, G._multipole_material_pairing, Enzyme.Active,
                                Enzyme.Duplicated(copy(x), g), Enzyme.Const(pb.eps), Enzyme.Const(medium),
                                Enzyme.Const(pb.sigma), Enzyme.Const(mask), Enzyme.Const(:eps_inf),
                                Enzyme.Const(cfg.dt), Enzyme.Const(old.dmaterial))
                @test new.gradient ≈ g rtol=1e-13
                @test new.misfit ≈ old.misfit rtol=1e-13
                @test new.schedule.record_bytes == 8 * (2 + npoles) * cells * new.schedule.block_size
            end
        end
        # Single pole with c1 and c2 differentiated (`debye_gradient`) against `_wave_step!`.
        dc = G._forward_coefficients(cfg, pb.eps, pb.deps, pb.tau, pb.sigma)
        coefficients = (; dc.ca, dc.cb, dc.cp, dc.c1, dc.c2)
        for (name, mask) in _window_masks(nx, ny, p, (cfg.source.ix, cfg.source.iy))
            any(k -> mask[k] && !(pb.deps[k] > 0 && pb.tau[k] > 0), eachindex(mask)) && continue
            reference, profiles = G._wave_workspace(cfg)
            state, _ = G._wave_workspace(cfg)
            w = G._ad_window(cfg, mask)
            cells = G._ad_window_cells(w)
            record = (; e=zeros(cells), q=zeros(cells), p=zeros(cells), n=zeros(cells))
            rows = (; buffer=zeros(nx), work=zeros(nx))
            G._flush_subnormals() do
                for n in 1:cfg.nt
                    G._wave_step!(reference, coefficients, profiles, cfg, pb.wave[n], coefficients)
                    G._ad_step!(state, coefficients, map(copy, coefficients), nothing, G._ad_profiles(cfg, profiles),
                                cfg, rows, w, record, 0, pb.wave[n], Val(:poles))
                end
            end
            @test all(k -> isequal(state[k], reference[k]), keys(reference))
            truth = copy(pb.eps)
            truth[mask] .+= 0.3
            obs = run_forward!(cfg, truth, pb.deps, pb.tau, pb.sigma, pb.wave)
            new = debye_gradient(cfg, obs, pb.wave, pb.eps, pb.deps, pb.tau, pb.sigma, mask)
            st, pr = G._wave_workspace(cfg)
            old = G._checkpoint_blocks(G._dispersive_step!, st, (; dc.c1, dc.c2, dc.ca, dc.cb, dc.cp), nothing, pr,
                                       cfg, pb.wave, obs, checkpoint_schedule(cfg; block_size=7))
            bars = map(zero, (eps=pb.eps, deps=pb.deps, tau=pb.tau, sigma=pb.sigma))
            Enzyme.autodiff(Enzyme.Reverse, G._debye_pullback, Enzyme.Active,
                            Enzyme.Duplicated(copy(pb.eps), bars.eps), Enzyme.Duplicated(copy(pb.deps), bars.deps),
                            Enzyme.Duplicated(copy(pb.tau), bars.tau), Enzyme.Duplicated(copy(pb.sigma), bars.sigma),
                            Enzyme.Const(cfg.dt), Enzyme.Const(old.dmaterial))
            @test new.gradient.eps_inf ≈ bars.eps[mask] rtol=1e-13
            @test new.gradient.deps ≈ bars.deps[mask] rtol=1e-13
            @test new.gradient.tau ≈ bars.tau[mask] rtol=1e-13
            @test new.gradient.sigma ≈ bars.sigma[mask] rtol=1e-13
            @test new.schedule.record_bytes == 8 * 4 * cells * new.schedule.block_size
        end
    end
end


# A package step that records the layout of each call made outside Enzyme.
struct _LayoutProbe
    seen::Vector{Any}
end
function (p::_LayoutProbe)(state, material, profiles, config, sample, polarization, layout...)
    Enzyme.within_autodiff() || push!(p.seen, layout)
    return GPRADFWI._wave_step!(state, material, profiles, config, sample, polarization, layout...)
end
GPRADFWI._native_layout(::_LayoutProbe) = GPRADFWI._native_layout(GPRADFWI._wave_step!)

@testset "The boundary pass of the block sweep steps as the forward solver does" begin
    G = GPRADFWI
    @test G._native_layout(G._wave_step!) === G._native_layout(G._multipole_step!) ===
          G._native_layout(G._dispersive_step!) === (G._ROWS,)
    @test G._native_layout((args...) -> nothing) === ()
    pb = _window_problem(24, 20, 3, 30)
    cfg = pb.cfg
    dc = G._forward_coefficients(cfg, pb.eps, pb.deps, pb.tau, pb.sigma)
    material, polarization = (; dc.ca, dc.cb, dc.cp), (; dc.c1, dc.c2)
    obs = run_forward!(cfg, pb.eps .+ 0.2, pb.deps, pb.tau, pb.sigma, pb.wave)
    schedule = checkpoint_schedule(cfg; block_size=7)
    @test schedule.checkpoints > 1
    probe = _LayoutProbe(Any[])
    state, profiles = G._wave_workspace(cfg)
    sweep = G._checkpoint_blocks(probe, state, material, polarization, profiles, cfg, pb.wave, obs, schedule)
    # Up to the start of the last block, every step runs outside Enzyme.
    @test length(probe.seen) == schedule.checkpoints * schedule.block_size
    @test all(==((G._ROWS,)), probe.seen)
    state, profiles = G._wave_workspace(cfg)
    reference = G._checkpoint_blocks(G._wave_step!, state, material, polarization, profiles, cfg, pb.wave, obs, schedule)
    @test sweep.misfit ≈ reference.misfit rtol=1e-14
    @test all(k -> isapprox(sweep.dmaterial[k], reference.dmaterial[k]; rtol=1e-13), keys(reference.dmaterial))
end
