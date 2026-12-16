using Test, LinearAlgebra, Random, GPRADFWI

# The memory trace of examples/memory_count.jl (as in test_ad_step.jl, which defines it first in the suite).
@isdefined(traceable) || @eval traceable() = Sys.iswindows() && Sys.ARCH === :x86_64 && !isnothing(Sys.which(get(ENV, "GPR_CC", "gcc")))

# A 3D problem with voxel permittivity, `np` poles and a window of the given kind.
function _window3_problem(dims, npml, np, kind; nt=40, component=:Ey, rng=Xoshiro(11))
    grid = YeeGrid3D(dims...; spacing=(0.010, 0.012, 0.009), npml)
    nx, ny, nz = dims
    ei = 4.0 .+ 0.2 .* rand(rng, nx, ny, nz)
    strengths = np == 1 ? 1.5 : (1.5, 0.6)
    times = np == 1 ? 0.3e-9 : (0.3e-9, 2.0e-9)
    model = DebyeModel3D(ei, 0.005; strengths, relaxation_times=times)
    mask = falses(dims)
    c = dims .÷ 2
    if kind === :interior
        mask[c[1]-2:c[1]+1, c[2]-1:c[2]+2, c[3]-1:c[3]+1] .= true
    elseif kind === :strips
        mask[2:npml[1]+2, 2:ny-1, c[3]-1:c[3]] .= true       # across the low x-layer
        mask[c[1], ny-npml[2]-1:ny-1, 2:npml[3]+2] .= true   # into the high y- and low z-layers
    elseif kind === :all
        mask .= true
    end
    source = YeePoint3D(c[1] - 3, c[2], c[3], component)
    rx = [source, YeePoint3D(c[1] + 2, c[2], c[3], :Ex), YeePoint3D(c[1], c[2] + 2, c[3] - 1, :Ez),
          YeePoint3D(c[1], c[2], c[3] + 1, :Hy)]
    t = collect(0:nt-1)
    wave = 1e-6 .* exp.(-((t .- 8) ./ 3) .^ 2) .* cos.(0.45 .* (t .- 8))
    truth = copy(ei)
    truth[mask] .+= 0.25
    obs = forward3d(grid, DebyeModel3D(truth, 0.005; strengths, relaxation_times=times), source, rx, wave)
    return (; grid, model, mask, source, rx, wave, obs)
end

@testset "Window time step of the 3D reverse sweep" begin
    G = GPRADFWI
    cases = (((14, 12, 11), (3, 3, 2), 1, :interior, :Ey), ((15, 13, 12), (3, 0, 2), 2, :strips, :Ex),
             ((12, 11, 10), (1, 1, 1), 1, :all, :Ez), ((16, 14, 12), (4, 2, 3), 2, :interior, :Ez))

    @testset "Fields of $(dims), CPML $npml, $np pole(s), $kind window, $component source" for
            (dims, npml, np, kind, component) in cases, poles in (false, true)
        q = _window3_problem(dims, npml, np, kind; component)
        ctx = G._yee3_prepare(q.grid, q.model, nothing, Float64)
        reference = G._yee3_state(ctx.backend, ctx.g, np, Float64)
        state = G._yee3_state(ctx.backend, ctx.g, np, Float64)
        src, points = G._r3_inputs(q.grid, q.source, q.rx, q.wave, q.obs)
        current = G._yee3_density(q.wave, prod(q.grid.spacing), Float64)
        amp, pol = (; ctx.dc.ca, ctx.dc.cb, ctx.dc.cp), (; ctx.dc.c1, ctx.dc.c0, ctx.dc.c2)
        fixed = (; map(copy, amp)..., pol=poles ? map(copy, pol) : nothing)
        window = G._ad3_window(q.grid, G._r3_mask_cells(q.grid, q.mask))
        nt, len = length(current), 3 * window.cells * length(current)
        record = (; e=zeros(len), f=zeros(len), q=zeros(len * np), n=zeros(poles ? len : 0))
        rows = (; buffer=zeros(dims[1]), work=zeros(dims[1]), old=zeros(dims[1]))
        G._flush_subnormals() do
            for n in 1:nt
                G._yee3_native_step!(reference, ctx.dc, ctx.profiles, ctx.g, src, current[n])
            end
            G._ad3_window_block!(state, amp, pol, rows, fixed, ctx.profiles, ctx.g, src,
                                 G._ad3_receivers(ctx.g.n, points), current,
                                 Matrix(q.obs), window, record, Val(poles), 1, nt, zeros(2), nothing)
        end
        for group in (:E, :H, :Q, :psiE, :psiH)
            @test all(map(isequal, getproperty(state, group), getproperty(reference, group)))
        end
    end

    @testset "Gradients of $(dims), CPML $npml, $np pole(s), $kind window" for
            (dims, npml, np, kind, component) in cases
        q = _window3_problem(dims, npml, np, kind; component)
        for poles in (false, true)
            hand = gradient3d(q.grid, q.model, q.source, q.rx, q.wave, q.obs; q.mask, pole_gradients=poles)
            for (block, segment) in ((nothing, nothing), (40, nothing), (7, nothing), (3, 12))
                ad = ad_gradient3d(q.grid, q.model, q.source, q.rx, q.wave, q.obs; q.mask, pole_gradients=poles,
                                   block_size=block, segment_size=segment)
                check(a, b) = (@test norm(a - b) <= 3e-11 * norm(b))
                check(ad.gradient.eps_inf, hand.gradient.eps_inf)
                check(ad.gradient.sigma, hand.gradient.sigma)
                if poles
                    foreach(check, ad.gradient.strengths, hand.gradient.strengths)
                    foreach(check, ad.gradient.relaxation_times, hand.gradient.relaxation_times)
                end
                @test ad.misfit ≈ hand.misfit rtol=1e-12
                w = G._ad3_window(q.grid, G._r3_mask_cells(q.grid, q.mask))
                @test ad.stats.record_bytes == 8 * 3 * (2 + np + poles) * w.cells * ad.stats.block_size
            end
        end
    end

    @testset "The 3D reverse sweep stores no field values" begin
        # As in 2D (test_ad_step.jl), a child process counts the bytes of gradients of 300
        # and 150 steps on 40 x 36 x 32 cells, on a small window and on one of 18 x 18 x 18
        # voxels, and of the Enzyme sweep of the native step over 60 steps. Beyond the record,
        # the 150 further steps add less than a hundredth of one field per step on both
        # windows; Enzyme stored the constant coefficients of every window edge and step
        # (350 kB per step on the larger window) while `_ad3_e_active!` read each of them twice.
        if !traceable()
            @info "Skipping the count of Enzyme's 3D records: the memory trace needs Windows on an x86-64 processor and a C compiler"
            @test_skip false
        else
            child = joinpath(@__DIR__, "ad_tape3d_child.jl")
            output = read(`$(Base.julia_cmd()) --startup-file=no --threads=1,0 --project=$(Base.active_project()) $child`, String)
            value(name) = parse(Int, last(split(only(filter(startswith(name * " "), split(output, '\n'))))))
            @test value("traced calls") > 0
            for name in ("", "large ")
                @test value(name * "blocks") == 1
                beyond = (value(name * "bytes") - value(name * "record")) -
                         (value(name * "half bytes") - value(name * "half record"))
                @test 0 <= beyond < 150 * value("field") / 100
            end
            # The native sweep records more than one field per step, and per step the window
            # sweep allocates less than a twentieth of it.
            @test value("native bytes") > 60 * value("field")
            @test 20 * value("bytes") / 300 < value("native bytes") / 60
        end
    end

    @testset "Allocations per receiver and step" begin
        # Dense Float64 observations are borrowed. Enzyme keeps its one value per
        # sample outside Julia's heap.
        # Read as index tuples through `_yee3_read`, the receivers made Enzyme allocate
        # 56 bytes in all. The differences between 60 and 30 steps and between 41
        # receivers of all six components and one leave only these terms.
        dims = (14, 12, 11)
        grid = YeeGrid3D(dims...; spacing=(0.010, 0.012, 0.009), npml=(3, 3, 2))
        model = DebyeModel3D(4.0, 0.005; strengths=1.5, relaxation_times=0.3e-9)
        mask = falses(dims)
        mask[6:8, 5:7, 5:7] .= true
        source = YeePoint3D(4, 6, 6, :Ey)
        points = [YeePoint3D(i, j, k, c) for k in 3:9 for j in 3:9 for i in 3:11 for c in (:Hz, :Ex, :Hy, :Ey, :Hx, :Ez)]
        function bytes(nrx, nt)
            t = collect(0:nt-1)
            wave = 1e-6 .* exp.(-((t .- 8) ./ 3) .^ 2) .* cos.(0.45 .* (t .- 8))
            args = (grid, model, source, points[1:nrx], wave, zeros(nt, nrx))
            ad_gradient3d(args...; mask)
            return minimum(@allocated(ad_gradient3d(args...; mask)) for _ in 1:3)
        end
        per_step(nrx) = (bytes(nrx, 60) - bytes(nrx, 30)) / 30
        @test (per_step(41) - per_step(1)) / 40 < 4
    end
end
include("test_window_source.jl")
