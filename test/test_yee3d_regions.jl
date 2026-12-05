# The native CPU step advances each field component over rectangular regions.
# The device kernels apply the same update edge by edge with position tests.
# The two must agree bit for bit, with and without an impressed current, for
# every coefficient storage, pole count and CPML layout.
function _node_loop_step!(s, dc, profiles, g, source, amplitude)
    for k in 1:g.n[3], j in 1:g.n[2], i in 1:g.n[1]
        GPRADFWI._yee3_hnode!(s, profiles, g, i, j, k)
    end
    for k in 1:g.n[3], j in 1:g.n[2], i in 1:g.n[1]
        GPRADFWI._yee3_enode!(s, dc, profiles, g, source, amplitude, i, j, k)
    end
    return nothing
end

function _random_yee_state!(state, g, rng)
    for c in 1:3, I in CartesianIndices(state.E[c])
        i, j, k = Tuple(I)
        state.E[c][I] = GPRADFWI._yee3_eactive(Val(c), i, j, k, g.n) ? randn(rng) : 0.0
        state.H[c][I] = GPRADFWI._yee3_hactive(Val(c), i, j, k, g.n) ? randn(rng) : 0.0
    end
    return state
end

_same_state(a, b) = all(all(x == y for (x, y) in zip(ga, gb)) for (ga, gb) in zip(a, b))
function _region_loop_case(npml, npoles, storage)
    rng = MersenneTwister(11)
    grid = YeeGrid3D(17, 14, 13; spacing=(.012, .010, .011), npml, kappa_max=3, alpha_max=0.02)
    shape = size(grid)
    poles(f) = ntuple(f, npoles)
    model = if storage === :voxel
        DebyeModel3D(3 .+ rand(rng, shape...), 0.01 .* rand(rng, shape...);
                     strengths=poles(_ -> 1 .+ rand(rng, shape...)),
                     relaxation_times=poles(q -> (0.2e-9 * q) .* (1 .+ rand(rng, shape...))))
    elseif storage === :table
        eps_inf = fill(4.0, shape)
        eps_inf[6:10, 5:9, 4:8] .= 9.0
        DebyeModel3D(eps_inf, 0.004; strengths=poles(q -> 1.0 + q),
                     relaxation_times=poles(q -> 0.3e-9 * q))
    else
        DebyeModel3D(4.0, 0.004; strengths=poles(q -> 1.0 + q),
                     relaxation_times=poles(q -> 0.3e-9 * q))
    end
    ctx = GPRADFWI._yee3_prepare(grid, model, nothing, Float64; compact=storage !== :voxel)
    nodes = _random_yee_state!(GPRADFWI._yee3_state(ctx.backend, ctx.g, npoles, Float64), ctx.g, rng)
    serial, threaded = deepcopy(nodes), deepcopy(nodes)
    source = (6, 7, 5, 2)
    advance!(amplitude) = begin
        _node_loop_step!(nodes, ctx.dc, ctx.profiles, ctx.g, source, amplitude)
        GPRADFWI._yee3_native_step!(serial, ctx.dc, ctx.profiles, ctx.g, source, amplitude)
        GPRADFWI._yee3_threaded_step!(threaded, ctx.dc, ctx.profiles, ctx.g, source, amplitude)
    end
    foreach(_ -> advance!(0.0), 1:30)
    sourceless = _same_state(nodes, serial) && _same_state(nodes, threaded)
    foreach(n -> advance!(1e3 * sin(0.3n)), 1:30)
    return sourceless, _same_state(nodes, serial) && _same_state(nodes, threaded)
end

@testset "Region loops reproduce the edge-by-edge 3D update" begin
    for storage in (:voxel, :table, :uniform), npoles in 0:2, npml in (0, 3, (3, 0, 2), (1, 4, 2))
        sourceless, driven = _region_loop_case(npml, npoles, storage)
        @test sourceless
        @test driven
    end
    # A source edge inside two CPML strips exercises the restored memories.
    grid = YeeGrid3D(15, 14, 13; spacing=.01, npml=4, kappa_max=3, alpha_max=0.02)
    model = DebyeModel3D(4.0, 0.004; strengths=(1.5,), relaxation_times=(0.3e-9,))
    ctx = GPRADFWI._yee3_prepare(grid, model, nothing, Float64; compact=true)
    rng = MersenneTwister(5)
    for source in ((3, 2, 12, 1), (2, 6, 3, 2), (13, 3, 6, 3))
        nodes = _random_yee_state!(GPRADFWI._yee3_state(ctx.backend, ctx.g, 1, Float64), ctx.g, rng)
        serial = deepcopy(nodes)
        for n in 1:25
            amplitude = 1e3 * cos(0.4n)
            _node_loop_step!(nodes, ctx.dc, ctx.profiles, ctx.g, source, amplitude)
            GPRADFWI._yee3_native_step!(serial, ctx.dc, ctx.profiles, ctx.g, source, amplitude)
        end
        @test _same_state(nodes, serial)
    end
end
