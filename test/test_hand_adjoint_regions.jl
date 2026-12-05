using Test, LinearAlgebra, Random, GPRADFWI

# The reverse sweep of the hand adjoint runs as rectangular region loops over
# the interior, the four CPML strips and the four corners. Here every interior
# node is a parameter, so each cell of each strip and corner has its own
# gradient entry, and receivers inside the layers drive the adjoint CPML
# memories directly. The oracle is reverse-mode AD of the forward solver.
function _hand_region_problem(nx, ny, p, nt)
    base = create_config(nx=nx, ny=ny, dx=0.01, fc=600e6, npml=p, nt=nt,
                         src_ix=cld(nx, 2), src_iy=cld(ny, 2), rx_iy=2, rx_ix_list=[2])
    cx, cy = base.source.ix, base.source.iy
    # Two corners (one of them on two channels), the four layers, the source cell.
    rx = [(2, 2), (nx - 1, ny - 1), (nx - 1, ny - 1), (2, cy), (nx - 1, cy), (cx, 2),
          (cx, ny - 1), (cx, cy)]
    # Rectangular cells separate the x- and y-factors of the update.
    config = FDTDConfig(nx, ny, base.dx, 1.25 * base.dy, base.dt, nt, base.cpml,
                        base.source, first.(rx), last.(rx))
    rng = MersenneTwister(20261205)
    e = 3.0 .+ rand(rng, nx, ny)
    d = 0.8 .+ rand(rng, nx, ny)
    t = 0.3e-9 .* (1.0 .+ rand(rng, nx, ny))
    s = 0.003 .* (1.0 .+ rand(rng, nx, ny))
    t[2, 2] = 0.0                    # instantaneous pole in a corner
    d[nx-1, 2] = 0.0                 # no dispersion in another corner
    mask = falses(nx, ny)
    mask[2:nx-1, 2:ny-1] .= true
    wave = zeros(nt)
    wave[1:4] .= (1e-3, -6e-4, 2e-4, 5e-5)
    obs = run_forward!(config, e .+ 0.4 .* rand(rng, nx, ny), d, t,
                       s .+ 0.001 .* rand(rng, nx, ny), wave)
    return (; config, obs, wave, e, d, t, s, mask)
end

# Positions, in mask order, of the interior nodes of the nine regions formed
# by the low layer, the middle and the high layer along each axis.
function _hand_region_blocks(nx, ny, p)
    side(i, n) = i <= p ? 1 : i > n - p ? 3 : 2
    nodes = [(i, j) for j in 2:ny-1 for i in 2:nx-1]
    blocks = [findall(c -> side(c[1], nx) == a && side(c[2], ny) == b, nodes)
              for a in 1:3 for b in 1:3]
    return filter(!isempty, blocks)
end

# Every CPML memory of the forward solve is excited in each third of its strip.
function _hand_layers_active(tape, nx, ny, p)
    thirds(n) = filter(!isempty, (2:p, p+1:n-p, n-p+1:n-1))
    along_y = (tape.psi_ezx_x1, tape.psi_ezx_x2, tape.psi_hyx_x1, tape.psi_hyx_x2)
    along_x = (tape.psi_ezy_y1, tape.psi_ezy_y2, tape.psi_hxy_y1, tape.psi_hxy_y2)
    return all(any(!iszero, view(a, :, r, :)) for a in along_y for r in thirds(ny)) &&
           all(any(!iszero, view(a, r, :, :)) for a in along_x for r in thirds(nx))
end

@testset "Region loops of the hand adjoint against reverse-mode AD" begin
    # Layers with an interior between them and four corners; no layer; a
    # width-one layer, which has magnetic memories only; layers one node apart
    # along x; layers that touch along x, which the cell-by-cell sweep handles.
    for (nx, ny, p, nt) in ((16, 14, 3, 64), (10, 8, 0, 40), (11, 9, 1, 40),
                            (8, 12, 3, 48), (9, 11, 4, 48))
        (; config, obs, wave, e, d, t, s, mask) = _hand_region_problem(nx, ny, p, nt)
        args = (config, obs, wave, e, d, t, s)
        x = vec(permutedims(hcat(e[mask], s[mask])))
        hand = hand_adjoint_gradient(x, args..., mask, :both; return_value=true)
        ad = checkpointed_gradient(x, args..., mask, :both)
        @test hand.misfit ≈ ad.misfit rtol=1e-13
        # Both gradients are rounded sums of the same terms; the observed
        # differences are below 1e-13 of the norm of a region.
        for parameter in (1, 2), block in _hand_region_blocks(nx, ny, p)
            entries = 2 .* block .- (2 - parameter)
            @test norm(hand.gradient[entries] - ad.gradient[entries]) <=
                  1e-12 * norm(ad.gradient[entries])
        end

        # One parameter alone gives the same sums as the joint gradient.
        geps, gsig = hand.gradient[1:2:end], hand.gradient[2:2:end]
        @test hand_adjoint_gradient(e[mask], args..., mask, :eps_inf) == geps
        @test hand_adjoint_gradient(s[mask], args..., mask, :sigma) == gsig

        # A scattered selection stores and sums the same cells in short runs.
        rng = MersenneTwister(nx + 100ny)
        ragged = mask .& (rand(rng, nx, ny) .< 0.4)
        ragged[2, 2] = ragged[nx-1, ny-1] = true
        positions = cumsum(vec(mask))[findall(vec(ragged))]
        part = hand_adjoint_gradient(vec(permutedims(hcat(e[ragged], s[ragged]))),
                                     args..., ragged, :both)
        @test part[1:2:end] == geps[positions]
        @test part[2:2:end] == gsig[positions]

        # The store-all path sums over every node from its own forward solve.
        full = hand_adjoint_gradient(x, args..., mask, :both; diagnostics=true)
        @test full.gradient_map.eps_inf[mask] ≈ geps rtol=1e-12
        @test full.gradient_map.sigma[mask] ≈ gsig rtol=1e-12
        @test all(iszero, full.gradient_map.eps_inf[.!mask])
        @test all(iszero, full.gradient_map.sigma[.!mask])
        @test full.gradient[1:2:end] == full.gradient_map.eps_inf[mask]
        p >= 2 && @test _hand_layers_active(full.tape, nx, ny, p)
    end
end
