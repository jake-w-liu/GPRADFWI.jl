module TestBenchmarkSplit

using Test
include(joinpath(@__DIR__, "..", "examples", "benchmark_split.jl"))

@testset "2D timing controls preserve the native first arrival" begin
    # At this spacing the last magnetic update is subnormal in Float64.
    cfg = create_config(nx=214, ny=11, dx=.005, fc=500e6, npml=4, nt=204,
                        src_ix=6, src_iy=6, rx_iy=6, rx_ix_list=[209])
    e = fill(16., cfg.nx, cfg.ny)
    z = zero(e)
    mask = falses(size(e))
    mask[209,6] = true
    wave = [1e-3; zeros(cfg.nt-1)]
    q = (; cfg, e, d=z, t=z, s=z, mask, x=e[mask], wave)
    expected = last(run_forward!(cfg, e, z, z, z, wave))
    @test abs(expected) > floatmin(Float64)
    @test forward_with(GPRADFWI._wave_step!, q).Ez[209,6] == expected
    a = split_arguments(q)
    split_steps!(a, q)
    @test a.state.Ez[209,6] == expected
end

@testset "The isolated step writes a full record at every time" begin
    cfg = create_config(nx=14, ny=12, dx=0.01, fc=650e6, npml=2, nt=8,
                        src_ix=6, src_iy=5, rx_ix_list=[6], rx_iy=5)
    e, d, t, s = map(v -> fill(v, cfg.nx, cfg.ny), (4.0, 1.5, 0.3e-9, 0.006))
    mask = falses(size(e))
    mask[6:8,5:6] .= true
    q = (; cfg, e, d, t, s, mask, x=e[mask], wave=[1e-4; zeros(cfg.nt-1)])
    a, b = split_arguments(q), split_arguments(q)
    foreach(v -> fill!(v, NaN), a.record)
    split_steps!(a, q)
    for values in (a.record.e, a.record.q, a.record.p)
        @test length(values) == count(mask) * cfg.nt
        @test all(isfinite, values)
    end
    GPRADFWI._field_mode_2d(cfg.dt) do
        GPRADFWI._ad_block_loss!(b.state, b.material, b.rows, b.fixed, b.polarization, b.prof,
                                 cfg, q.wave, zeros(cfg.nt, 1), b.window, b.record, b.receivers,
                                 1, cfg.nt, b.parts, Val(:single))
    end
    @test a.record == b.record
    @test a.state == b.state
end

# Local to this module. Subtracting the worker's share (at most one processor)
# leaves the first two samples over the limit and the third within it.
const events = Symbol[]
const busy = [4.0, 4.0, 2.0]
wait_for_quiet(::Float64; kwargs...) = push!(events, :wait)
busy_processors(::NamedTuple, ::NamedTuple) = popfirst!(busy)

@testset "Split AD reverse retries" begin
    function prepare()
        push!(events, :forward)
    end
    function consume()
        push!(events, :reverse)
        return count(==(:forward), events)
    end
    parts = (; ad_forward=prepare, ad_reverse=consume)
    prepare()  # The accepted forward of this repetition.
    run, load = withenv("GPR_BENCH_MAX_OTHER_LOAD" => "2") do
        timed_split_part(parts, :ad_reverse)
    end
    @test events == repeat([:forward, :wait, :reverse], 3)
    @test run.value == 3
    @test 1 <= load <= 2
    @test isempty(busy)
end

end
