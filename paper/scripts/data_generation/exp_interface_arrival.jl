# Arrival of the reflection from the layer interface of the primary scene (Section 3.4).
# Forward solves of the true host model with and without its interface (the upper layer
# continued to the bottom of the grid) for the five shots of the primary acquisition, on a
# record three times the 12 ns of the inversions. The difference of the two gathers is the
# reflection from the interface. For every shot and receiver the table gives the energy of
# the reflection inside the record of the inversions, within two records and in the whole
# long record, the time of its largest absolute value, the time at which it first reaches a
# tenth of that value, and the energy of the host data inside the record of the inversions.
# A sample n of a gather lies at the time n*dt, the end of its Yee update.
#   julia +1.13.5 --project=$GPR_PACKAGE exp_interface_arrival.jl
include("common.jl")
ctx = Primary.build_full_domain_context()
host = Primary.build_initial_model(ctx)
# The host without its interface: every row below the interface takes the material of the
# lowest row of the upper layer.
flat = map(copy, host)
for a in flat, j in ctx.layer2_top:ctx.ny
    a[:, j] .= a[:, ctx.layer1_bot]
end
# The two models agree above the interface and differ below it in all four properties.
for (a, b) in zip(flat, host)
    a[:, 1:ctx.layer1_bot] == b[:, 1:ctx.layer1_bot] && all(a[:, ctx.layer2_top:end] .!= b[:, ctx.layer2_top:end]) ||
        error("the models with and without the interface differ elsewhere than below it")
end
const LONG = 3   # records of the inversions in the long record
rows = NamedTuple[]
for (k, c) in enumerate(ctx.configs)
    long = create_config(nx=c.nx, ny=c.ny, dx=c.dx, fc=c.source.fc, npml=c.cpml.npml, src_ix=c.source.ix,
                         src_iy=c.source.iy, rx_iy=first(c.rx_iy), rx_ix_list=c.rx_ix, nt=LONG * c.nt)
    long.dt == c.dt || error("the long record has another time step")
    wave = create_source(long)
    wave[1:c.nt] == ctx.src_waveforms[k] || error("the long record has another source")
    with, without = run_forward!(long, host..., wave), run_forward!(long, flat..., wave)
    # The long record begins with the gather of the inversions, bit for bit.
    with[1:c.nt, :] == run_forward!(c, host..., ctx.src_waveforms[k]) ||
        error("the long record does not begin with the gather of the inversions")
    reflection = with .- without
    # A step moves a signal by at most one cell, so the receivers see nothing of the interface
    # before a signal could reach it from the antenna row and return.
    earliest = 2 * (ctx.layer2_top - first(c.rx_iy))
    all(iszero, view(reflection, 1:earliest, :)) || error("the difference of the gathers begins before any arrival from the interface")
    any(!iszero, reflection) || error("the interface reflects nothing")
    nt, dt = c.nt, c.dt
    nearest = minimum(abs.(c.rx_ix .- c.source.ix))
    for (q, ix) in enumerate(c.rx_ix)
        r = view(reflection, :, q)
        peak = argmax(abs.(r))
        push!(rows, (; shot=k, source_x_m=cell_x(ctx, c.source.ix), receiver_x_m=cell_x(ctx, ix),
                       offset_m=(ix - c.source.ix) * ctx.grid_dx, nearest=abs(ix - c.source.ix) == nearest,
                       energy_in_record_V2s_per_m2=dt * sum(abs2, view(r, 1:nt)),
                       energy_two_records_V2s_per_m2=dt * sum(abs2, view(r, 1:2nt)),
                       energy_long_record_V2s_per_m2=dt * sum(abs2, r),
                       peak_time_ns=1e9 * peak * dt,
                       onset_time_ns=1e9 * findfirst(>=(0.1 * abs(r[peak])), abs.(r)) * dt,
                       data_energy_in_record_V2s_per_m2=dt * sum(abs2, view(with, 1:nt, q))))
    end
end
c = first(ctx.configs)
write_rows(joinpath(DATA, "interface_arrival.csv"), rows;
           comment=provenance() * "; record of the inversions $(c.nt) steps of $(c.dt) s, long record $(LONG * c.nt) steps; " *
                   "interface at depth $(cell_depth(ctx, ctx.layer2_top)) m, antennas at depth $(round(cell_depth(ctx, first(c.rx_iy)) + ctx.grid_dx / 2; digits=6)) m")
inside = sum(r.energy_in_record_V2s_per_m2 for r in rows)
println("share of the reflection energy inside the record: ", inside / sum(r.energy_long_record_V2s_per_m2 for r in rows))
println("peak times at the nearest receivers (ns): ", [r.peak_time_ns for r in rows if r.nearest])
