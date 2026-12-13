# Enzyme's record of a time step: the bytes that its reverse sweep stores per cell and step.
# Enzyme keeps this record outside Julia's heap, so the allocation counter of Julia does not
# see it; the measure is the rise of the resident memory of the process during one gradient,
# sampled every millisecond on a thread of its own, the method of the package's tests
# (test/ad_tape_child_sampler.jl). Every case runs in a fresh process started with
# --threads=1,1 and compiles on a small problem of the same types first, so that the rise is
# the record of the measured gradient and memory freed by one case cannot hide the next.
#
# (a) A minimal 1D Yee loop, H[i] += (E[i+1] - E[i])/2 and E[i] = ca[i]E[i] + cb[i](H[i] - H[i-1]),
#     with two read-only coefficient arrays and the source amplitude as the active input. Its
#     reverse sweep needs ca and cb at every cell and step and no field value. The cases read
#     the coefficients
#       index  by ordinary array indexing, as the time step of the forward solver reads them;
#       ld     through the package's load `_ld` (src/ad_step.jl), which carries no mark;
#       ldc    through the package's load `_ldc`, whose mark !enzyme_nocache makes Enzyme read
#              the array again in the reverse sweep instead of storing it;
#       tuple  by ordinary indexing of immutable tuples, which no store of the loop can change.
#     The fields start at zero and the loop is linear, so the misfit L of a source amplitude a is
#     a^2 L(1) and its derivative at a = 1 is 2 L(1), the oracle of every case.
# (b) The 2D time step of the forward solver as it stands (`_wave_step!`, region loops) on the
#     primary problem (host model, centre shot), one reverse sweep over all steps of the block
#     loss of the package (`_wave_block_loss!`, called as `_checkpoint_blocks` calls it), with the
#     coefficients ca, cb and cp of every cell active (as the package differentiates this step)
#     or constant. The polarization coefficients are constant in both cases.
#   julia +1.13.5 --project=$GPR_PACKAGE exp_enzyme_record.jl
include("common.jl")
using Enzyme, Serialization
const G = GPRADFWI
include(joinpath(PKG, "test", "ad_tape_child_sampler.jl"))

# ---------------------------------------------------------------- (a) minimal loop
const CELLS, STEPS = 1024, 25_000
pulse(t) = exp(-((t - 40) / 10)^2)

@noinline function h_index!(H, E, n)
    @inbounds for i in 1:n-1
        H[i] += 0.5 * (E[i+1] - E[i])
    end
    return nothing
end
@noinline function e_index!(E, H, ca, cb, n)
    @inbounds for i in 2:n-1
        E[i] = ca[i] * E[i] + cb[i] * (H[i] - H[i-1])
    end
    return nothing
end
function loss_index(amp, E, H, ca, cb, nt)
    n = length(E)
    s = 0.0
    for t in 1:nt
        @inbounds E[n ÷ 2] += amp * pulse(t)
        h_index!(H, E, n)
        e_index!(E, H, ca, cb, n)
        @inbounds s += E[n ÷ 2 + 7]^2
    end
    return s
end

# The same loop through the package's loads and stores (zero-based offsets).
@noinline function h_ptr!(mH, pH, mE, pE, n)
    for k in 0:n-2
        G._st(mH, pH, k, G._ld(mH, pH, k) + 0.5 * (G._ld(mE, pE, k + 1) - G._ld(mE, pE, k)))
    end
    return nothing
end
@inline coefficient(::Val{true}, m, p, k) = G._ldc(m, p, k)
@inline coefficient(::Val{false}, m, p, k) = G._ld(m, p, k)
@noinline function e_ptr!(mark, mE, pE, mH, pH, ma, pa, mb, pb, n)
    for k in 1:n-2
        G._st(mE, pE, k, coefficient(mark, ma, pa, k) * G._ld(mE, pE, k) +
                         coefficient(mark, mb, pb, k) * (G._ld(mH, pH, k) - G._ld(mH, pH, k - 1)))
    end
    return nothing
end
function loss_ptr(amp, E, H, ca, cb, nt, mark)
    n = length(E)
    (mE, pE), (mH, pH), (ma, pa), (mb, pb) = G._parts(E), G._parts(H), G._parts(ca), G._parts(cb)
    s = 0.0
    for t in 1:nt
        G._st(mE, pE, n ÷ 2 - 1, G._ld(mE, pE, n ÷ 2 - 1) + amp * pulse(t))
        h_ptr!(mH, pH, mE, pE, n)
        e_ptr!(mark, mE, pE, mH, pH, ma, pa, mb, pb, n)
        s += G._ld(mE, pE, n ÷ 2 + 6)^2
    end
    return s
end

function minimal(variant)
    ca, cb = [0.99 - 1e-6 * i for i in 1:CELLS], [0.5 + 1e-6 * i for i in 1:CELLS]
    coefficients = variant == "tuple" ? (Tuple(ca), Tuple(cb)) : (ca, cb)
    f = variant in ("index", "tuple") ? loss_index : loss_ptr
    mark = variant == "ld" ? (Val(false),) : variant == "ldc" ? (Val(true),) : ()
    derivative(steps) = autodiff(Reverse, f, Active, Active(1.0), Duplicated(zeros(CELLS), zeros(CELLS)),
                                 Duplicated(zeros(CELLS), zeros(CELLS)), Const(coefficients[1]), Const(coefficients[2]),
                                 Const(steps), map(Const, mark)...)[1][1]
    value(steps) = f(1.0, zeros(CELLS), zeros(CELLS), coefficients..., steps, mark...)
    derivative(3); value(3)
    result = Ref(NaN)
    rise = rise_during(() -> (result[] = derivative(STEPS)))
    loss = value(STEPS)
    return (; experiment="minimal_loop", variant, coefficient_arrays=2, cells=CELLS, steps=STEPS, rise_bytes=rise,
              loss, derivative=result[], derivative_relative_error=abs(result[] - 2loss) / (2loss))
end

# ---------------------------------------------------------------- (b) the step as it stands
"The coefficients, workspace and shadows of one shot of the forward solver."
function sweep_problem(cfg, obs, wave, e, d, t, s)
    dc = G._forward_coefficients(cfg, e, d, t, s)
    state, profiles = G._wave_workspace(cfg)
    material = (; dc.ca, dc.cb, dc.cp)
    return (; cfg, obs, wave, state, profiles, material, polarization=(; dc.c1, dc.c2),
              dstate=map(zero, state), dmaterial=map(zero, material), parts=zeros(2))
end
"One reverse sweep over all steps from the zero state, with active or constant coefficients."
function sweep!(q, active)
    foreach(a -> fill!(a, 0.0), q.state)
    foreach(a -> fill!(a, 0.0), q.dstate)
    foreach(a -> fill!(a, 0.0), q.dmaterial)
    material = active ? Duplicated(q.material, q.dmaterial) : Const(q.material)
    G._field_mode_2d(q.cfg.dt) do
        autodiff(Reverse, G._wave_block_loss!, Active, Const(G._wave_step!), Duplicated(q.state, q.dstate), material,
                 Const(q.polarization), Const(q.profiles), Const(q.cfg), Const(q.wave), Const(q.obs), Const(1),
                 Const(q.cfg.nt), Const(q.parts))
    end
    return nothing
end

function package_step(variant)
    active = variant == "active"
    ctx = Primary.build_full_domain_context()
    e, d, t, s = Primary.build_initial_model(ctx)
    shot = cld(length(ctx.configs), 2)
    cfg = ctx.configs[shot]
    # Compile on the smallest grid that holds the CPML, with the types of the measured problem.
    npml = cfg.cpml.npml
    n = 2npml + 12
    small = create_config(nx=n, ny=n, dx=cfg.dx, npml=npml, fc=cfg.source.fc, src_ix=n ÷ 2, src_iy=npml + 3,
                          rx_iy=npml + 3, rx_ix_list=[n ÷ 2 - 2, n ÷ 2 + 2], nt=12)
    constant(a) = fill(first(a[ctx.param_mask]), n, n)
    sweep!(sweep_problem(small, zeros(12, 2), create_source(small), constant(e), constant(d), constant(t), constant(s)), active)
    q = sweep_problem(cfg, ctx.obs_datas_clean[shot], ctx.src_waveforms[shot], e, d, t, s)
    GC.gc()
    rise = rise_during(() -> sweep!(q, active))
    material_gradient = active ? sum(a -> sum(abs, a), q.dmaterial) : NaN
    active && !(isfinite(material_gradient) && material_gradient > 0) && error("the coefficient gradient is zero or not finite")
    return (; experiment="package_step", variant, coefficient_arrays=5, cells=cfg.nx * cfg.ny, steps=cfg.nt, rise_bytes=rise,
              loss=sum(q.parts), derivative=sum(abs, q.dstate.Ez), derivative_relative_error=NaN)
end

# ---------------------------------------------------------------- driver
const CASES = vcat([("minimal_loop", v) for v in ("index", "ld", "ldc", "tuple")], [("package_step", v) for v in ("active", "const")])

if length(ARGS) == 3 && ARGS[1] == "--case"
    experiment, variant = split(ARGS[2], ':')
    serialize(ARGS[3], experiment == "minimal_loop" ? minimal(variant) : package_step(variant))
else
    rows = NamedTuple[]
    mktempdir() do tmp
        for (experiment, variant) in CASES
            raw, log = joinpath(tmp, "$(experiment)_$variant"), joinpath(tmp, "$(experiment)_$variant.log")
            child = `$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project())) --threads=1,1 $(@__FILE__) --case $(experiment):$variant $raw`
            ok = open(io -> success(pipeline(child; stdout=io, stderr=io)), log, "w")
            ok || (print(read(log, String)); error("the case $experiment $variant failed"))
            r = deserialize(raw)
            push!(rows, (; r.experiment, r.variant, r.coefficient_arrays, r.cells, r.steps, r.rise_bytes,
                           values_per_cell_step=r.rise_bytes / (8 * r.cells * r.steps),
                           values_per_coefficient_cell_step=r.experiment == "minimal_loop" ?
                               r.rise_bytes / (8 * r.cells * r.steps * r.coefficient_arrays) : NaN,
                           r.loss, r.derivative, r.derivative_relative_error))
            println(last(rows))
        end
    end
    write_rows(joinpath(DATA, "bench", "enzyme_record.csv"), rows;
               comment=provenance() * "; one fresh process with --threads=1,1 per row; rise_bytes is the rise of the resident " *
                       "memory during one gradient (package sampler, 1 ms); derivative is dL/da of the minimal loop " *
                       "(oracle 2L) and the sum of |dL/dEz(0)| of the step")
end
