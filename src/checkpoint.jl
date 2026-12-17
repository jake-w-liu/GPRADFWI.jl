using Enzyme

# Enzyme compiles the derivative of an `autodiff` call while Julia infers the
# function that contains the call, even if the call never runs. A call through
# this barrier is inferred, and its derivatives compiled, only when it runs.
# Seed variants and other backends' derivatives use it.
_uninferred(f) = Base.inferencebarrier(f)

# Default block length of the 2D reverse sweep. One level of saved states holds
# nt/B + r*B states for blocks of B steps, fewest at B = sqrt(nt/r). Enzyme
# records r = 1.8 states per step of the one-pole Debye-CPML step (Enzyme
# 0.13.221 on Julia 1.13, 200x170 cells with 10-cell CPML).
_default_block_size(nt::Integer) = max(1, round(Int, sqrt(nt / 1.8)))

"""
    checkpoint_schedule(config; block_size, npoles=1)
    checkpoint_schedule(config, mask; block_size, npoles=1, pole_gradients=false)

Return the storage and recomputation counts for a Debye block adjoint.
The step count of the last block can be smaller than `block_size`. The first
pass stops at the start of that block. Its preceding steps are replayed once.
`state_bytes` counts three field components, one polarization per pole and
eight compact CPML strips. `checkpoint_bytes` is the payload of the saved block boundaries.
A single block needs no boundary or scheduled replay. The schedule excludes
any extra steps used to scale the reverse seed. The measured count in
`stats.replayed_steps` includes these steps.

The method with a `mask` is the schedule of [`checkpointed_gradient`](@ref)
(with `npoles` poles) and of [`debye_gradient`](@ref) (`pole_gradients=true`),
and has their default block length. Their reverse sweep stores a record of
`2 + npoles + pole_gradients` values per cell of the window, the bounding box
of the selected cells, at every step of a block: `record_bytes` for
`window_cells` cells. All steps form one block when their record fits in
256 MiB. Otherwise the block length `round(sqrt(nt*state_bytes/R))` uses the
continuous storage model for `R` record bytes per step. The discrete schedule
holds `(nblocks-1)*state_bytes + record_bytes` bytes of boundaries and record.
Neither count includes the coefficients, the shadows or Enzyme's own tape. That
tape holds one value per receiver and step of a block, for the derivative of the
misfit (`8*nreceivers` bytes per step), and a few values per step besides; the
256 MiB budget and the block length leave it out.

The method without a mask counts the blocks of Enzyme's sweep of the production
step itself (the internal `_checkpoint_blocks`, which the tests and benchmarks use as
the reference for the window sweep; no exported gradient runs it), whose tape holds
about 1.8 states per step. The default block length `round(sqrt(nt/1.8))`
uses this continuous estimate.
"""
function checkpoint_schedule(config::FDTDConfig; block_size::Int=_default_block_size(config.nt),
                             npoles::Int=1)
    _validate_config(config)
    block_size > 0 || throw(ArgumentError("block_size must be positive"))
    npoles > 0 || throw(ArgumentError("npoles must be positive"))
    steps = min(config.nt, block_size)
    nblocks = cld(config.nt, steps)
    state_bytes = _wave_state_bytes(config, npoles)
    checkpoints = nblocks - 1
    return (; block_size=steps, nblocks, checkpoints, state_bytes,
              checkpoint_bytes=Base.checked_mul(checkpoints, state_bytes),
              replayed_steps=checkpoints * steps)
end

function checkpoint_schedule(config::FDTDConfig, mask::AbstractMatrix{Bool};
                             block_size::Union{Nothing,Int}=nothing, npoles::Int=1,
                             pole_gradients::Bool=false)
    _validate_config(config)
    Base.require_one_based_indexing(mask)
    size(mask) == (config.nx, config.ny) ||
        throw(DimensionMismatch("mask must have size $((config.nx, config.ny)); got $(size(mask))"))
    cells = _ad_window_cells(_ad_window(config, mask))
    npoles > 0 || throw(ArgumentError("npoles must be positive"))
    steps = isnothing(block_size) ? _ad_block_size(config, cells, npoles, pole_gradients) : block_size
    base = checkpoint_schedule(config; block_size=steps, npoles)
    return (; base..., window_cells=cells,
              record_bytes=Base.checked_mul(_ad_record_step_bytes(cells, npoles, pole_gradients), base.block_size))
end

# A scalar block loss seeds the receiver residuals. The duplicated mutable
# input also has a terminal cotangent from the following block, so this one
# VJP returns the complete adjoint at the start of the block.
function _wave_block_loss!(step!, state, material, polarization, profiles, config, waveform,
                           observed, lo, hi, loss_parts, groups=nothing)
    normal, tiny, raw_tiny = 0.0, 0.0, 0.0
    @inbounds for n in lo:hi
        step!(state, material, profiles, config, waveform[n], polarization)
        for r in eachindex(config.rx_ix)
            field = state.Ez[config.rx_ix[r], config.rx_iy[r]]
            if !isnothing(groups)
                normal, tiny = _grouped_receiver_loss((normal, tiny), field, observed, n, r, groups)
                continue
            end
            residual = field - observed[n, r]
            if _tiny_residual(residual)
                tiny += _half_square(residual * 0x1p64)
                raw_tiny += _half_square(residual)
            else
                normal += _half_square(residual)
            end
        end
    end
    # Preserve the physical residual as the adjoint seed. The separate primal
    # sums retain contributions which only become representable across blocks.
    loss_parts[1] = normal
    loss_parts[2] = tiny
    return normal + raw_tiny
end

# The forward solve has already validated the full grid. Coefficient
# initialization is local to a cell, so its pullback can use a single column
# of selected cells in the parameter order. For dense windows keep the
# original arrays to avoid copying the inputs and coefficient cotangents.
_pack_cells(a::Matrix, cells) = reshape(a[cells], :, 1)
function _pullback_inputs(mask, fields, bars)
    count(mask) > length(mask) ÷ 2 && return fields,mask,bars
    cells = findall(vec(mask))
    pack(a) = _pack_cells(a,cells)
    return map(pack,fields),trues(length(cells),1),map(pack,bars)
end

# Contract the accumulated coefficient cotangents with the original material
# initialization. Enzyme differentiates that same initialization through its
# dispersive, instantaneous-relaxation and nondispersive branches.
function _material_pairing(params, eps_bg, deps, tau, sigma_bg, mask, kind, dt, dmaterial)
    eps_inf, sigma = _unpack_material_maps(params, eps_bg, sigma_bg, mask, kind)
    nx, ny = size(eps_inf)
    dc = init_debye_coeffs(eps_inf, deps, tau, sigma, dt, nx, ny)
    total = 0.0
    @inbounds for k in eachindex(dc.ca)
        total += dc.ca[k] * dmaterial.ca[k] + dc.cb[k] * dmaterial.cb[k] + dc.cp[k] * dmaterial.cp[k]
    end
    return total
end

"""
    checkpointed_gradient(params_flat, config, obs, waveform, eps_bg, deps, tau,
                          sigma_bg, mask, param_type=:eps_inf; block_size, scratch, traces)

Compute the receiver misfit and its masked discrete gradient for the single-pole
Debye–CPML solver. Parameter ordering and units match `forward_misfit` for
`:eps_inf`, `:sigma` and interleaved `:both`. Each restart contains Ez, Hx, Hy,
the Debye polarization and every CPML memory variable. Enzyme also differentiates
the coefficient constructor. Only one block's record is live at a time.

Return `(; misfit, gradient, schedule, stats)`. The `stats` counters record
the payload of the allocated restart arrays and of the window record, and the
number of repeated forward steps. For a source with peak amplitude at most
`2^256`, the reverse seed is normally `2^128` to retain small coefficient
derivatives. Very weak line currents per unit area on large cells can use
a larger seed if the field and observation scales allow it. A subnormal
coefficient derivative can have reduced precision. If the estimated
current-density derivative and the field transpose cannot share a
Float64 scale, the solver raises `DomainError`.
The final gradient is in the original units.
A source above `2^450`, or one with nonzero
magnitudes below `2^-450` and above `2^256`, can incur up to one extra
sweep to choose the reverse seed scale. If a unit or reduced seed risks
losing a weak derivative, the solver evaluates the gradient again with a larger seed.
If the larger initial seed overflows, a unit seed recovers affected components
when possible. The repeated steps include a second evaluation and its block replays.

Only the coefficients of the window, the bounding box of the selected cells, are
differentiated. Enzyme differentiates a version of the time step whose fields
equal those of the production step and whose reverse sweep stores no field
values: each window cell writes its old field, curl and old polarization to a
record, Enzyme keeps one value per receiver and step for the derivative of the
misfit and a few values per step, and every other value is read again. See
[`checkpoint_schedule`](@ref)
for the default block length and the byte counts; `block_size = config.nt`
sweeps all steps in one block, which saves one forward solve.
An initially empty `scratch::Vector{Any}` keeps the wave workspace, restart,
record and shadow arrays for the next call. The inversion drivers share one between the shots of a survey,
which they run one after another: a scratch serves one call at a time, and a call refuses
one that another call holds. An `nt × nreceiver` matrix `traces` receives the receiver
traces of the forward part, equal to those of `run_forward!` bit for bit.
The output matrix must have separate storage from the inputs.
"""
function checkpointed_gradient(params_flat::Vector{Float64}, config::FDTDConfig,
                               obs::Matrix{Float64}, waveform::Vector{Float64},
                               eps_bg::Matrix{Float64}, deps::Matrix{Float64},
                               tau::Matrix{Float64}, sigma_bg::Matrix{Float64},
                               mask::BitMatrix, param_type::Symbol=:eps_inf;
                               block_size::Union{Nothing,Int}=nothing, scratch=nothing,
                               traces::Union{Nothing,Matrix{Float64}}=nothing)
    _validate_objective_inputs(params_flat, config, obs, waveform, eps_bg,
                               deps, tau, sigma_bg, mask, param_type)
    _validate_traces(traces, config, params_flat, obs, waveform, eps_bg, deps, tau, sigma_bg)
    _claim_scratch(scratch)
    try
        schedule = checkpoint_schedule(config, mask; block_size)
        eps_inf, sigma = _unpack_material_maps(params_flat, eps_bg, sigma_bg, mask, param_type;
                                               borrow_fixed=true)
        dc = _forward_coefficients(config, eps_inf, deps, tau, sigma)
        material = (; dc.ca, dc.cb, dc.cp)
        polarization = (; dc.c1, dc.c2)
        return _scaled_ad_gradient(waveform, schedule) do seed_mode
            state, profiles = _ad_workspace(config, scratch)
            blocks = _ad_sweep(state, material, polarization, profiles, config, waveform, obs,
                               mask, schedule, scratch; traces, seed_mode)
            (e,d,t,s),active,bars = _pullback_inputs(mask,(eps_bg,deps,tau,sigma_bg),blocks.dmaterial)
            gradient = zeros(length(params_flat))
            Enzyme.autodiff(Enzyme.Reverse, _material_pairing, Enzyme.Active,
                            Enzyme.Duplicated(params_flat, gradient), Enzyme.Const(e),
                            Enzyme.Const(d), Enzyme.Const(t), Enzyme.Const(s),
                            Enzyme.Const(active), Enzyme.Const(param_type), Enzyme.Const(config.dt),
                            Enzyme.Const(bars))
            blocks.shift == 0 || (gradient .*= ldexp(1.0, -blocks.shift))
            return gradient, blocks
        end
    finally
        _release_scratch(scratch)
    end
end

_validate_traces(::Nothing, config, inputs...) = nothing
function _validate_traces(traces, config, inputs...)
    expected = (config.nt, length(config.rx_ix))
    size(traces) == expected ||
        throw(DimensionMismatch("traces must have size $expected; got $(size(traces))"))
    # The block loss writes each sample before forming its residual, and the
    # coefficient pullback still needs the original model after the sweep.
    any(a -> Base.mightalias(traces, a), inputs) &&
        throw(ArgumentError("traces must not share storage with the gradient inputs"))
    return nothing
end

# Slots 1:6 hold the shadows, fixed maps, row buffers and record. Slot 7
# holds the forward state and CPML profiles. A shot may change its source,
# receivers and duration without changing the profiles. The fields, including
# all eight CPML memories, must start at zero even after an interrupted shot.
function _ad_workspace(c, scratch, shape::NTuple{N,Int}=(c.nx, c.ny)) where N
    isnothing(scratch) && return _wave_workspace(c, shape)
    key = (shape, c.dx, c.dy, c.dt, c.cpml, get_zero_subnormals())
    while length(scratch) < 7
        push!(scratch, nothing)
    end
    saved = scratch[7]
    Storage = Tuple{CPMLData,Matrix{Float64},Matrix{Float64},Matrix{Float64},Array{Float64,N}}
    if saved isa Tuple{typeof(key),Storage} && first(saved) === key
        state, profiles = _wave_arrays(last(saved))
        foreach(a -> fill!(a, 0.0), state)
        return state, profiles
    end
    storage = _wave_storage(c, shape)
    scratch[7] = (key, storage)
    return _wave_arrays(storage)
end

# Entry `k` of the storage that an inversion driver keeps between the
# checkpointed gradients of its shots: the two shadows, then the block
# boundaries. An entry is replaced when a shot has other array shapes. Without
# a scratch every call allocates. The contents are unspecified.
# A scratch vector serves one gradient call at a time: a second call with the same scratch
# while the first runs would overwrite the arrays that the first still reads. The public
# gradients claim their scratch for the whole call and refuse one that another call holds.
const _SCRATCH_IN_USE = Base.IdSet{Any}()
const _SCRATCH_LOCK = ReentrantLock()
function _claim_scratch(scratch)
    isnothing(scratch) && return nothing
    lock(_SCRATCH_LOCK) do
        scratch in _SCRATCH_IN_USE &&
            throw(ArgumentError("the scratch vector is in use by another call; give each concurrent call its own scratch"))
        push!(_SCRATCH_IN_USE, scratch)
    end
    return nothing
end
_release_scratch(scratch) = (isnothing(scratch) || lock(() -> delete!(_SCRATCH_IN_USE, scratch), _SCRATCH_LOCK); nothing)

function _reuse!(scratch, k, like)
    isnothing(scratch) && return map(similar, like)
    k > length(scratch) && push!(scratch, nothing)
    kept = scratch[k]
    if !(kept isa typeof(like) && _same_sizes(values(kept), values(like)))
        kept = scratch[k] = map(similar, like)
    end
    return kept::typeof(like)
end

# Tuple recursion keeps mixed array types inferred, so neither the size test
# nor the copy of a block boundary allocates. Groups of arrays may be nested.
_same_sizes(::Tuple{}, ::Tuple{}) = true
_same_sizes(a::Tuple, b::Tuple) = size(first(a)) == size(first(b)) && _same_sizes(Base.tail(a), Base.tail(b))
_copy_arrays!(dst::AbstractArray, src::AbstractArray) = (copyto!(dst, src); nothing)
_copy_arrays!(dst::NamedTuple, src::NamedTuple) = _copy_arrays!(values(dst), values(src))
_copy_arrays!(::Tuple{}, ::Tuple{}) = nothing
function _copy_arrays!(dst::Tuple, src::Tuple)
    _copy_arrays!(first(dst), first(src))
    return _copy_arrays!(Base.tail(dst), Base.tail(src))
end

# The returned `dmaterial` is valid until the next call with the same scratch.
function _checkpoint_blocks(step!, state, material, polarization, profiles, config,
                            waveform, obs, schedule, scratch=nothing)
    dstate = _reuse!(scratch, 1, state)
    dmaterial = _reuse!(scratch, 2, material)
    foreach(a -> fill!(a, 0.0), dstate)
    foreach(a -> fill!(a, 0.0), dmaterial)
    checkpoints = Vector{typeof(state)}(undef, schedule.checkpoints)
    # Enzyme differentiates only the blocks below. This pass stores their
    # boundaries and steps as the forward solver does.
    layout = _native_layout(step!)
    _field_mode_2d(config.dt) do
        for b in eachindex(checkpoints)
            for n in ((b - 1) * schedule.block_size + 1):(b * schedule.block_size)
                _count_point(_POINT_NATIVE_STEP_2D, 1, 0)
                step!(state, material, profiles, config, waveform[n], polarization, layout...)
                _count_point(_POINT_NATIVE_STEP_2D, 1, 1)
            end
            if b == length(checkpoints)
                # The last boundary can take ownership of the forward workspace.
                checkpoints[b] = state
            else
                checkpoints[b] = _reuse!(scratch, b + 2, state)
                _count_point(_POINT_NATIVE_COPY_2D, 1, 0)
                _copy_arrays!(checkpoints[b], state)
                _count_point(_POINT_NATIVE_COPY_2D, 1, 1)
            end
        end
    end

    checkpoint_bytes = sum(boundary -> sum(sizeof, boundary), checkpoints; init=0)
    replayed_steps = 0
    loss_parts = (0.0, 0.0)
    block_parts = zeros(2)
    groups = _collocated_receivers(config)
    for b in schedule.nblocks:-1:1
        # The zero initial condition is cheaper to reconstruct than to store.
        start = if b == 1
            foreach(a -> fill!(a, 0.0), state)
            state
        else
            checkpoints[b - 1]
        end
        lo = (b - 1) * schedule.block_size + 1
        hi = lo + min(schedule.block_size - 1, config.nt - lo)
        _count_point(_POINT_NATIVE_BLOCK_2D, hi - lo + 1, 0)
        _field_mode_2d(config.dt) do
            Enzyme.autodiff(
                Enzyme.Reverse, _wave_block_loss!, Enzyme.Active,
                Enzyme.Const(step!),
                Enzyme.Duplicated(start, dstate), Enzyme.Duplicated(material, dmaterial),
                Enzyme.Const(polarization), Enzyme.Const(profiles), Enzyme.Const(config),
                Enzyme.Const(waveform), Enzyme.Const(obs), Enzyme.Const(lo), Enzyme.Const(hi),
                Enzyme.Const(block_parts), Enzyme.Const(groups))
        end
        _count_point(_POINT_NATIVE_BLOCK_2D, hi - lo + 1, 1)
        loss_parts = (loss_parts[1] + block_parts[1], loss_parts[2] + block_parts[2])
        if b < schedule.nblocks
            replayed_steps += hi - lo + 1
        end
    end
    stats = (; checkpoints=length(checkpoints), checkpoint_bytes, replayed_steps)
    return (; misfit=_checked_waveform_loss(_receiver_loss(loss_parts)), dmaterial, stats)
end
