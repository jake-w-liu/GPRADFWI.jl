# The 3D time step of the forward solver as it stands, differentiated by Enzyme.
# The reverse sweep runs `_ad3_block!` over blocks of the native step, so Enzyme
# records what that step needs; `ad_gradient3d` differentiates the window step
# instead, and the comparison of the two measures what the window step saves.
# Blocks of `block_size` steps, inside segments of `segment_size` steps for a
# second level of stored states (nothing for one level).

# The parts that a process counting executed instructions recognizes in this sweep
# (GPRADFWI._count_point; examples/instruction_count.jl).
const POINT_NATIVE_STEP_3D, POINT_NATIVE_SAVE_3D, POINT_NATIVE_RESTORE_3D, POINT_NATIVE_BLOCK_3D = 21, 22, 23, 24

# The schedule that makes the states held and the record of one block,
# nt/S + S/B + r*B states, fewest for a record of r states per step:
# B = cbrt(nt/r^2) and S = sqrt(nt*B). The native step records 2.0 to 2.4
# states per step on the grids of the manuscript, so r^2 = 5.
function native_schedule(nt)
    block = max(1, round(Int, cbrt(nt / 5)))
    return block, block * max(1, round(Int, sqrt(cld(nt, block))))
end

function native_ad_gradient3d(grid, model, source, receivers, waveform, observations;
                              mask=trues(size(grid)), pole_gradients::Bool=false,
                              block_size::Integer, segment_size=nothing)
    G = GPRADFWI
    block_size > 0 || throw(ArgumentError("block_size must be positive"))
    isnothing(segment_size) || (segment_size > 0 && segment_size % block_size == 0) ||
        throw(ArgumentError("segment_size must be a positive multiple of block_size"))
    cells = G._r3_mask_cells(grid, mask)
    src, points = G._r3_inputs(grid, source, receivers, waveform, observations)
    ctx = G._yee3_prepare(grid, model, nothing, Float64)
    npoles = length(model.strengths)
    current = G._yee3_density(waveform, prod(grid.spacing), Float64)
    observed = Matrix{Float64}(observations)
    # Permittivity and conductivity enter only ca, cb and cp; the pole
    # recurrences are differentiated only for the pole gradients.
    amp = (; ctx.dc.ca, ctx.dc.cb, ctx.dc.cp)
    pol = (; ctx.dc.c1, ctx.dc.c0, ctx.dc.c2)
    state = G._yee3_state(ctx.backend, ctx.g, npoles, Float64)
    boundaries = typeof(state)[]
    state_bar = map(group -> map(zero, group), state)
    amp_bar = map(zero, amp)
    pol_bar = pole_gradients ? map(zero, pol) : nothing
    nt = length(current)
    span = min(block_size, nt)
    nblocks = cld(nt, span)
    per = isnothing(segment_size) ? nblocks : min(segment_size ÷ span, nblocks)
    nsegments = cld(nblocks, per)
    # Outer level: the state at the start of every segment after the first.
    G._flush_subnormals() do
        for s in 1:nsegments-1
            for n in (s-1)*per*span+1:s*per*span
                G._count_point(POINT_NATIVE_STEP_3D, 1, 0)
                G._yee3_native_step!(state, amp, pol, ctx.profiles, ctx.g, src, current[n])
                G._count_point(POINT_NATIVE_STEP_3D, 1, 1)
            end
            if !(per == 1 && s == nsegments - 1)
                slot = G._ad3_slot!(boundaries, s, state)
                G._count_point(POINT_NATIVE_SAVE_3D, 1, 0)
                G._copy_arrays!(slot, state)
                G._count_point(POINT_NATIVE_SAVE_3D, 1, 1)
            end
        end
    end
    pol_arg = pole_gradients ? Enzyme.Duplicated(pol, pol_bar) : Enzyme.Const(pol)
    state_bytes = sum(group -> sum(sizeof, group), state)
    ordinary = tiny = 0.0
    loss_parts = zeros(2)
    for s in nsegments:-1:1
        head, tail = (s-1)*per+1, min(s*per, nblocks)
        # Inner level: the state at the start of every block of the segment after its first.
        if head < tail && s < nsegments
            if s == 1
                G._yee3_initialize!(state, ctx.g, nothing, true)
            else
                G._count_point(POINT_NATIVE_RESTORE_3D, 1, 0)
                G._copy_arrays!(state, boundaries[s-1])
                G._count_point(POINT_NATIVE_RESTORE_3D, 1, 1)
            end
        end
        G._flush_subnormals() do
            for b in head:tail-1
                for n in (b-1)*span+1:b*span
                    G._count_point(POINT_NATIVE_STEP_3D, 1, 0)
                    G._yee3_native_step!(state, amp, pol, ctx.profiles, ctx.g, src, current[n])
                    G._count_point(POINT_NATIVE_STEP_3D, 1, 1)
                end
                if b < tail - 1
                    slot = G._ad3_slot!(boundaries, nsegments + b - head, state)
                    G._count_point(POINT_NATIVE_SAVE_3D, 1, 0)
                    G._copy_arrays!(slot, state)
                    G._count_point(POINT_NATIVE_SAVE_3D, 1, 1)
                end
            end
        end
        for b in tail:-1:head
            # The reverse of a block overwrites its start state, which is not needed again.
            start = if b > head
                b == tail ? state : boundaries[nsegments-1+b-head]
            elseif s == 1
                G._yee3_initialize!(state, ctx.g, nothing, nblocks > 1)
                state
            elseif per == 1 && s == nsegments
                state
            else
                boundaries[s-1]
            end
            G._count_point(POINT_NATIVE_BLOCK_3D, min(b*span, nt) - (b-1)*span, 0)
            G._flush_subnormals() do
                Enzyme.autodiff(Enzyme.Reverse, G._ad3_block!, Enzyme.Active,
                    Enzyme.Duplicated(start, state_bar), Enzyme.Duplicated(amp, amp_bar), pol_arg,
                    Enzyme.Const(ctx.profiles), Enzyme.Const(ctx.g), Enzyme.Const(src),
                    Enzyme.Const(points), Enzyme.Const(current), Enzyme.Const(observed),
                    Enzyme.Const((b-1)*span+1), Enzyme.Const(min(b*span, nt)),
                    Enzyme.Const(loss_parts), Enzyme.Const(nothing))
            end
            G._count_point(POINT_NATIVE_BLOCK_3D, min(b*span, nt) - (b-1)*span, 1)
            ordinary += loss_parts[1]
            tiny += loss_parts[2]
        end
    end
    misfit = G._receiver_loss((ordinary, tiny))
    isfinite(misfit) || throw(DomainError(misfit, "3D waveform loss exceeds Float64 range"))
    bars = pole_gradients ? (; amp_bar..., pol_bar...) : (; amp_bar...)
    gradient = G._ad3_material_gradient(model, bars, cells, grid.dt, Val(pole_gradients))
    held = nsegments - 1 + per - 1
    stats = (; block_size=span, nblocks, segment_size=min(per*span, nt), nsegments, checkpoints=held,
             state_bytes, checkpoint_bytes=held*state_bytes,
             replayed_steps=((nsegments-1)*per + nblocks - nsegments)*span)
    return (; misfit, gradient, stats)
end
