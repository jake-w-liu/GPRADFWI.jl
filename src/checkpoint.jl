using Enzyme

"""
    checkpoint_schedule(config; block_size=ceil(Int, sqrt(config.nt)), npoles=1)

Return the storage and recomputation counts for a Debye block adjoint.
The step count of the last block can be smaller than `block_size`. The first
pass stops at the start of that block. Its preceding steps are replayed once.
`state_bytes` counts three field components, one polarization per pole and
eight compact CPML strips. `checkpoint_bytes` is the payload of the saved block boundaries.
It excludes the shared coefficients, adjoint workspace and Enzyme's temporary
tape for one block. A one-block solve saves no boundary and replays no steps.
"""
function checkpoint_schedule(config::FDTDConfig; block_size::Int=ceil(Int, sqrt(config.nt)),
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

# A scalar block loss seeds the receiver residuals. The duplicated mutable
# input also has a terminal cotangent from the following block, so this one
# VJP returns the complete adjoint at the start of the block.
function _wave_block_loss!(step!, state, material, polarization, profiles, config, waveform,
                           observed, lo, hi, loss_parts)
    normal, tiny, raw_tiny = 0.0, 0.0, 0.0
    @inbounds for n in lo:hi
        step!(state, material, profiles, config, waveform[n], polarization)
        for r in eachindex(config.rx_ix)
            residual = state.Ez[config.rx_ix[r], config.rx_iy[r]] - observed[n, r]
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
                          sigma_bg, mask, param_type=:eps_inf; block_size)

Compute the receiver misfit and its masked discrete gradient for the single-pole
Debye–CPML solver. Parameter ordering and units match `forward_misfit` for
`:eps_inf`, `:sigma` and interleaved `:both`. Each restart contains Ez, Hx, Hy,
the Debye polarization and every CPML memory variable. Enzyme differentiates
the production time step and coefficient constructor. Only one block's reverse
tape is live at a time.

Return `(; misfit, gradient, schedule, stats)`. The `stats` counters record
the payload of the allocated restart arrays and the number of augmented-forward
steps repeated during the reverse sweep. The default block length is
`ceil(Int, sqrt(config.nt))`; larger values reduce boundary storage and increase
the longest local tape. See [`checkpoint_schedule`](@ref) for the byte counts.
"""
function checkpointed_gradient(params_flat::Vector{Float64}, config::FDTDConfig,
                               obs::Matrix{Float64}, waveform::Vector{Float64},
                               eps_bg::Matrix{Float64}, deps::Matrix{Float64},
                               tau::Matrix{Float64}, sigma_bg::Matrix{Float64},
                               mask::BitMatrix, param_type::Symbol=:eps_inf;
                               block_size::Int=ceil(Int, sqrt(config.nt)))
    _validate_objective_inputs(params_flat, config, obs, waveform, eps_bg,
                               deps, tau, sigma_bg, mask, param_type)
    schedule = checkpoint_schedule(config; block_size)
    eps_inf, sigma = _unpack_material_maps(params_flat, eps_bg, sigma_bg, mask, param_type)
    dc = _forward_coefficients(config, eps_inf, deps, tau, sigma)
    material = (; dc.ca, dc.cb, dc.cp)
    polarization = (; dc.c1, dc.c2)
    state, profiles = _wave_workspace(config)
    reverse_result = _checkpoint_blocks(_wave_step!, state, material, polarization, profiles,
                                        config, waveform, obs, schedule)
    gradient = zeros(length(params_flat))
    Enzyme.autodiff(Enzyme.Reverse, _material_pairing, Enzyme.Active,
                    Enzyme.Duplicated(params_flat, gradient), Enzyme.Const(eps_bg),
                    Enzyme.Const(deps), Enzyme.Const(tau), Enzyme.Const(sigma_bg),
                    Enzyme.Const(mask), Enzyme.Const(param_type), Enzyme.Const(config.dt),
                    Enzyme.Const(reverse_result.dmaterial))
    return (; reverse_result.misfit, gradient=_checked_material_gradient(gradient), schedule, reverse_result.stats)
end

function _checkpoint_blocks(step!, state, material, polarization, profiles, config,
                            waveform, obs, schedule)
    checkpoints = Vector{typeof(state)}(undef, schedule.checkpoints)
    for b in eachindex(checkpoints)
        for n in ((b - 1) * schedule.block_size + 1):(b * schedule.block_size)
            step!(state, material, profiles, config, waveform[n], polarization)
        end
        # The last boundary can take ownership of the forward workspace.
        checkpoints[b] = b == length(checkpoints) ? state : map(copy, state)
    end

    dstate = map(zero, state)
    dmaterial = map(zero, material)
    checkpoint_bytes = sum(boundary -> sum(sizeof, boundary), checkpoints; init=0)
    replayed_steps = 0
    loss_parts = (0.0, 0.0)
    block_parts = zeros(2)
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
        Enzyme.autodiff(
            Enzyme.Reverse, _wave_block_loss!, Enzyme.Active,
            Enzyme.Const(step!),
            Enzyme.Duplicated(start, dstate), Enzyme.Duplicated(material, dmaterial),
            Enzyme.Const(polarization), Enzyme.Const(profiles), Enzyme.Const(config),
            Enzyme.Const(waveform), Enzyme.Const(obs), Enzyme.Const(lo), Enzyme.Const(hi),
            Enzyme.Const(block_parts))
        loss_parts = (loss_parts[1] + block_parts[1], loss_parts[2] + block_parts[2])
        if b < schedule.nblocks
            replayed_steps += hi - lo + 1
        end
    end
    stats = (; checkpoints=length(checkpoints), checkpoint_bytes, replayed_steps)
    return (; misfit=_checked_waveform_loss(_receiver_loss(loss_parts)), dmaterial, stats)
end
