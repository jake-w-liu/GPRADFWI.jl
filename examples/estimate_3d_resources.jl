"""
    estimate_3d_resources((nx,ny,nz), nt; poles, npml, block_size, shots, receivers,
                          active_shots, parameters, partitions=(1,1,1), word_bytes=8,
                          record_bytes_per_step=nothing, segment_size=nothing)

Analytical payloads in bytes for a padded 3D Yee grid. Every field component
uses a full grid-sized array. Each isotropic Debye pole has three polarization
components. Each CPML face stores four tangential curl histories (two electric
and two magnetic derivatives), compact in the face-normal direction. At edges
and corners the histories for the different derivative directions are distinct.

The block projection stores nonzero restart states and one block of the
reverse-sweep record. As in the 2D block adjoint, the last block starts its
reverse immediately, so only preceding blocks replay. With `segment_size`, a
multiple of `block_size`, the schedule has the two levels of `ad_gradient3d`:
one state is kept per segment, and the block starts of one segment at a time
are recomputed from it. `record_bytes_per_step` is what the reverse sweep
keeps for one time step. Its default is one state, the count of an adjoint
that stores every state. The reverse-mode gradient of the package keeps
`8*3*(2 + poles)` bytes per window voxel and step (`ad_gradient3d`). Coefficients,
allocator overhead, padding for ghost cells and optimizer state are outside
the trajectory count.

Halo traffic counts the field values that the Yee update of `yee3d.jl` reads
across an internal partition face, counting sent bytes once across the domain.
The magnetic update reads E at its own node and at the next node along each
curl direction, and the electric update reads H at its own node and at the
previous one (`_yee3_htile!`, `_yee3_etile!`); polarizations and CPML
memories belong to their node. Before the magnetic update of a step, the
subdomain below a face therefore receives the two tangential E components of
the first node layer above it, and before the electric update the subdomain
above receives the two tangential H components of the last layer below it:
four values per interface node and step, in one message per stage and
neighbouring pair. The reverse sweep has the transposed dependencies and
exchanges as much.
The disk projection writes and reads the state at the start of every block
after the first once; with two levels these are more states than are held at
one time. Work arrays and
data traces are distinguished from aggregate traffic over the entire survey.
Each shot group accumulates its local gradient before one tree reduction
across the shot groups. The count excludes redistribution and broadcasts.
"""
function estimate_3d_resources(dims::NTuple{3,Int}, nt::Int; poles::Int, npml::Int,
                               block_size::Int, shots::Int, receivers::Int,
                               active_shots::Int, parameters::Int,
                               partitions::NTuple{3,Int}=(1,1,1), word_bytes::Int=8,
                               record_bytes_per_step::Union{Nothing,Integer}=nothing,
                               segment_size::Union{Nothing,Integer}=nothing)
    all(>(0), dims) && nt > 0 || throw(ArgumentError("grid dimensions and nt must be positive"))
    0 <= npml <= (minimum(dims)-1) ÷ 2 || throw(ArgumentError("invalid CPML width"))
    all(1 .<= partitions .<= dims) || throw(ArgumentError("invalid domain partition"))
    poles >= 0 && block_size > 0 && word_bytes > 0 || throw(ArgumentError("invalid state layout"))
    isnothing(record_bytes_per_step) || record_bytes_per_step > 0 ||
        throw(ArgumentError("the record of a step must be positive"))
    isnothing(segment_size) || (segment_size > 0 && segment_size % block_size == 0) ||
        throw(ArgumentError("segment_size must be a positive multiple of block_size"))
    1 <= active_shots <= shots && receivers > 0 && parameters > 0 ||
        throw(ArgumentError("invalid survey dimensions"))
    # The estimator itself must also work when the requested simulation exceeds
    # available RAM or Int64 byte counts.
    nx, ny, nz = big.(dims)
    px, py, pz = big.(partitions)
    cells = nx * ny * nz
    field_bytes = 6 * cells * word_bytes
    polarization_bytes = 3 * cells * poles * word_bytes
    cpml_bytes = 8 * (ny*nz + nx*nz + nx*ny) * npml * word_bytes
    state_bytes = field_bytes + polarization_bytes + cpml_bytes
    record_bytes = isnothing(record_bytes_per_step) ? state_bytes : big(record_bytes_per_step)
    store_all_bytes = state_bytes + record_bytes * nt
    # Blocks, blocks per segment and segments, as in `ad_gradient3d`. One
    # level is one segment that holds every block.
    span = min(block_size, nt)
    blocks = cld(nt, span)
    per = isnothing(segment_size) ? blocks : min(Int(segment_size) ÷ span, blocks)
    segments = cld(blocks, per)
    restart_states = (segments - 1) + (per - 1)
    replayed = (big(segments - 1) * per + (blocks - segments)) * span
    restart_bytes = state_bytes * restart_states
    block_bytes = state_bytes + record_bytes * span
    interface_area = (px-1)*ny*nz + (py-1)*nx*nz + (pz-1)*nx*ny
    # Two tangential E components one way and two tangential H components the other way
    # (see above); test_compact_adjoint.jl checks on a subdomain step that these suffice.
    halo_sent_per_step = 4 * interface_area * word_bytes
    neighbor_pairs = (px-1)*py*pz + px*(py-1)*pz + px*py*(pz-1)
    halo_messages = 2 * neighbor_pairs
    passes = (2*big(nt)+replayed)*shots
    gradient_bytes = big(parameters) * word_bytes
    return (; field_bytes, polarization_bytes, cpml_bytes, state_bytes,
            record_bytes_per_step=record_bytes,
            per_shot_store_all_bytes=store_all_bytes,
            simultaneous_store_all_bytes=active_shots*store_all_bytes,
            per_shot_restart_states=restart_states,
            per_shot_restart_bytes=restart_bytes, per_shot_block_bytes=block_bytes,
            simultaneous_block_trajectory_bytes=active_shots*(restart_bytes + block_bytes),
            survey_receiver_bytes=big(shots)*nt*receivers*word_bytes,
            accumulated_gradient_bytes=gradient_bytes,
            local_gradients_bytes=active_shots*gradient_bytes,
            shot_group_gradient_reduce_sent_bytes=(active_shots-1)*gradient_bytes,
            replay_steps_per_survey=shots*replayed,
            survey_disk_checkpoint_io_bytes=2*state_bytes*(blocks - 1)*shots,
            state_read_write_bytes_per_step=2*state_bytes,
            halo_sent_bytes_per_step_per_shot=halo_sent_per_step,
            halo_messages_per_step_per_shot=halo_messages,
            checkpointed_survey_halo_sent_bytes=passes*halo_sent_per_step,
            checkpointed_survey_halo_messages=passes*halo_messages)
end

if abspath(PROGRAM_FILE) == @__FILE__
    # The extruded scene of scenes3d.jl: the 12 ns record of the 2D survey on
    # 5 mm cubic cells with the default 3D time step (1312 steps).
    # Project 17 lines of 44 receivers and two unknowns per cell on a
    # 51 × 41 × 41 inversion region, distributed over a 2 × 2 × 2 partition.
    # One level of blocks of about sqrt(nt) steps, and the default of
    # `ad_gradient3d` for this record length and the record of the window.
    using GPRADFWI: YeeGrid3D, _ad3_schedule, _ad3_state_bytes
    include(joinpath(@__DIR__, "provenance.jl"))
    grid = YeeGrid3D(200, 170, 170; spacing=0.005, npml=10)
    nt = ceil(Int, 12e-9 / grid.dt)
    println("# ", provenance())
    println("nx,ny,nz,nt,poles,active_shots,shots,receivers,parameters,npml,block_size,segment_size,px,py,pz,word_bytes,metric,estimate")
    for npoles in (1, 2), active in (1, 5),
        (block, segment) in ((ceil(Int, sqrt(nt)), nothing),
                             _ad3_schedule(nt, nothing, nothing, _ad3_state_bytes(grid, npoles), 8 * 3 * (2 + npoles) * 51 * 41 * 41))
        values = estimate_3d_resources((200,170,170), nt; poles=npoles, npml=10,
            block_size=block, segment_size=segment, shots=5, receivers=44*17, active_shots=active,
            parameters=2*51*41*41, partitions=(2,2,2), record_bytes_per_step=8 * 3 * (2 + npoles) * 51 * 41 * 41)
        for (metric, count) in pairs(values)
            println(join((200,170,170,nt,npoles,active,5,44*17,2*51*41*41,10,
                          block,something(segment, nt),2,2,2,8,metric,count), ','))
        end
    end
end
