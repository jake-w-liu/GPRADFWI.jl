"""
    estimate_3d_resources((nx,ny,nz), nt; poles, npml, block_size, shots, receivers,
                          active_shots, parameters, partitions=(1,1,1), word_bytes=8)

Analytical payloads in bytes for a padded 3D Yee grid. Every field component
uses a full grid-sized array. Each isotropic Debye pole has three polarization
components. Each CPML face stores four tangential curl histories (two electric
and two magnetic derivatives), compact in the face-normal direction. At edges
and corners the histories for the different derivative directions are distinct.

The block projection stores nonzero restart states and one block of explicit
time-boundary states. As in the 2D block adjoint, the last block starts its
reverse immediately, so only preceding blocks replay. An AD compiler can
retain additional temporaries. Coefficients, allocator overhead,
padding for ghost cells and optimizer state are outside the trajectory count.

Halo traffic assumes a symmetric, one-layer tangential E and H exchange on
each internal partition face, counting sent bytes once across the domain.
For each stage the two tangential components are packed into one message.
The disk projection writes and reads each checkpoint once. Work arrays and
data traces are distinguished from aggregate traffic over the entire survey.
Each shot group accumulates its local gradient before one tree reduction
across the shot groups. The count excludes redistribution and broadcasts.
"""
function estimate_3d_resources(dims::NTuple{3,Int}, nt::Int; poles::Int, npml::Int,
                               block_size::Int, shots::Int, receivers::Int,
                               active_shots::Int, parameters::Int,
                               partitions::NTuple{3,Int}=(1,1,1), word_bytes::Int=8)
    all(>(0), dims) && nt > 0 || throw(ArgumentError("grid dimensions and nt must be positive"))
    0 <= npml <= (minimum(dims)-1) ÷ 2 || throw(ArgumentError("invalid CPML width"))
    all(1 .<= partitions .<= dims) || throw(ArgumentError("invalid domain partition"))
    poles >= 0 && block_size > 0 && word_bytes > 0 || throw(ArgumentError("invalid state layout"))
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
    store_all_bytes = state_bytes * (big(nt) + 1)
    blocks = cld(nt, block_size)
    replayed = big(blocks - 1) * block_size
    restart_bytes = state_bytes * (blocks - 1)
    block_bytes = state_bytes * (big(min(nt, block_size)) + 1)
    interface_area = (px-1)*ny*nz + (py-1)*nx*nz + (pz-1)*nx*ny
    halo_sent_per_step = 8 * interface_area * word_bytes
    neighbor_pairs = (px-1)*py*pz + px*(py-1)*pz + px*py*(pz-1)
    halo_messages = 4 * neighbor_pairs
    passes = (2*big(nt)+replayed)*shots
    gradient_bytes = big(parameters) * word_bytes
    return (; field_bytes, polarization_bytes, cpml_bytes, state_bytes,
            per_shot_store_all_bytes=store_all_bytes,
            simultaneous_store_all_bytes=active_shots*store_all_bytes,
            per_shot_restart_bytes=restart_bytes, per_shot_block_bytes=block_bytes,
            simultaneous_block_trajectory_bytes=active_shots*(restart_bytes + block_bytes),
            survey_receiver_bytes=big(shots)*nt*receivers*word_bytes,
            accumulated_gradient_bytes=gradient_bytes,
            local_gradients_bytes=active_shots*gradient_bytes,
            shot_group_gradient_reduce_sent_bytes=(active_shots-1)*gradient_bytes,
            replay_steps_per_survey=shots*replayed,
            survey_disk_checkpoint_io_bytes=2*restart_bytes*shots,
            state_read_write_bytes_per_step=2*state_bytes,
            halo_sent_bytes_per_step_per_shot=halo_sent_per_step,
            halo_messages_per_step_per_shot=halo_messages,
            checkpointed_survey_halo_sent_bytes=passes*halo_sent_per_step,
            checkpointed_survey_halo_messages=passes*halo_messages)
end

if abspath(PROGRAM_FILE) == @__FILE__
    # Preserve the physical duration of the 1028-step square-grid 2D survey
    # with an isotropic cubic grid and the same fraction of the vacuum CFL.
    # Project 17 lines of 44 receivers and two unknowns per cell on a
    # 51 × 41 × 41 inversion region, distributed over a 2 × 2 × 2 partition.
    nt = ceil(Int, 1028 * sqrt(3/2))
    println("nx,ny,nz,nt,poles,active_shots,shots,receivers,parameters,npml,block_size,px,py,pz,word_bytes,metric,estimate")
    for npoles in (1, 2), active in (1, 5)
        block = ceil(Int, sqrt(nt))
        values = estimate_3d_resources((200,170,170), nt; poles=npoles, npml=10,
            block_size=block, shots=5, receivers=44*17, active_shots=active,
            parameters=2*51*41*41, partitions=(2,2,2))
        for (metric, count) in pairs(values)
            println(join((200,170,170,nt,npoles,active,5,44*17,2*51*41*41,10,
                          block,2,2,2,8,metric,count), ','))
        end
    end
end
