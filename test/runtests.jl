(VERSION.major, VERSION.minor) == (1, 12) ||
    error("package tests require Julia 1.12; found Julia $(VERSION)")

using Test
using GPRADFWI
using Enzyme
using LinearAlgebra
using Random
using Statistics

include("test_constants.jl")
include("test_sources.jl")
include("test_debye.jl")
include("test_cpml.jl")
include("test_fdtd.jl")
include("test_inversion.jl")
include("test_multipole.jl")
include("test_hand_adjoint.jl")
include("test_noisy_multiseed_helpers.jl")
include("test_checkpoint.jl")
include("test_compact_adjoint.jl")
include("test_multipole_inversion.jl")
include("test_device.jl")
test_device_backend(KA.CPU())
include("test_solver_paths.jl")
include("test_passivity.jl")
include("test_plane_wave.jl")
include("test_device_survey.jl")
test_device_survey(KA.CPU())
include("test_2d_numerical_range.jl")
test_2d_receiver_range()
test_2d_array_inputs(KA.CPU())
include("test_modal2d.jl")
test_2d_modal_response()
include("test_material_inversion.jl")
include("test_reference3d.jl")
test_reference3d()
include("test_yee3d_forward.jl")
include("test_physics3d.jl")
include("test_inverse3d.jl")
test_inverse3d_backend(nothing)
test_inverse3d_controls()
include("test_ad3d.jl")
include("test_pole_fwi3d.jl")
test_pole_fwi3d()
test_pole_fwi3d_controls()
include("test_inversion3d_replay.jl")
