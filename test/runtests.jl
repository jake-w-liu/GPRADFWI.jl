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
