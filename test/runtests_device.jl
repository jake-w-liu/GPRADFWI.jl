# julia --project=<environment containing GPRADFWI and CUDA or Metal> test/runtests_device.jl cuda|metal
using Test, LinearAlgebra, GPRADFWI
include("test_device.jl")
include("test_device_survey.jl")

if ARGS == ["cuda"]
    @eval using CUDA
    CUDA.functional(true) || error("CUDA device unavailable")
    CUDA.allowscalar(false)
    test_device_backend(CUDA.CUDABackend())
    test_device_survey(CUDA.CUDABackend())
elseif ARGS == ["metal"]
    @eval using Metal
    Metal.functional() || error("Metal device unavailable")
    test_device_backend(Metal.MetalBackend(); precisions=(Float32,))
    test_device_survey(Metal.MetalBackend(); precisions=(Float32,))
else
    error("provide cuda or metal")
end
