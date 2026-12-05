# julia --project=<environment containing GPRADFWI and CUDA or Metal> test/runtests_device.jl cuda|metal
using Test, LinearAlgebra, GPRADFWI
include("test_device.jl")

if ARGS == ["cuda"]
    @eval using CUDA
    CUDA.functional(true) || error("CUDA device unavailable")
    CUDA.allowscalar(false)
    test_device_backend(CUDA.CUDABackend())
elseif ARGS == ["metal"]
    @eval using Metal
    Metal.functional() || error("Metal device unavailable")
    test_device_backend(Metal.MetalBackend(); precisions=(Float32,))
else
    error("provide cuda or metal")
end
