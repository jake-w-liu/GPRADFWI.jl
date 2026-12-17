# julia --project=<environment containing GPRADFWI and CUDA or Metal> test/runtests_device.jl cuda|metal
using Test, LinearAlgebra, GPRADFWI
include("test_device.jl")
include("test_device_survey.jl")
include("test_2d_numerical_range.jl")
include("test_2d_collocated.jl")
include("test_modal2d.jl")
include("test_reference3d.jl")
include("test_inverse3d.jl")
include("test_pole_fwi3d.jl")
include("test_yee3d_gather.jl")
include("test_yee3d_invariants.jl")

function test_cuda_gradient_reuse3d(backend,precision)
    @testset "Host gradient storage across CUDA shots, $precision" begin
        g = YeeGrid3D(32,28,22;spacing=.01,npml=2)
        m = DebyeModel3D(3.8,.006;strengths=(1.3,.5),relaxation_times=(5g.dt,.1g.dt))
        p = YeePoint3D(9,8,3,:Ex)
        rx = [p,YeePoint3D(10,10,4,:Ey),YeePoint3D(14,11,5,:Hy)]
        mask = trues(size(g))
        wave = [1e-6,-.5e-6,.3e-6,0.]
        obs = fill(.02,length(wave),length(rx))
        solve(n) = run_fwi3d(g,m,fill(p,n),rx,fill(wave,n),fill(obs,n),mask;
                             backend,precision,param_type=:material,
                             keep_forward_bytes=0,max_iter=0,verbose=false)
        one, many = solve(1), solve(8)
        # All six material channels must survive the next device transfer.
        for j in 1:6
            ref = one.gradient[j:6:end]
            @test !iszero(ref)
            @test many.gradient[j:6:end] ≈ 8ref rtol=8eps(Float64)
        end
        bytes(n) = @allocated solve(n)
        bytes(1)
        bytes(8)
        # Allow two host gradients for extra plans and kernel submissions.
        @test bytes(8)-bytes(1) < 2sizeof(one.gradient)
    end
end

if ARGS == ["cuda"]
    @eval using CUDA
    CUDA.functional(true) || error("CUDA device unavailable")
    CUDA.allowscalar(false)
    test_device_backend(CUDA.CUDABackend())
    test_device_survey(CUDA.CUDABackend())
    for T in (Float64,Float32)
        test_2d_array_inputs(CUDA.CUDABackend();precision=T)
        test_2d_collocated(CUDA.CUDABackend();precision=T)
        test_2d_modal_response(CUDA.CUDABackend();precision=T)
    end
    test_device_inputs3d(CUDA.CUDABackend())
    test_yee3d_gather_backend(CUDA.CUDABackend())
    test_yee3d_similarities(CUDA.CUDABackend())
    test_yee3d_energy_balance(CUDA.CUDABackend())
    test_yee3d_shot_isolation(CUDA.CUDABackend())
    for T in (Float64,Float32)
        test_reference3d(CUDA.CUDABackend();precision=T)
        test_inverse3d_backend(CUDA.CUDABackend();precision=T)
        test_pole_fwi3d(CUDA.CUDABackend();precision=T,check_enzyme=false)
        test_cuda_gradient_reuse3d(CUDA.CUDABackend(),T)
    end
elseif ARGS == ["metal"]
    @eval using Metal
    Metal.functional() || error("Metal device unavailable")
    test_device_backend(Metal.MetalBackend(); precisions=(Float32,))
    test_device_survey(Metal.MetalBackend(); precisions=(Float32,))
    test_2d_array_inputs(Metal.MetalBackend();precision=Float32)
    test_2d_collocated(Metal.MetalBackend();precision=Float32)
    test_2d_modal_response(Metal.MetalBackend();precision=Float32)
    test_device_inputs3d(Metal.MetalBackend())
    test_yee3d_gather_backend(Metal.MetalBackend())
    test_yee3d_similarities(Metal.MetalBackend();precisions=(Float32,))
    test_yee3d_energy_balance(Metal.MetalBackend();precisions=(Float32,))
    test_yee3d_shot_isolation(Metal.MetalBackend())
    test_reference3d(Metal.MetalBackend();precision=Float32)
    test_inverse3d_backend(Metal.MetalBackend();precision=Float32)
    test_pole_fwi3d(Metal.MetalBackend();precision=Float32,check_enzyme=false)
else
    error("provide cuda or metal")
end
