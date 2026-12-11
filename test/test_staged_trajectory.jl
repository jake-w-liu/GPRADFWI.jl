using GPRADFWI, Test

@testset "One staged 3D shot retains one electric trajectory" begin
    grid = YeeGrid3D(12,12,12;spacing=.02)
    model = DebyeModel3D(4.,.001)
    source = YeePoint3D(6,6,6,:Ez)
    mask = trues(size(grid))
    wave = zeros(40)
    wave[1] = 1e-6
    obs = [zeros(length(wave),1)]
    fit(bytes) = run_fwi3d(grid,model,[source],[source],[wave],obs,mask;
                           max_iter=0,verbose=false,keep_forward_bytes=bytes)
    staged, recomputed = fit(typemax(Int)), fit(0)
    @test staged.grad_norm_history == recomputed.grad_norm_history
    @test staged.loss_history == recomputed.loss_history
    # Both paths need one complete electric trajectory. Small extra allocations
    # for staging must stay well below a second trajectory's payload.
    staged_bytes = @allocated fit(typemax(Int))
    recomputed_bytes = @allocated fit(0)
    trajectory = sizeof(Float64)*3count(mask)*(length(wave)+1)
    @test staged_bytes - recomputed_bytes < trajectory ÷ 2
end

module StagedBufferAccountingTests
using Test, GPRADFWI
import KernelAbstractions as KA

# Host-only storage with a separate transfer buffer, as on an accelerator.
struct SeparateTraceBackend <: KA.Backend end
KA.zeros(::SeparateTraceBackend,::Type{T},dims...) where T = zeros(T,dims...)
KA.allocate(::SeparateTraceBackend,::Type{T},dims::Tuple) where T = Array{T}(undef,dims)

@testset "Distinct arrays in a staged shot" begin
    shared = (;state=nothing,transpose=nothing)
    for backend in (KA.CPU(),SeparateTraceBackend()), T in (Float32,Float64)
        b = GPRADFWI._r3_shot_buffers(shared,backend,T,2,1,5,10)
        payload = Base.IdSet{Any}()
        for a in (b.tape,b.qtape,b.trace,b.host_trace,b.residual)
            push!(payload,a)
        end
        @test GPRADFWI._r3_shot_buffer_bytes(backend,T,2,1,5,10) == sum(sizeof,payload)
    end
end
end
