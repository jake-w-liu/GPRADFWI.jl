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
