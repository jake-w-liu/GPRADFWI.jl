using Test, PlotlySupply
const input = get(ENV, "GPR_DATA", joinpath(@__DIR__, "..", "..", "data"))
mktempdir() do dir
    # Invert just the order of the two clean reconstructions. The primary
    # model and the reference curves must still come from the AD reconstruction.
    for file in ("primary_history.csv","two_targets_convergence.csv","twopole_two_pole_history.csv",
                 "background_estimated_host_history.csv","twopole_one_pole_history.csv",
                 "background_wrong_host_history.csv","physics_effective_history.csv","primary_maps.csv","noise_runs",
                 "noise_summary.csv")
        cp(joinpath(input,file), joinpath(dir,file))
    end
    primary = ["gradient,contrast_recovery_pct,rmse","hand_adjoint,18,3","checkpointed_ad,73,2"]
    write(joinpath(dir,"primary_summary.csv"), join(primary,"\n") * "\n")
    withenv("GPR_DATA"=>dir, "GPR_FIGS"=>dir) do
        skip_export(e) = e isa Expr && e.head === :call && first(e.args) === :savefig ? nothing : e
        Base.include(skip_export, Main, joinpath(@__DIR__, "..", "plotting", "fig_convergence_noise.jl"))
    end
end
@testset "Noise-free curves use the AD reconstruction" begin
    curves = [t.fields[:y] for t in noise.fig.data if get(t.fields,:mode,"") == "lines" &&
              get(get(t.fields,:line,Dict()),:dash,"") == "dot"]
    @test curves == [[73,73],[2,2]]
end
