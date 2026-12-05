module Inversion3DReplayTests

using Test
include(joinpath(@__DIR__,"..","examples","run_inversion3d.jl"))
using .Inversion3DExample: CASES, problem, rows_from_csv, validate_replay_setup

@testset "Archived 3D acquisition, truth and priors" begin
    ctx=problem()
    rows=rows_from_csv(joinpath(@__DIR__,"..","benchmarks","results","inversion3d.csv"))
    @test Tuple(getproperty.(rows,:case))==CASES
    for row in rows
        bands=validate_replay_setup(ctx,row)
        @test length(ctx.train)*length(bands)==parse(Int,row.fitted_gathers)
    end
    row=only(filter(r->r.case=="fitted_geometry_four_properties",rows))
    for (key,wrong) in ((:true_sigma_contrast_Spm,"0.004"),(:true_target_strength,"2.8"),
                        (:dt_s,"1e-11"),(:dx_m,"0.011"),(:fitted_frequencies_hz,"650000000"),
                        (:supplied_target_support,"true"),(:spatial_prior,"true_support"),
                        (:first_pole,"specified_true_3d_map"),(:second_pole,"fitted"))
        altered=merge(row,NamedTuple{(key,)}((wrong,)))
        @test_throws "incorrect $(row.case) metadata $key" validate_replay_setup(ctx,altered)
    end
end

end
