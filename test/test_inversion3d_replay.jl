module Inversion3DReplayTests

using Test
include(joinpath(@__DIR__,"..","examples","run_inversion3d.jl"))
using .Inversion3DExample: CASES, problem, rows_from_csv, validate_replay_setup

@testset "Weighted training vectors keep shot, receiver and time order" begin
    pack=Inversion3DExample.weighted_traces
    a=[[3. 5.; 4. 9.],reshape([4.,6.,1.],3,1)]
    b=[ones(2,2),fill(2.,3,1)]
    w=[2.,.25]
    expected=[4.,6.,8.,16.,.5,1.,-.25]
    saved=pack(a,b,w)
    @test saved==expected
    @test pack([Float32.(a[1])],b[1:1],w[1:1])==expected[1:4]
    a[1][1]+=1
    @test first(pack(a,b,w))==6
    @test saved==expected
    @test_throws DimensionMismatch pack(a,reverse(b),w)
    @test_throws DimensionMismatch pack(a,b,w[1:1])
    records=[fill(1.,500,40),fill(3.,200,40)]
    host=zero.(records)
    bytes=sizeof(pack(records,host,w))
    # Allow 4 KiB for vector metadata and runtime overhead, far below one extra gather.
    @test @allocated(pack(records,host,w)) <= bytes+4096
end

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
