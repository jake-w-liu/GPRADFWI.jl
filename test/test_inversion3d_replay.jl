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
    samples=sum(length,records)
    # The allocator can round a large vector up to a platform-specific size.
    # Measure one live output vector and retain the 4 KiB allowance for overhead.
    bytes=@allocated Base.donotdelete(Vector{Float64}(undef,samples))
    @test bytes >= samples*sizeof(Float64)
    @test (@allocated Base.donotdelete(pack(records,host,w))) <= bytes+4096
end

@testset "Scalar trial costs and band scores reuse storage" begin
    ex=Inversion3DExample
    a=[reshape(sin.(1.:(n*20)),n,20) for n in (400,400,180,180,120,120)]
    b=[cos.(r) for r in a]
    host=map(r->fill(.125,size(r)),a)
    w=collect(.25:.25:1.5)
    bands=[1:2,3:4,5:6]
    energy(x,y,s)=sum(k->sum(abs2,x[k]-y[k]),s)
    ratios=[energy(a,b,s)/energy(b,host,s) for s in bands]
    @test ex.band_error_ratios(a,b,host,bands)==ratios
    views=map(x->view(x,[1,5,7,8],:),a)
    zeros_like=map(zero,views)
    @test ex.band_energy!(Float64[],views,zeros_like,1:2)==energy(views,zeros_like,1:2)
    @test ex.band_errors(a,b,host,bands)==sqrt.(ratios)
    @test ex.band_errors(a,b,host,[[1],[3],[5]])==
          [sqrt(energy(a,b,[k])/energy(b,host,[k])) for k in (1,3,5)]
    @test @allocated(ex.band_errors(a,b,host,bands)) <= maximum(sizeof,a)+4096
    stack(x)=reduce(vcat,[vec(w[i]*(x[i]-host[i])) for i in eachindex(x)])
    data=stack(b)
    work=similar(data)
    for pred in (a,b,a)
        @test ex.trial_loss!(work,pred,host,w,data)==sum(abs2,stack(pred)-data)/2
    end
    @test data==stack(b)
    @test @allocated(ex.trial_loss!(work,a,host,w,data)) <= 4096
end

@testset "The 3D image threshold separates adjacent contrast levels" begin
    grid=(;spacing=(.01,.01,.01))
    host=fill(4.,8,8,8)
    mask=falses(size(host))
    mask[2:7,2:7,2:7].=true
    # The only nonempty split isolates one cell. Some interior thresholds
    # round to the lower level and would leave the lower class empty.
    image=fill(12.,size(host))
    image[3,3,3]=nextfloat(12.)
    seed=only(Inversion3DExample.image_seeds(grid,mask,image,host))
    @test seed[1:3]==[3.,3.,3.]
    @test last(seed)==image[3,3,3]
end

# The archived fits come with the tables of the article (benchmarks/results); a checkout without them
# skips this check.
const ARCHIVED_3D = joinpath(@__DIR__,"..","benchmarks","results","inversion3d.csv")
isfile(ARCHIVED_3D) || @info "No archived 3D fits in benchmarks/results; their metadata check is skipped"
isfile(ARCHIVED_3D) && @testset "Archived 3D acquisition, truth and priors" begin
    ctx=problem()
    rows=rows_from_csv(ARCHIVED_3D)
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
