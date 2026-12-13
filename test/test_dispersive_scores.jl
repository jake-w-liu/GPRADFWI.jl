module DispersiveScoreTests
using Random, Statistics, Test
include(joinpath(@__DIR__,"..","examples","run_dispersive_joint.jl"))
using .DispersiveJointExample: weights, relative_scatter

@testset "Joint inversion scores retain band weights and reduction order" begin
    rng=MersenneTwister(75)
    shots()=[randn(rng,n,10) for n in (512,512,153,153,256,256)]
    a,b,h=shots(),shots(),shots()
    bands=[1:2,3:4,5:6]
    energy(x,y,band)=sum(i->sum(abs2,x[i]-y[i]),band)
    expected=reduce(vcat,[fill(inv(sqrt(energy(b,h,band))),length(band)) for band in bands])
    @test weights(b,h,bands)==expected
    for x in (view(a[1],[1,5,7,8],:),PermutedDimsArray(a[2],(2,1)))
        y=cos.(x)
        @test DispersiveJointExample.difference_energy!(Float64[],x,y)==sum(abs2,x-y)
    end
    for group in (bands,bands[2:2],reverse(bands))
        @test relative_scatter(a,b,h,group)==sqrt(mean(energy(a,b,s)/energy(b,h,s) for s in group))
    end
    @test relative_scatter(h,b,h,bands)==1.0
    @test relative_scatter(b,b,h,bands)==0.0
    @test_throws DimensionMismatch weights(b,reverse(h),bands)
    # One large buffer plus runtime metadata must cost less than a full survey.
    bytes=sum(sizeof,a)
    @test @allocated(weights(b,h,bands)) < bytes
    @test @allocated(relative_scatter(a,b,h,bands)) < bytes
end
end
