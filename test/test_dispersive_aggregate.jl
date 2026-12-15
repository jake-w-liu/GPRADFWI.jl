module DispersiveAggregateTests
using Test
include(joinpath(@__DIR__,"..","examples","verify_dispersive_joint.jl"))
using .DispersiveJointVerification: aggregate, replay_hash, Survey, tablerows

@testset "Profile replay uses one difference buffer for all shots" begin
    tolerance=DispersiveJointVerification.profile_tolerance
    train=(;configs=[(;nt=n) for n in (512,512,173,173,128,128)])
    observed=[ones(c.nt,12) for c in train.configs]
    host=[fill(.5,size(o)) for o in observed]
    bands=[1:2,3:4,5:6]
    # Every scattered trace has half the amplitude of the incident plus scattered trace.
    @test tolerance(train,observed,host,bands) ≈ 2eps(Float64)*sqrt(512^2+173^2+128^2)
    @test tolerance(train,observed,host,bands[2:2]) == 2eps(Float64)*173
    @test @allocated(tolerance(train,observed,host,bands)) < sum(sizeof,observed)
    foreach(h->fill!(h,prevfloat(1.)),host)
    @test tolerance(train,observed,host,bands) == 1e-8
end

@testset "Joint summaries reject a stale replay with the same case name" begin
    mktempdir() do dir
        stem="primary_four_material"
        file=stem*"_metrics.csv"
        metrics=joinpath(dir,file)
        model=joinpath(dir,stem*"_model.csv")
        profile=joinpath(dir,stem*"_profile.csv")
        replay=joinpath(dir,"primary_cpu_replay.csv")
        output=joinpath(dir,"dispersive_joint_results.csv")
        id=(;scene="primary",case="four_material")
        score=(;id...,train_snr_db=Inf,train_relative=.012,heldout_clean_relative=.015,
                fitted_band_train_relative=.012)
        Survey.csv(metrics,[score])
        write(model,"x,y,eps\n1,1,5.0\n")
        write(profile,"fixed_sigma_Spm,free_loss\n0.005,0.000216\n")
        r=(;id...,fitted_frequencies_hz="100000000+500000000+900000000",fitted_gathers=15,
            fitted_band_train_relative=.012,all_band_train_position_relative=.012,
            all_band_clean_heldout_relative=.015,input_sha256=replay_hash(dir,file))
        Survey.csv(replay,[r])
        @test aggregate(dir).nmodels==1
        @test !hasproperty(only(tablerows(output)),:input_sha256)
        before=read(output)
        for p in (metrics,model,profile)
            original=read(p)
            write(p,replace(String(copy(original)),".0"=>".1"))
            @test_throws "stale" aggregate(dir)
            @test read(output)==before
            write(p,original)
        end
        Survey.csv(replay,[merge(r,(;fitted_band_train_relative=.037))])
        @test_throws "CPU replay score" aggregate(dir)
        Survey.csv(replay,[r,r])
        @test_throws "duplicate" aggregate(dir)
        Survey.csv(replay,[r])
        acq=joinpath(dir,"primary_all_acquisition.csv")
        Survey.csv(acq,[(;set="train",shot=1,x=1,y=1,frequency_hz=1e8,nt=20,
                         dt_s=1e-12,receiver_count=2,nx=10,ny=10,eligible_cells=5)])
        @test aggregate(dir)==(;nmodels=1,nprofiles=1,ngathers=1)
        outputs=[joinpath(dir,"dispersive_joint_$name.csv") for name in ("profiles","acquisition")]
        @test all(p->length(tablerows(p))==1,outputs)
        # After a successful replay without either optional input, no row
        # from the previous aggregate may survive in the output directory.
        rm(profile)
        rm(acq)
        @test_throws "stale" aggregate(dir)
        @test all(isfile,outputs)
        Survey.csv(replay,[merge(r,(;input_sha256=replay_hash(dir,file)))])
        for _ in 1:2
            @test aggregate(dir)==(;nmodels=1,nprofiles=0,ngathers=0)
            @test all(!ispath,outputs)
            @test length(tablerows(output))==1
        end
    end
end
end
