module DispersivePairTests
using Test
include(joinpath(@__DIR__,"..","examples","verify_dispersive_joint.jl"))
using .DispersiveJointVerification: result_files, verify

@testset "A partial joint fit cannot silently drop a model or metrics file" begin
    mktempdir() do dir
        function pair(scene,case)
            stem=joinpath(dir,"$(scene)_$case")
            write(stem*"_metrics.csv","scene,case,train_snr_db,heldout_clean_relative\n$scene,$case,Inf,0.15\n")
            write(stem*"_model.csv","x,y\n1,1\n")
            stem
        end
        a=pair("primary","four_material")
        b=pair("primary","four_material_noise")
        c=pair("primary_aperture","four_material")
        @test length(result_files(dir))==3
        @test length(result_files(dir,"primary"))==2
        rm(c*"_model.csv")
        @test length(result_files(dir,"primary"))==2
        @test_throws "missing model" result_files(dir)
        rm(a*"_model.csv")
        @test_throws "missing model" verify(dir,"primary")
        rm(a*"_metrics.csv")
        @test only(result_files(dir,"primary"))==basename(b)*"_metrics.csv"
        write(b*"_metrics.csv","scene,case\nprimary,four_material\n")
        @test_throws "scene or case" result_files(dir,"primary")
        rm(b*"_metrics.csv")
        @test_throws "missing metrics" verify(dir,"primary")
    end
end
end
