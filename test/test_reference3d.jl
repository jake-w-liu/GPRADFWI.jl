using Test, GPRADFWI
include(joinpath(@__DIR__, "..", "examples", "compare_gprmax3d.jl"))

function test_reference3d(backend=nothing; precision=GPRADFWI._field_precision(backend))
    @testset "Independent 3D gprMax waveforms ($precision, $(typeof(backend)))" begin
        rows = DipoleComparison3D.comparison(;backend,precision)
        @test length(rows) == 12
        for r in rows
            @test r.relative_l2 < (precision === Float64 ? 5e-9 : 3e-5)
        end
    end
    @testset "Independent 3D gprMax material derivatives ($precision, $(typeof(backend)))" begin
        rows = DipoleComparison3D.gradient_comparison(;backend,precision)
        @test length(rows)==4
        for r in rows
            @test r.step_relative_change < 1e-4
            @test r.relative_error < (precision===Float64 ? 2e-8 : 3e-5)
        end
    end
end
