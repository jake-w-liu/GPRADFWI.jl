using Test, DelimitedFiles
include(joinpath(@__DIR__,"..","data_generation","common.jl"))
include(joinpath(PKG,"examples","scenes3d.jl"))

@testset "Cylinder antennas lie at the midpoints of their Yee edges" begin
    scene = cylinder3d_scene()
    antennas = vcat(scene.sources,scene.receivers)
    labels = vcat(fill("source",length(scene.sources)),fill("receiver",length(scene.receivers)))
    function check_table(path)
        rows, header = readdlm(path,',',Any;header=true,comments=true)
        @test vec(header) == ["item","component","x_m","y_m"]
        @test rows[:,1] == labels
        @test rows[:,2] == [String(p.component) for p in antennas]
        # The lower endpoint is the integer anchor. The upper endpoint is
        # one grid spacing away along the component and identical across it.
        for (axis,component,indices) in ((1,:Ex,[p.ix for p in antennas]),(2,:Ey,[p.iy for p in antennas]))
            lo = (indices .- 1) .* scene.grid.spacing[axis]
            hi = lo .+ [(p.component == component ? scene.grid.spacing[axis] : 0.) for p in antennas]
            @test all(isapprox.(rows[:,2+axis],(lo .+ hi)./2;atol=2eps(scene.spacing*maximum(indices))))
        end
    end
    check_table(joinpath(DATA_ROOT, "inversion3d_geometry.csv"))
    mktempdir() do dir
        path = joinpath(dir,"geometry.csv")
        write_cylinder_geometry(path,scene)
        @test readline(path) == "# " * provenance(threads=false)
        @test !occursin("threads=", readline(path))
        check_table(path)
    end
end
