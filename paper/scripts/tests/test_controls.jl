using Test

# Exercise the production generator with single-column changes to real rows.
# Set GPR_DATA to the unzipped article tables when testing the package copy.
source = normpath(get(ENV, "GPR_DATA", joinpath(@__DIR__, "..", "..", "data")))
generator = isempty(ARGS) ? joinpath(@__DIR__, "..", "numbers.jl") : abspath(only(ARGS))
function generate_controls(data)
    mktempdir() do out
        withenv("GPR_DATA"=>data, "GPR_PAPER"=>out) do
            m = Module(gensym(:Controls))
            Base.include(m, generator)
            return Base.invokelatest(() -> Dict(m.MACROS))
        end
    end
end

function change_column(path, prefix, name, value)
    lines = readlines(path)
    header = first(filter(line -> !startswith(line, '#'), lines))
    column = only(findall(==(name), split(header, ',')))
    i = only(findall(startswith(prefix), lines))
    fields = String.(split(lines[i], ','))
    fields[column] = string(value)
    lines[i] = join(fields, ',')
    write(path, join(lines, '\n') * "\n")
end

@testset "Conductivity and window controls" begin
    mktempdir() do data
        for dir in ("bench", "joint_runs", "previous")
            cp(joinpath(source,dir), joinpath(data,dir))
        end
        cp(joinpath(source,"primary_summary.csv"), joinpath(data,"primary_summary.csv"))
        window = joinpath(data,"bench","window_cost_primary.csv")
        joint = joinpath(data,"joint_runs","joint_true_model_sigma.csv")
        for (file, prefix, column, value, reason) in (
                (joint,"true_model_sigma,","eps_rmse",1,"true permittivity"),
                (joint,"true_model_sigma,","assumed_poles","host","true permittivity"),
                (joint,"true_model_sigma,","lambda_sigma",1,"true permittivity"),
                (window,"whole_subsurface,","cells",2091,"window geometry"),
                (window,"whole_subsurface,","grid_share",0.1,"window geometry"),
                (window,"whole_subsurface,","block_size",17,"window geometry"),
                (window,"whole_subsurface,","gradient_relative_difference",-1,"two gradients"),
                (window,"whole_subsurface,","paired_hand_over_forward",2,"cost more"),
                (window,"whole_subsurface,","processor",-1,"processor of its bound thread"))
            original = read(file)
            change_column(file,prefix,column,value)
            @test_throws reason generate_controls(data)
            write(file,original)
        end
        for file in (window,joint)
            original = read(file,String)
            write(file,replace(original, r"Julia [\d.]+"=>"Julia 1.0.0"))
            @test_throws "different toolchains" generate_controls(data)
            write(file,original)
        end
        change_column(window,"whole_subsurface,","other_load_processors",18.1)
        # Both costs set, so that the expected ratio does not depend on the measured table.
        change_column(window,"whole_subsurface,","paired_ad_over_forward",8.0)
        change_column(window,"whole_subsurface,","paired_hand_over_forward",3.2)
        macros = generate_controls(data)
        @test macros["numLoadHigh"] == "19"
        @test macros["numRatioHigh"] == "2.5"
        @test macros["numAdForwardHigh"] == "4.5"
        ad3d = joinpath(data,"bench","ad3d.csv")
        original = read(ad3d)
        change_column(ad3d,"cylinder,hand_adjoint,","paired_over_forward",2.3)
        @test_throws "no longer coincide" generate_controls(data)
        write(ad3d,original)
        loops = joinpath(data,"bench","loops_primary.csv")
        change_column(loops,"primary,regions,ad,200,170,1028,2091,7,1028,","paired_over_forward",8.9)
        @test_throws "speed-up does not follow" generate_controls(data)
    end
end
