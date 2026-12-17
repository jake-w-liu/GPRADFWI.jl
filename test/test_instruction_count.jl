using Test

# The counter of executed instructions and the memory trace, in a child process: the counter installs a
# trap handler, and the trace sets debug registers of its thread. Both need a C compiler (GPR_CC, or gcc on
# Windows and cc on Linux); the counter runs on x86-64 Windows and Linux, the trace on x86-64 Windows.
@testset "Counts of executed instructions and the memory trace" begin
    compiler = get(ENV, "GPR_CC", Sys.iswindows() ? "gcc" : "cc")
    supported = Sys.ARCH === :x86_64 && (Sys.iswindows() || Sys.islinux()) && !isnothing(Sys.which(compiler))
    if !supported
        @info "Skipping the instruction counter: it needs an x86-64 processor with Windows or Linux and the C compiler $compiler"
        @test_skip false
    else
        child = joinpath(@__DIR__, "instruction_count_child.jl")
        output = read(`$(Base.julia_cmd()) --startup-file=no --threads=1,0 --project=$(Base.active_project()) $child`, String)
        # The line whose words before the number are exactly `name`.
        value(name) = parse(Int, last(split(only(filter(l -> rsplit(l, ' '; limit=2)[1] == name, split(output, '\n'; keepempty=false))))))
        @test value("point cost") > 0
        # Equal increments: every iteration of the loop counts the same instructions.
        @test value("loop 2000") - value("loop 1000") == value("loop 3000") - value("loop 2000") > 0
        @test value("loop repeat") == value("loop 2000")
        # An active point adds nothing to the count, and the skipped instances add exactly their count.
        @test value("parts skipping") == value("parts full") == value("parts off")
        @test value("parts skipped") == 38
        @test value("parts values equal") == 1
        @test value("bare parts") == 0
        @test value("bare count") == value("parts off")
        # A heavier first instance: verified after three equal instances, with the exact total.
        @test value("recovered") == value("recovered complete")
        @test value("recovered skipped") == 26
        @test value("recovered first excess") > 0
        # Predicted parts add exactly what stepping through them counts.
        @test value("sweep predicted") == value("sweep complete")
        @test value("sweep predicted parts") == 5
        @test value("sweep slope") > 0
        @test value("tail predicted") == value("tail complete")
        @test value("tail skipped") == 0
        @test value("long blocks skipped") == 5
        @test value("full mode skipped") == 0
        @test value("full mode count") == value("full mode reference")
        @test value("resumed prediction") == 5
        @test value("resumed repeats") > 0
        @test value("still disabled") == 0
        @test value("restored disabled") == 1
        if Sys.iswindows()
            @test value("allocating repeat") == value("allocating")
            @test value("allocator calls") == 400
            # Ten blocks of 1064 to 1640 bytes, all freed again.
            @test value("traced bytes") == sum(1000 + 64k for k in 1:10)
            @test value("traced live") == 0
            @test value("reused bytes") == 1024
            @test value("largest block") == 2048
        end
    end
end
