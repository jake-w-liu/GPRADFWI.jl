using GPRADFWI, Test

@testset "Documented 3D checkpoint counts" begin
    # Check the numeric examples in the public help against independent
    # counts of the saved boundaries and the forward steps that reach them.
    source = read(joinpath(@__DIR__, "..", "src", "ad3d.jl"), String)
    rows = eachmatch(r"(?m)^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(-|\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*$", source)
    levels = Set{Bool}()
    for row in rows
        nt, block = parse.(Int,row.captures[1:2])
        nested = row.captures[3] != "-"
        per = nested ? parse(Int,row.captures[3]) ÷ block : cld(nt,block)
        segments = collect(Iterators.partition(collect(1:block:nt),per))
        boundaries = length(segments)-1 + maximum(length,segments)-1
        replayed = first(last(segments))-1 + sum(s -> last(s)-first(s),segments)
        @test parse(Int,row.captures[4]) == boundaries
        @test parse(Int,row.captures[5]) == replayed
        push!(levels,nested)
    end
    @test levels == Set((false,true))
end
