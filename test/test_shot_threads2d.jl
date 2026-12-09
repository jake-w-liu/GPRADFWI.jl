# With several Julia threads, the 2D drivers run the forward solves of an
# objective evaluation and the shots of the hand-adjoint gradient on separate
# tasks. The results must equal those of a one-thread process in every digit,
# both on default threads (`--threads=3`) and on interactive threads behind
# one default thread (`--threads=1,3`).
@testset "2D shots on several threads" begin
    child = joinpath(@__DIR__, "shot_threads2d_child.jl")
    command(threads) = `$(Base.julia_cmd()) --startup-file=no --threads=$threads --project=$(Base.active_project()) $child`
    layouts = ("1", "3", "1,3")
    outputs = fetch.([@async read(command(threads), String) for threads in layouts])   # throws when a child fails
    line(output, name) = only(filter(startswith(name * " "), rstrip.(split(output, '\n'))))
    serial = outputs[1]
    @test line(serial, "shot pool") == "shot pool default 1"
    @test line(serial, "task pools") == "task pools default"
    @test line(serial, "shots on the calling task") == "shots on the calling task 3"
    @test parse(Float64, last(split(line(serial, "misfit reduction")))) < 0.5
    for (output, pool) in zip(outputs[2:3], ("default", "interactive"))
        @test line(output, "shot pool") == "shot pool $pool 3"
        @test line(output, "task pools") == "task pools $pool"
        @test line(output, "shots on the calling task") == "shots on the calling task 0"
        @test line(output, "losses") == line(serial, "losses")
        @test line(output, "model") == line(serial, "model")
    end
    @test all(output -> line(output, "failed shot raises") == "failed shot raises ArgumentError", outputs)
    @test all(output -> line(output, "flushed threads") == "flushed threads 0", outputs)
end
