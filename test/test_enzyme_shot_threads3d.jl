# With several Julia threads, run_fwi3d runs the Enzyme shots of one gradient
# concurrently. A garbage collection during concurrently running Enzyme code
# crashed the process, so a child process with three threads runs a small
# inversion and compares the result with the hand adjoint. With three default
# threads Enzyme generates atomic updates; with one default and three
# interactive threads it does not, and the shots run on the interactive pool.
@testset "3D Enzyme shots on several threads ($threads)" for (threads, pool) in (("3", "default"), ("1,3", "interactive"))
    child = joinpath(@__DIR__, "enzyme_shot_threads3d_child.jl")
    command = `$(Base.julia_cmd()) --startup-file=no --threads=$threads --project=$(Base.active_project()) $child`
    output = read(command, String)   # throws when the child crashes
    @test occursin("shot pool $pool", output)
    value(name) = parse(Float64, only(match(Regex(name * raw" (\S+)"), output).captures))
    @test value("misfit reduction") < 0.9
    # The two gradients are equal to rounding. Three L-BFGS steps amplify that
    # difference to about 1e-12 of a permittivity near 4.
    @test value("model difference") < 1e-9
    @test value("mixed weights model difference") < 1e-9
    @test occursin("warm-up before batches true", output)
    @test occursin("failed shot raises DomainError", output)
    # No thread keeps the subnormal mode of the solvers after they return.
    @test occursin("flushed threads 0", output)
    @test occursin("collector runs after spawned calls true", output)
    @test occursin("collector runs after overlapping calls true", output)
    @test occursin("caller stays unpinned true", output)
    @test occursin("busy default thread does not delay the call true", output)
    # Two interrupts of the pause leave the collector off until every shot ends; an interrupt
    # while the pause waits for the lock of its table still resumes the collector.
    @test occursin("interrupted pause outlasts the shots true", output)
    @test occursin("interrupted resume true", output)
end
