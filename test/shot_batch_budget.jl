using GPRADFWI, Test

@testset "Ragged Enzyme shot batches" begin
    caller = current_task()
    estimates = Ref(0)
    function bytes(k)
        estimates[] += 1
        # The first three small shots fit together even when the last shot fits alone.
        return k == 4 ? Sys.free_memory() ÷ 2 : 1
    end
    on_caller = GPRADFWI._concurrent_enzyme_shots(k -> current_task() === caller, 1:4, 4;
        bytes, compiled=Set{Any}([nothing]))
    @test on_caller == [false, false, false, true]

    # Even a batch limited to one shot needs only a bounded look ahead per
    # shot. Count estimates independently of operating-system timing.
    estimates[] = 0
    large(k) = (estimates[] += 1; typemax(Int))
    n = 20
    @test GPRADFWI._concurrent_enzyme_shots(identity, 1:n, n;
        bytes=large, compiled=Set{Any}([nothing])) == collect(1:n)
    @test estimates[] <= 2n
end
