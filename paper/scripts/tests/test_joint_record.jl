using Test, Random, Statistics
include(joinpath(@__DIR__, "..", "data_generation", "joint_record.jl"))

@testset "Joint trace matches the full-grid contrast for each accepted model" begin
    rng = MersenneTwister(715)
    window = falses(200,170)
    window[75:125,85:125] .= true
    for mask in (window, window .& (rand(rng,size(window)...) .> .1)), fixed in (false, true)
        target = mask .& (rand(rng,size(mask)...) .< .15)
        around = mask .& .!target
        eh = 3 .+ rand(rng,size(mask)...)
        sh = .01rand(rng,size(mask)...)
        start = eh .+ rand(rng,size(mask)...)
        trace = NamedTuple[]
        record = joint_recorder(trace, mask, target, start, eh, sh, fixed)
        contrast(m,bg) = mean((m .- bg)[target]) - mean((m .- bg)[around])
        for i in 0:3
            e, s = copy(start), copy(sh)
            fixed || (e[mask] .+= rand(rng,count(mask)))
            s[mask] .+= .003rand(rng,count(mask))
            params = fixed ? s[mask] : vec(permutedims(hcat(e[mask],s[mask])))
            state = (; iteration=i, loss_data=1/(i+1), params)
            record(state)
            @test last(trace) == (;iteration=i, data=state.loss_data,
                                  eps_contrast=contrast(e,eh), sigma_contrast=contrast(s,sh))
            # After setup a row should fit comfortably in less than one grid.
            i == 3 && @test (@allocated record(state)) < sizeof(e)
        end
    end
end
