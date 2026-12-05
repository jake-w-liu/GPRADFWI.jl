module DipoleComparison3D

using GPRADFWI, DelimitedFiles, LinearAlgebra

const components = (:Ex, :Ey, :Ez, :Hx, :Hy, :Hz)
const reference_file = joinpath(@__DIR__, "..", "benchmarks", "reference3d", "dipole.csv")

function comparison(; backend=nothing, precision=GPRADFWI._field_precision(backend))
    values = readdlm(reference_file, ',', Float64; skipstart=1)
    grid = YeeGrid3D(31, 29, 29; spacing=(0.010, 0.009, 0.008), dt=values[1,1], npml=0)
    model = DebyeModel3D(3.24, 0.004)
    # gprMax stores zero-based edge and face anchors. The two currents are
    # independently sampled half a time step before the electric field.
    sources = [YeePoint3D(10,13,11,:Ez), YeePoint3D(13,18,13,:Ex)]
    receivers = [YeePoint3D(x,y,z,c) for (x,y,z) in ((18,17,17), (16,9,18))
                                     for c in components]
    waves = [values[:,2], values[:,3]]
    shots = forward3d_survey(grid,model,sources,[receivers,receivers],waves;backend,precision)
    combined = shots[1] + shots[2]
    reference = @view values[:,4:end]
    return map(axes(reference,2)) do channel
        truth = @view reference[:,channel]
        residual = view(combined,:,channel) - truth
        norm(truth) > 0 || error("empty reference signal at channel $channel")
        (; receiver=cld(channel,6), component=components[mod1(channel,6)],
           relative_l2=norm(residual)/norm(truth), reference_peak=maximum(abs,truth))
    end
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    using .DipoleComparison3D: comparison
    isempty(ARGS) || error("usage: julia --project=. examples/compare_gprmax3d.jl")
    println("receiver,component,relative_l2,reference_peak")
    for result in comparison()
        println(join(values(result),','))
        result.relative_l2 < 5e-9 || error("gprMax waveform discrepancy at $(result.component)")
    end
end
