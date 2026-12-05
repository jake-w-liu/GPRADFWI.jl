module DipoleComparison3D

using GPRADFWI, DelimitedFiles, LinearAlgebra

const components = (:Ex, :Ey, :Ez, :Hx, :Hy, :Hz)
const reference_file = joinpath(@__DIR__, "..", "benchmarks", "reference3d", "dipole.csv")

function reference_shots(backend,precision)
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
    return (;grid,model,sources,receivers,waves,shots,combined,reference)
end

function comparison(; backend=nothing, precision=GPRADFWI._field_precision(backend))
    (;combined,reference) = reference_shots(backend,precision)
    return map(axes(reference,2)) do channel
        truth = @view reference[:,channel]
        residual = view(combined,:,channel) - truth
        norm(truth) > 0 || error("empty reference signal at channel $channel")
        (; receiver=cld(channel,6), component=components[mod1(channel,6)],
           relative_l2=norm(residual)/norm(truth), reference_peak=maximum(abs,truth))
    end
end

function gradient_comparison(;backend=nothing,precision=GPRADFWI._field_precision(backend))
    q = reference_shots(backend,precision)
    table = readdlm(joinpath(dirname(reference_file),"material_gradients.csv"),',';skipstart=1)
    rows = NamedTuple[]
    energy = vec(sum(abs2,q.reference;dims=1))
    # Scaling a cotangent and undoing the scale after applying the linear
    # transpose preserves the objective derivative. It also keeps small
    # receiver perturbations representable beside the Float32 primal signal.
    for (group,ids) in (("electric",[1,2,3,7,8,9]),("magnetic",[4,5,6,10,11,12]))
        # Each loss is the mean half-squared signal energy in six channels,
        # individually normalized by the fixed reference energy. Both dipoles
        # are active, so both Jacobian transposes receive the same combined seed.
        gain = length(ids)*maximum(energy)
        seed = zeros(Float64,size(q.combined))
        for i in ids
            seed[:,i] = (gain/(length(ids)*energy[i])) .* view(q.combined,:,i)
        end
        de,ds = 0.0,0.0
        for i in eachindex(q.sources)
            effective_data = q.shots[i] - seed
            r = gradient3d(q.grid,q.model,q.sources[i],q.receivers,q.waves[i],effective_data;backend,precision)
            de += sum(r.gradient.eps_inf)/gain
            ds += sum(r.gradient.sigma)/gain
        end
        for (parameter,value) in (("eps_inf",de),("sigma",ds))
            estimates = table[(table[:,1].==group) .& (table[:,2].==parameter),:]
            sortrows = sortperm(estimates[:,3];rev=true)
            length(sortrows)==2 || error("expected two perturbation sizes for $group $parameter")
            differences = [(row[5]-row[4])/(2row[3]) for row in eachrow(estimates)]
            all(isapprox.(differences,estimates[:,6];rtol=8eps(Float64))) || error("inconsistent gprMax energy difference")
            coarse,fine = differences[sortrows]
            estimates[sortrows[1],3] == 2estimates[sortrows[2],3] || error("invalid reference steps")
            reference = (4fine-coarse)/3
            push!(rows,(;channels=group,parameter,adjoint=value,gprmax_derivative=reference,
                         step_relative_change=abs(fine-coarse)/abs(reference),relative_error=abs(value-reference)/abs(reference)))
        end
    end
    return rows
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    using .DipoleComparison3D: comparison,gradient_comparison
    isempty(ARGS) || error("usage: julia --project=. examples/compare_gprmax3d.jl")
    println("receiver,component,relative_l2,reference_peak")
    for result in comparison()
        println(join(values(result),','))
        result.relative_l2 < 5e-9 || error("gprMax waveform discrepancy at $(result.component)")
    end
    println("channels,parameter,adjoint,gprmax_derivative,step_relative_change,relative_error")
    for result in gradient_comparison()
        println(join(values(result),','))
        result.relative_error < 2e-8 || error("gprMax material derivative discrepancy for $(result.parameter)")
    end
end
