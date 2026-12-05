using DelimitedFiles, Statistics, Printf

# Read numerical columns under their original headings. Coordinate keys allow
# estimated and true maps to have different row orders without changing RMSE.
function read_columns(path, names)
    data, header = readdlm(path, ',', Float64; header=true, comments=true, comment_char='#')
    cols = map(names) do name
        i = findfirst(==(name),vec(header))
        isnothing(i) && error("missing column $name in $path")
        data[:,i]
    end
    !isempty(data) && all(col -> all(isfinite,col),cols) || error("nonfinite or empty data in $path")
    return cols
end

function read_permittivity(path)
    x,y,e = read_columns(path,("x_cm","depth_cm","eps_inf"))
    values = Dict(zip(zip(x,y),e))
    length(values) == length(e) || error("duplicate grid coordinates in $path")
    return values
end

"""
    summarize_reconstructions(directory, io=stdout)

Recompute peak recovery and RMSE over every exported inversion cell and objective
reduction over the accepted iterations of the associated single and joint runs.
Supply one run directory per call to keep acquisition and optimizer histories paired.
"""
function summarize_reconstructions(directory, io=stdout)
    println(io,"case,cells,accepted_iterations,loss_initial,loss_final,loss_reduction_pct,eps_peak_true,eps_peak_est,eps_peak_recovery_pct,eps_rmse")
    for (label,prefix,quantity) in (("single","fwi_large",""),("joint","fwi_joint","eps_"))
        stem = joinpath(directory,prefix*"_reconstruction_2d_"*quantity)
        truth = read_permittivity(stem*"true.csv")
        estimate = read_permittivity(stem*"estimated.csv")
        keys(truth) == keys(estimate) || error("true and estimated grid coordinates differ")
        it, loss = read_columns(joinpath(directory,prefix*"_convergence.csv"),("iteration","loss"))
        it == 0:length(it)-1 || error("iterations must be consecutive from zero")
        all(>=(0),loss) && first(loss)>0 || error("invalid least-squares objective history")
        t, e = maximum(values(truth)), maximum(values(estimate))
        t > 0 || error("true peak permittivity must be positive")
        rmse = sqrt(mean((estimate[k]-v)^2 for (k,v) in truth))
        @printf(io,"%s,%d,%d,%.12g,%.12g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
                label,length(truth),last(it),first(loss),last(loss),100*(1-last(loss)/first(loss)),
                t,e,100*e/t,rmse)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS)==1 || error("usage: summarize_reconstructions.jl data_directory")
    summarize_reconstructions(only(ARGS))
end
