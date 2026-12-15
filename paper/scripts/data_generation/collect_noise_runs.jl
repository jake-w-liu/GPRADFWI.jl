# Gather the summaries of the noisy inversions (exp_noise.jl writes one file per noise level
# and seed to data/noise_runs) into one table, data/noise_summary.csv, which Fig. 5 plots.
# The rows keep the order of the sorted file names, as the figure read them before.
#   julia collect_noise_runs.jl
const DATA_ROOT = normpath(get(ENV, "GPR_DATA", joinpath(@__DIR__, "..", "..", "data")))
const DATA = haskey(ENV, "GPR_SMOKE") ? joinpath(DATA_ROOT, "smoke") : DATA_ROOT
dir = joinpath(DATA, "noise_runs")
files = sort(filter(endswith(".csv"), readdir(dir)))
isempty(files) && error("no noise runs in $dir")
header = ""
rows, comments = String[], String[]
for file in files
    lines = readlines(joinpath(dir, file))
    for line in filter(startswith('#'), lines)
        line in comments || push!(comments, line)
    end
    data = filter(line -> !startswith(line, '#') && !isempty(strip(line)), lines)
    length(data) == 2 || error("$file must hold a header and one row")
    isempty(header) && (global header = first(data))
    first(data) == header || error("$file has other columns than the first run")
    # Noise rows contain unquoted, nonempty fields. A truncated write can
    # leave the header intact even when the numeric row is incomplete.
    fields = split(last(data), ','; keepempty=true)
    length(fields) == length(split(header, ',')) && all(x -> !isempty(strip(x)), fields) ||
        error("$file has a missing or extra field in its noise row")
    push!(rows, last(data))
end
path = joinpath(DATA, "noise_summary.csv")
mktemp(DATA) do temporary, io
    println(io, "# The ", length(files), " runs of data/noise_runs in the order of their file names (collect_noise_runs.jl).")
    foreach(comment -> println(io, comment), comments)
    println(io, header)
    foreach(row -> println(io, row), rows)
    close(io)
    # Never remove an existing destination on a failed rename.
    Base.Filesystem.rename(temporary, path)
end
println("wrote ", length(rows), " rows to ", path)
