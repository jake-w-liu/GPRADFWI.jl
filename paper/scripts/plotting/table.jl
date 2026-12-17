"""Read unquoted experiment tables. Empty numeric entries are NaNs.
Keep tokens unchanged for commit identifiers, labels and entirely empty columns."""
function read_experiment_table(path)
    lines = readlines(path)
    filter!(line -> !startswith(line, '#') && !isempty(strip(line)), lines)
    isempty(lines) && error("no header in $path")
    names = Symbol.(split(first(lines), ','))
    n = length(lines) - 1
    cells = [Vector{SubString{String}}(undef, n) for _ in names]
    for k in 1:n
        width = 0
        for (j, value) in enumerate(eachsplit(lines[k+1], ','; keepempty=true))
            j <= length(names) || error("wrong column count (extra field) in data row $k of $path")
            cells[j][k] = value
            width = j
        end
        width == length(names) || error("wrong column count (missing field) in data row $k of $path")
    end
    function column(name, tokens)
        # Abbreviated Git IDs can contain only digits or look like 24116e3.
        name === :package_commit && return String.(tokens)
        values = Vector{Float64}(undef, n)
        filled = false
        for (k, token) in enumerate(tokens)
            if isempty(token)
                values[k] = NaN
            else
                value = tryparse(Float64, token)
                isnothing(value) && return String.(tokens)
                values[k] = value
                filled = true
            end
        end
        return filled ? values : String.(tokens)
    end
    return NamedTuple{Tuple(names)}(Tuple(map(column, names, cells)))
end
