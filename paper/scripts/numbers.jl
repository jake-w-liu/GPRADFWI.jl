# Every number quoted in the manuscript, computed from the data tables and
# written as LaTeX macros, so that text, tables and abstract cannot disagree.
#   julia numbers.jl
# A macro whose table is missing is written as "??" and listed on the terminal.
using Statistics, Printf

const HERE = @__DIR__
# GPR_DATA names another data folder, as for the experiment and figure scripts.
const DATA = normpath(get(ENV, "GPR_DATA", joinpath(HERE, "..", "data")))
const BENCH = joinpath(DATA, "bench")
# GPR_PACKAGE names the package checkout, as for the launchers in data_generation/. Without it the
# package is the repository that holds this script (in its folder paper/scripts), or the checkout next to it.
const PACKAGE = get(ENV, "GPR_PACKAGE", isfile(joinpath(HERE, "..", "..", "Project.toml")) ? joinpath(HERE, "..", "..") :
                                                                                           joinpath(HERE, "..", "GPRADFWI.jl"))
# The 3D checks of the solver: cavity, CPML, interface, resources and gprMax (run_validation.sh).
const VALIDATION = joinpath(DATA, "validation")
# The folder of the manuscript that reads the macros, or the folder out next to the scripts; GPR_PAPER names another one.
const PAPER = normpath(get(ENV, "GPR_PAPER", isdir(joinpath(HERE, "..", "paper_revise2")) ? joinpath(HERE, "..", "paper_revise2") :
                                                                                         joinpath(HERE, "..", "out")))
const OUT = joinpath(PAPER, "numbers.tex")

# ---------------------------------------------------------------- tables
"Columns of a CSV file with `#` comment lines, as a NamedTuple of vectors."
function table(path)
    lines = filter(l -> !startswith(l, '#') && !isempty(strip(l)), readlines(path))
    names = Symbol.(split(first(lines), ','))
    # Split directly into columns. Keep the source tokens for mixed columns
    # and parse each filled numeric field only once.
    cells = [Vector{SubString{String}}(undef, length(lines) - 1) for _ in names]
    for k in 2:length(lines)
        width = 0
        for (j, value) in enumerate(eachsplit(lines[k], ','; keepempty=true))
            j <= length(names) || error("extra field in data row $(k-1) of $path")
            cells[j][k-1] = value
            width = j
        end
        width == length(names) || error("missing field in data row $(k-1) of $path")
    end
    function column(k)
        tokens = cells[k]
        values = Vector{Float64}(undef, length(tokens))
        filled = false
        for (j, token) in enumerate(tokens)
            if isempty(token)
                values[j] = NaN
            else
                value = tryparse(Float64, token)
                isnothing(value) && return String.(tokens)
                values[j] = value
                filled = true
            end
        end
        return filled ? values : String.(tokens)
    end
    return NamedTuple{Tuple(names)}(Tuple(column(k) for k in eachindex(names)))
end
comment(path) = first(filter(startswith('#'), readlines(path)))
"Row `k` of the table `t`."
at(t, k) = map(c -> c[k], t)
"The single row of `t` in which column `key` equals `value`."
row(t, key, value) = at(t, only(findall(==(value), getproperty(t, key))))
only_row(t) = at(t, only(eachindex(first(t))))

# A wholly absent study can be unavailable in a partial export. Once a
# result is supplied, its supporting records must also be present.
function required_table(path)
    isfile(path) || error("missing supporting table $path")
    return table(path)
end

function keyed_rows(t, key, name)
    rows = Dict(key(r) => r for r in (at(t, k) for k in eachindex(first(t))))
    length(rows) == length(first(t)) || error("duplicate key in $name")
    return rows
end

# Only recomputed quantities need a tolerance. Summing 35,972 positive
# terms in a different voxel order can accumulate n * eps(Float64) error.
agrees(x, y) = isfinite(x) && isfinite(y) && isapprox(x, y; rtol=1e-11)

function check_cap(r, expected, label)
    !hasproperty(r, :iteration_cap) || r.iteration_cap == expected ||
        error("$label requires iteration_cap=$expected")
    isinteger(r.iterations) && 0 < r.iterations <= expected ||
        error("invalid completed iteration count for $label")
end

function check_history(s, h, label)
    h.iteration == 0:s.iterations || error("incomplete or repeated iteration sequence for $label")
    # All three terms are sums of squares with nonnegative weights.
    all(column -> all(x -> isfinite(x) && x >= 0, column),
        (h.data, h.reg_eps, h.reg_sigma, h.gradient_norm)) &&
        all(k -> agrees(h.total[k], h.data[k] + h.reg_eps[k] + h.reg_sigma[k]), eachindex(h.iteration)) &&
        all(<(0), diff(h.total)) || error("invalid objective history for $label")
    (first(h.data), last(h.data)) == (s.data_initial, s.data_final) &&
        agrees(s.data_reduction_pct, 100 * (1 - last(h.data) / first(h.data))) ||
        error("summary and data history disagree for $label")
end

function check_primary(ad, hand, h, m)
    check_cap(ad, 300, "primary AD")
    check_cap(hand, 300, "primary hand adjoint")
    ad.iterations < 300 || error("the primary AD run did not stop on a failed line search")
    check_history(ad, h, "primary AD")
    (first(h.total), last(h.total)) == (ad.loss_initial, ad.loss_final) &&
        agrees(ad.loss_reduction_pct, 100 * (1 - last(h.total) / first(h.total))) ||
        error("primary loss history and summary disagree")
    all(r -> hasproperty(r, :iteration_cap) && hasproperty(r, :stop_reason), (ad, hand)) ||
        error("new primary summaries require iteration_cap and stop_reason on both rows")
    ad.stop_reason == "line_search" || error("primary AD stop_reason must be line_search")
    hand.stop_reason in ("iteration_limit", "projected_gradient", "line_search") &&
        (hand.stop_reason == "iteration_limit") == (hand.iterations == hand.iteration_cap) ||
        error("primary hand adjoint has an inconsistent stop_reason")
    # The stored gradient is unprojected. Unit scaling and interior
    # endpoints make its norm equal to the optimizer's stopping norm.
    # Independent geometry of the primary problem, including the cells outside
    # the window shown in the acquisition panel. File order is immaterial.
    length(m.i) == 200 * 170 && allunique(zip(m.i, m.j)) &&
        all(in(1:200), m.i) && all(in(1:170), m.j) &&
        all(k -> m.x_m[k] == (m.i[k] - 0.5) * 0.005 &&
                 m.depth_m[k] == (m.j[k] - 25) * 0.005, eachindex(m.i)) ||
        error("invalid primary map coordinates")
    window = in.(m.i, Ref(75:125)) .& in.(m.j, Ref(85:125))
    m.in_window == window && count(window) == ad.parameters == hand.parameters ||
        error("primary window disagrees with the map or summary")
    for field in (m.eps_host, m.eps_ad, m.eps_hand)
        all(x -> 1 < x < 25, field[window]) || error("primary endpoint at or outside the bounds")
    end
    disk = (m.i .- 100).^2 .+ (m.j .- 105).^2 .<= 100
    all(==(4), m.eps_host[window]) && all(==(15), m.eps_true[disk]) &&
        (m.eps_true .!= m.eps_host) == disk || error("invalid primary target or host")
    for (s, field) in ((ad, m.eps_ad), (hand, m.eps_hand))
        values = field[disk]
        # The host and the inclusion are uniform. This also checks the sign
        # and denominator of the target-mean recovery used in the noise plot.
        agrees(s.target_mean, mean(values)) && s.target_extreme == maximum(values) &&
            agrees(s.contrast_recovery_pct, 100 * (mean(values) - 4) / (15 - 4)) ||
            error("primary target summary and map disagree for $(s.gradient)")
    end
    last(h.gradient_norm) > 1e-10 * first(h.gradient_norm) > 0 ||
        error("primary AD reached the projected gradient tolerance")
    return window
end

# ---------------------------------------------------------------- formats
"`x` with `n` significant figures and thousands separators."
function sig(x, n=3)
    x == 0 && return "0"
    # Round first: 9.97 with two figures is 10, whose first digit stands one place higher.
    r = round(x; sigdigits=n)
    digits = n - 1 - floor(Int, log10(abs(r)) + 1e-9)
    s = digits > 0 ? @sprintf("%.*f", digits, r) : string(round(Int, r))
    whole, frac = occursin('.', s) ? split(s, '.') : (s, "")
    sign = startswith(whole, '-') ? "-" : ""
    whole = lstrip(whole, '-')
    length(whole) > 3 && (whole = replace(whole, r"(?<=\d)(?=(\d{3})+$)" => "{,}"))
    return sign * whole * (isempty(frac) ? "" : "." * frac)
end
# A number of the text must be finite; NaN or Inf in a table stops the build.
fixed(x, d) = (isfinite(x) || error("a number for the text is not finite: $x"); @sprintf("%.*f", d, x))
# Use exact decimal arithmetic up to the last rounding. In binary arithmetic
# the printed pair 2.8 / 1.6 falls just below the tie at 1.75.
function decimal_value(text)
    parts = split(replace(text, "{,}" => ""), 'e')
    mantissa = split(first(parts), '.')
    places = length(mantissa) == 2 ? length(last(mantissa)) : 0
    exponent = length(parts) == 2 ? parse(Int, last(parts)) : 0
    return parse(BigInt, join(mantissa)) * (big(10)//1)^(exponent - places)
end

function ratio_digits(a, b, n)
    q = decimal_value(a) / decimal_value(b)
    iszero(q) && return "0"
    decade = (big(10)//1)^(ndigits(numerator(q)) - ndigits(denominator(q)))
    abs(q) < decade && (decade /= 10)
    unit = decade / big(10)^(n-1)
    return sig(Float64(round(BigInt, q / unit) * unit), n)
end

"""
The quotient to `n` significant figures must also follow from the two values
as printed with `quoted` significant figures.
"""
function derived(numerator, denominator, n=2; quoted=2)
    isfinite(numerator) && isfinite(denominator) && !iszero(denominator) ||
        throw(DomainError((numerator, denominator), "a ratio needs finite values and a nonzero denominator"))
    ratio = ratio_digits(string(numerator), string(denominator), n)
    a, b = sig(numerator, quoted), sig(denominator, quoted)
    shown = ratio_digits(a, b, n)
    ratio == shown || error("the quoted values $a and $b give $shown, not $ratio; revise the text")
    return ratio
end

# Increase the displayed precision only if rounding the inputs would
# change the quoted ratio. Verify it again with the decimal strings.
function ratio_display(a, b; digits=2)
    isfinite(a) && isfinite(b) && !iszero(b) ||
        throw(DomainError((a, b), "a ratio needs finite values and a nonzero denominator"))
    q = ratio_digits(string(a), string(b), 2)
    while digits < 6 && ratio_digits(sig(a, digits), sig(b, digits), 2) != q
        digits += 1
    end
    return (; a=sig(a, digits), b=sig(b, digits), ratio=derived(a, b; quoted=digits))
end

"Format an endpoint of a closed interval without rounding into the interval."
function fixed_bound(x, digits, mode)
    formatted = fixed(x, digits)
    value = parse(Float64, formatted)
    if mode == RoundDown ? value <= x : value >= x
        return formatted
    end
    return fixed(value + copysign(10.0^-digits, x - value), digits)
end
"A percentage as a whole number."
pct(x) = fixed(x, 0)
# A value that the text states as a bound ("at most", "to within", "agree to") is rounded up, so
# that rounding cannot make the bound false.
function upper_bound(x, n)
    isfinite(x) && x >= 0 || error("a bound must be finite and nonnegative")
    rounded = round(x; sigdigits=n)
    rounded >= x && return rounded
    unit = 10.0^(floor(Int, log10(x)) - n + 1)
    return round(rounded + unit; sigdigits=n)
end
sig_up(x, n=1) = sig(upper_bound(x, n), n)
"A percentage rounded up to a whole number, for a bound."
pct_up(x) = string(ceil(Int, x))
signed(x, n=2) = (x < 0 ? "\$-" : "\$+") * sig(abs(x), n) * "\$"
"`x` > 0 as a power of ten with a one-digit mantissa rounded up: every use in the text is a bound."
function power(x)
    x == 0 && return "0"
    mantissa, exponent = split(@sprintf("%.0e", upper_bound(x, 1)), 'e')
    m, e = parse(Int, mantissa), parse(Int, exponent)
    return m == 1 ? "\$10^{$e}\$" : "\$$m\\times10^{$e}\$"
end
count_text(n) = replace(string(round(Int, n)), r"(?<=\d)(?=(\d{3})+$)" => "{,}")
megabytes(b, n=2) = sig(b / 1e6, n)
gigabytes(b, n=2) = sig(b / 1e9, n)

# ---------------------------------------------------------------- output
const MACROS = Pair{String,String}[]
const MISSING = String[]
define(name, value) = push!(MACROS, name => string(value))
"What a macro without data expands to; a macro of table rows must still end its row."
placeholder(name) = occursin("Rows", name) ? "\\textbf{??} \\\\" : "\\textbf{??}"
struct UnavailableInput <: Exception
    message::String
end
Base.showerror(io::IO, err::UnavailableInput) = print(io, err.message)
unavailable(message) = throw(UnavailableInput(message))

"Use placeholders for absent inputs. A failed scientific or numerical check stops generation."
function from(body, names...; partial_benchmark=false)
    start = length(MACROS)
    try
        body()
        emitted = first.(@view MACROS[start+1:end])
        length(emitted) == length(names) && issetequal(emitted, names) ||
            error("the generated macros differ from the list for missing data")
    catch err
        missing_file = (err isa SystemError && err.errnum == Base.Libc.ENOENT) ||
                       (err isa Base.IOError && err.code == Base.UV_ENOENT)
        (missing_file || err isa UnavailableInput || (partial_benchmark && err isa KeyError)) || rethrow()
        resize!(MACROS, start)
        foreach(n -> define(n, placeholder(n)), names)
        push!(MISSING, join(names, ", ") * "  <- " * sprint(showerror, err))
    end
end

# ---------------------------------------------------------------- scene
# Material of the primary scene (examples/full_domain_problem.jl) and derived
# frequency-domain quantities from the Debye permittivity of the manuscript.
const EPS0, C0 = 8.8541878128e-12, 299792458.0
const FC = 500e6
permittivity(f, eps, poles, sigma) = eps + sum(d / (1 + im * 2π * f * t) for (d, t) in poles; init=0.0im) -
                                     im * sigma / (2π * f * EPS0)
"Conductivity with the loss of a Debye pole at frequency `f`."
pole_conductivity(f, d, t) = 2π * f * EPS0 * d * 2π * f * t / (1 + (2π * f * t)^2)
host = (eps=4.0, poles=[(4.0, 0.3e-9)], sigma=0.005)
target = (eps=15.0, poles=[(10.0, 0.5e-9)], sigma=0.001)
let e = permittivity(FC, host.eps, host.poles, host.sigma)
    define("numHostWavelength", sig(100 * C0 / (FC * real(sqrt(e))), 2))
end
define("numPoleLossDifference", sig(1e3 * (pole_conductivity(FC, target.poles[1]...) -
                                           pole_conductivity(FC, host.poles[1]...)), 2))
# Section 3.5 and the response: at 900 MHz (1.8 f_c, the second band of the cross-talk sweep) the extra
# relaxation loss still acts as almost the same conductivity, so that conduction can supply it in both bands.
let extra(f) = pole_conductivity(f, target.poles[1]...) - pole_conductivity(f, host.poles[1]...)
    high = extra(1.8FC)
    band = [extra(f) for f in range(FC, 1.8FC; length=9)]
    # The Discussion says "between 500 and 900 MHz": the whole band, not only its two ends.
    maximum(band) / minimum(band) - 1 < 0.05 || error("the conductivity of the pole loss changes across 500 to 900 MHz; revise Section 3.5")
    define("numPoleLossDifferenceHigh", sig(1e3 * high, 2))
end
# Second pole of the upper layer in the two-pole test (scripts/exp_twopole.jl).
define("numSecondPoleSigma", sig(1e3 * pole_conductivity(FC, 1.0, 2e-9), 2))
define("numSecondPoleEps", sig(1.0 / (1 + (2π * FC * 2e-9)^2), 1))


# ---------------------------------------------------------------- inversions of the permittivity
"Julia version, Enzyme version and processor named in the first comment line of a table."
function toolchain(path)
    m = match(r"Julia ([\d.]+), Enzyme ([\d.]+)(?:, GPRADFWI [\d.]+(?: \([^)]*\))?)?, (.+?), (?:threads|[A-Za-z]+\.)", comment(path))
    isnothing(m) && error("unrecognized provenance line in $path")
    return (julia=String(m[1]), enzyme=String(m[2]), cpu=String(m[3]))
end
# The text names one Julia version, one Enzyme version and one processor for the inversions and
# the timings, so every table that states them must agree.
from("numCpuModel", "numJuliaVersion", "numEnzymeVersion") do
    # The joined 3D table keeps the comment lines of its first part only, so every part is checked,
    # and each part must hold rows.
    parts3d = joinpath.(BENCH, ["ad3d_cylinder.csv", "ad3d_cylinder_blocks.csv", "ad3d_extruded.csv", "ad3d_cylinder_together.csv"])
    all(path -> length(first(table(path))) > 0, parts3d) || error("a part of the 3D table holds no rows")
    timing = vcat(joinpath.(BENCH, ["loops_primary.csv", "loops_fine.csv", "blocks_primary.csv", "split_primary.csv",
                                    "window_cost_primary.csv", "ad3d.csv"]), parts3d)
    previous = joinpath.(DATA, "previous", "bench", ["ad3d_cylinder.csv", "ad3d_cylinder_blocks.csv"])
    control = joinpath(DATA, "joint_runs", "joint_true_model_sigma.csv")
    chains = toolchain.(vcat(joinpath(DATA, "primary_summary.csv"), control, timing, previous))
    allequal(chains) || error("the tables name different toolchains: " * join(unique(chains), "; "))
    c = first(chains)
    # The scatter benchmark uses no AD tool; its Julia version and processor must agree as well.
    m = match(r"Julia ([\d.]+), (.+?), [A-Za-z]+\.", comment(joinpath(BENCH, "scatter_primary.csv")))
    !isnothing(m) && m[1] == c.julia && m[2] == c.cpu || error("the scatter table names another Julia version or processor")
    g = table(joinpath(BENCH, "gradients_primary.csv"))
    all(==(c.julia), string.(g.julia)) && all(==(c.enzyme), string.(g.enzyme)) || error("the gradient table names another toolchain")
    define("numJuliaVersion", c.julia); define("numEnzymeVersion", c.enzyme)
    define("numCpuModel", strip(replace(c.cpu, "(R)" => "", "(TM)" => "")))
end
define("numGpuModel", "NVIDIA RTX PRO 4000 Blackwell")

# Rows of the table of inversions: case, unknowns, iterations, data-misfit
# reduction, contrast recovery, and the RMSE of the starting and the final model.
inversion_rows = Dict{String,String}()
# A mean iteration count is rounded half up; a reduction that would print as
# 100.0 without being complete is written as >99.9.
reduction_text(r) = 99.95 <= r < 100 ? "\$>\$99.9" : fixed(r, 1)
inversion_row(key, case, unknowns, iterations, reduction, recovery, start, final) =
    inversion_rows[key] = "$case & $(count_text(unknowns)) & $(count_text(round(Int, iterations, RoundNearestTiesUp))) & $(reduction_text(reduction)) & " *
                          "$recovery & $(fixed(start, 2)) & $(fixed(final, 2)) \\\\"
window_rmse(t, model) = sqrt(mean(abs2, getproperty(t, model) .- t.eps_true))

primary_final = Ref(NaN)
host_rmse = Ref(NaN)
from("numPrimaryIterations", "numPrimaryHandIterations", "numPrimaryAdHandDiff", "numPrimaryReduction", "numPrimaryPeak",
     "numPrimaryRecovery", "numPrimaryRmse", "numPrimaryDataFinal", "numPrimaryTopRow", "numPrimaryBottomRow",
     "numEdgeShare", "numEdgeCellShare", "numPrimaryTroughAbove", "numPrimaryTroughBelow", "numPrimaryPeakBelowCm",
     "numHostRmse") do
    t = table(joinpath(DATA, "primary_summary.csv"))
    length(t.gradient) == 2 || error("expected one primary row per gradient")
    ad, hand = row(t, :gradient, "checkpointed_ad"), row(t, :gradient, "hand_adjoint")
    primary_final[] = ad.data_final
    define("numPrimaryIterations", count_text(ad.iterations)); define("numPrimaryHandIterations", count_text(hand.iterations))
    define("numPrimaryAdHandDiff", power(max(hand.max_abs_difference_from_ad, 1e-16)))
    # Section 3.2: the two images agree far below any visible difference, and the AD run stops when the
    # line search finds no decrease, below the cap of 300 iterations and above the gradient tolerance.
    hand.max_abs_difference_from_ad <= 1e-4 || error("the images of the two gradients differ visibly; revise Section 3.2")
    history = required_table(joinpath(DATA, "primary_history.csv"))
    m = required_table(joinpath(DATA, "primary_maps.csv"))
    window = check_primary(ad, hand, history, m)
    define("numPrimaryReduction", fixed(ad.data_reduction_pct, 1))
    define("numPrimaryPeak", fixed(ad.target_extreme, 1))
    define("numPrimaryRecovery", pct(ad.contrast_recovery_pct))
    define("numPrimaryRmse", fixed(ad.rmse, 2))
    define("numPrimaryDataFinal", sig(ad.data_final, 3))
    inside = window .& (m.eps_true .!= m.eps_host)
    rows = sort(unique(m.j[inside]))
    mean_row(j) = mean(m.eps_ad[inside .& (m.j .== j)])
    define("numPrimaryTopRow", fixed(mean_row(first(rows)), 1))
    define("numPrimaryBottomRow", fixed(mean_row(last(rows)), 1))
    # Share of the squared error in the cells whose centres lie within three
    # cells of the circle that bounds the target.
    ci, cj = mean(m.i[inside]), mean(m.j[inside])
    # The disk includes the grid points on its horizontal diameter.
    radius = (maximum(m.i[inside]) - minimum(m.i[inside])) / 2
    near = window .& (abs.(hypot.(m.i .- ci, m.j .- cj) .- radius) .<= 3)
    square = abs2.(m.eps_ad .- m.eps_true)
    define("numEdgeShare", pct(100 * sum(square[near]) / sum(square[window])))
    define("numEdgeCellShare", pct(100 * count(near) / count(window)))
    # Lowest values of the image above and below the target, on the column through its centre.
    column = window .& (m.i .== round(Int, ci))
    define("numPrimaryTroughAbove", fixed(minimum(m.eps_ad[column .& (m.j .< first(rows))]), 1))
    define("numPrimaryTroughBelow", fixed(minimum(m.eps_ad[column .& (m.j .> last(rows))]), 1))
    # Depth of the largest value of the image below the centre of the target.
    define("numPrimaryPeakBelowCm", fixed(100 * (m.depth_m[window][argmax(m.eps_ad[window])] - mean(m.depth_m[inside])), 1))
    host_rmse[] = sqrt(mean(abs2, (m.eps_host .- m.eps_true)[window]))
    define("numHostRmse", fixed(host_rmse[], 2))
    agrees(ad.rmse, sqrt(mean(square[window]))) &&
        agrees(hand.rmse, sqrt(mean(abs2, (m.eps_hand .- m.eps_true)[window]))) &&
        hand.max_abs_difference_from_ad == maximum(abs, m.eps_ad .- m.eps_hand) ||
        error("summary and maps of the primary inversion disagree")
    inversion_row("primary", "Primary problem", ad.parameters, ad.iterations, ad.data_reduction_pct,
                  pct(ad.contrast_recovery_pct), host_rmse[], ad.rmse)
end

"Trace of an inversion scored after every iteration (scripts/exp_convergence.jl)."
function convergence(label, root=DATA)
    path = joinpath(root, "$(label)_convergence.csv")
    note = comment(path)
    weight = match(r"_lambda([^_]+)", label)
    expected = isnothing(weight) ? 1.0 : parse(Float64, weight[1])
    recorded = match(r"(?:^|;\s*)lambda=([^;]+)", note)
    !isnothing(recorded) && tryparse(Float64, recorded[1]) == expected ||
        error("penalty weight does not match $label")
    number(key) = parse(Int, match(Regex(key * "=(\\d+)"), note)[1])
    t = table(path)
    iterations = number("iterations completed")
    t.iteration == (0:iterations) || error("incomplete or repeated iteration sequence in $path")
    return (; t, iterations, parameters=number("parameters"),
              gradient=match(r"gradient=(\w+)", note)[1])
end
# The low-penalty profile and its peak come from the same iterate as the trace.
function low_penalty_peak(low, m)
    length(m.i) == low.parameters == 51 * 41 && allunique(zip(m.i, m.j)) &&
        all(in(75:125), m.i) && all(in(85:125), m.j) ||
        error("invalid low-penalty window")
    disk = (m.i .- 100).^2 .+ (m.j .- 105).^2 .<= 100
    target = m.eps_est[disk]
    t = low.t
    m.eps_true == ifelse.(disk, 15, 4) && all(==(4), m.eps_host) &&
        agrees(window_rmse(m, :eps_est), last(t.rmse)) &&
        agrees(mean(target), last(t.target_mean)) && maximum(target) == last(t.target_extreme) &&
        agrees(100 * (mean(target) - 4) / 11, last(t.target_recovery_pct)) ||
        error("low-penalty map and final iterate disagree")
    return maximum(m.eps_est)
end

reduction(t, k=lastindex(t.data)) = 100 * (1 - t.data[k] / first(t.data))
from("numLambdaLowRecovery", "numLambdaLowRmse", "numLambdaHighRecovery", "numLambdaZeroRecovery",
     "numLambdaZeroBestRmse", "numLambdaZeroBestIter", "numLambdaLowPeak", "numLambdaHighRmse", "numLambdaZeroRmse") do
    low, high, zero = convergence("primary_lambda0.1"), convergence("primary_lambda10.0"), convergence("primary_lambda0.0")
    all(c -> c.gradient == "checkpointed", (low, high, zero)) || error("the penalty sweep must use the AD gradient")
    define("numLambdaLowRecovery", pct(last(low.t.target_recovery_pct))); define("numLambdaLowRmse", fixed(last(low.t.rmse), 2))
    low_map = required_table(joinpath(DATA, "primary_lambda0.1_convergence_maps.csv"))
    define("numLambdaLowPeak", fixed(low_penalty_peak(low, low_map), 1))
    define("numLambdaHighRecovery", pct(last(high.t.target_recovery_pct))); define("numLambdaHighRmse", fixed(last(high.t.rmse), 2))
    define("numLambdaZeroRecovery", pct(last(zero.t.target_recovery_pct))); define("numLambdaZeroRmse", fixed(last(zero.t.rmse), 2))
    best = argmin(zero.t.rmse)
    define("numLambdaZeroBestRmse", fixed(zero.t.rmse[best], 2)); define("numLambdaZeroBestIter", count_text(zero.t.iteration[best]))
    for (key, name, c) in (("lambda_low", "\$\\lambda=0.1\$", low), ("lambda_high", "\$\\lambda=10\$", high),
                           ("lambda_zero", "\$\\lambda=0\$", zero))
        inversion_row(key, "Primary problem, $name", c.parameters, c.iterations, reduction(c.t),
                      pct(last(c.t.target_recovery_pct)), first(c.t.rmse), last(c.t.rmse))
    end
end
from("numTwoTargetPipeRecovery", "numTwoTargetVoidRecovery", "numVoidSignalShare",
     "numTwoTargetIterations", "numTwoTargetRmse", "numVoidEpsShare") do
    c = convergence("two_targets")
    c.gradient == "checkpointed" || error("the two-target inversion must use the AD gradient")
    pipe, void = pct(last(c.t.pipe_recovery_pct)), pct(last(c.t.void_recovery_pct))
    define("numTwoTargetPipeRecovery", pipe); define("numTwoTargetVoidRecovery", void)
    define("numTwoTargetIterations", count_text(c.iterations)); define("numTwoTargetRmse", fixed(last(c.t.rmse), 2))
    s = table(joinpath(DATA, "two_targets_signal.csv"))
    define("numVoidSignalShare", sig(100 * row(s, :target, "void").data_misfit / row(s, :target, "pipe").data_misfit, 2))
    # The misfit of the void when only its eps_inf differs from the host, the one property that the inversion changes.
    define("numVoidEpsShare", pct(100 * row(s, :target, "void").eps_inf_alone / row(s, :target, "void").data_misfit))
    inversion_row("two_targets", "Two targets", c.parameters, c.iterations, reduction(c.t), pipe * " and " * void,
                  first(c.t.rmse), last(c.t.rmse))
end
from("numWindowIterations", "numWindowRecovery", "numWindowRmse", "numWindowHostRmse", "numWindowLongIterations",
     "numWindowLongRecovery", "numWindowLongRmse", "numWindowPathDifference") do
    c = convergence("window")
    c.gradient == "checkpointed" || error("the window inversion must use the AD gradient")
    # Section 3.2: a window of 91 x 76 cells, 3.3 times the unknowns of the primary window, whose data
    # misfit still decreases after 300 iterations.
    primary = row(table(joinpath(DATA, "primary_summary.csv")), :gradient, "checkpointed_ad")
    m = table(joinpath(DATA, "window_convergence_maps.csv"))
    length(m.i) == c.parameters == 91 * 76 &&
        all(isinteger, m.i) && all(isinteger, m.j) && allunique(zip(m.i, m.j)) &&
        maximum(m.i) - minimum(m.i) == 90 && maximum(m.j) - minimum(m.j) == 75 &&
        round(c.parameters / primary.parameters; digits=1) == 3.3 ||
        error("the larger window is not 91 x 76 cells with 3.3 times the unknowns; revise Section 3.2")
    c.iterations == 300 && c.t.data[end] < c.t.data[end-1] ||
        error("the larger window does not run 300 iterations with a still decreasing misfit; revise Section 3.2")
    define("numWindowIterations", count_text(c.iterations)); define("numWindowRecovery", pct(last(c.t.target_recovery_pct)))
    define("numWindowRmse", fixed(last(c.t.rmse), 2)); define("numWindowHostRmse", fixed(first(c.t.rmse), 2))
    inversion_row("window", "Larger window", c.parameters, c.iterations, reduction(c.t),
                  pct(last(c.t.target_recovery_pct)), first(c.t.rmse), last(c.t.rmse))
    long = convergence("window_1500")
    long.gradient == "adjoint" && long.iterations <= 1500 ||
        error("the continued window run does not use the hand adjoint with a cap of 1,500 iterations; revise Section 3.2")
    define("numWindowLongIterations", count_text(long.iterations))
    define("numWindowLongRecovery", pct(last(long.t.target_recovery_pct))); define("numWindowLongRmse", fixed(last(long.t.rmse), 2))
    # The continued run must follow the reported one over the iterations that they share.
    k = min(length(c.t.rmse), length(long.t.rmse))
    c.t.iteration[1:k] == long.t.iteration[1:k] || error("the window histories use different iterations")
    difference = maximum(abs, c.t.rmse[1:k] .- long.t.rmse[1:k])
    define("numWindowPathDifference", power(max(difference, 1e-16)))
end
"Depth of the largest value of an image of the inversion window."
peak_depth(maps) = maps.depth_m[argmax(maps.eps_est)]
from("numTwoPoleReduction", "numTwoPoleRecovery", "numOnePoleReduction", "numOnePoleRecovery", "numOnePoleShiftCm") do
    case(name) = (only_row(table(joinpath(DATA, "twopole_$(name).csv"))), table(joinpath(DATA, "twopole_$(name)_maps.csv")))
    (two, two_maps), (one, one_maps) = case("two_pole"), case("one_pole")
    define("numTwoPoleReduction", fixed(two.data_reduction_pct, 1)); define("numTwoPoleRecovery", pct(two.contrast_recovery_pct))
    define("numOnePoleReduction", pct(one.data_reduction_pct)); define("numOnePoleRecovery", pct(one.contrast_recovery_pct))
    inversion_row("two_pole", "Two-pole medium", length(two_maps.i), two.iterations, two.data_reduction_pct,
                  pct(two.contrast_recovery_pct), window_rmse(two_maps, :eps_host), two.rmse)
    inversion_row("one_pole", "Two-pole data, one-pole model", length(one_maps.i), one.iterations, one.data_reduction_pct,
                  pct(one.contrast_recovery_pct), window_rmse(one_maps, :eps_host), one.rmse)
    # How much deeper the largest value of the one-pole image lies than that of the two-pole image.
    define("numOnePoleShiftCm", sig(100 * (peak_depth(one_maps) - peak_depth(two_maps)), 1))
    peak_depth(one_maps) > peak_depth(two_maps) && one.contrast_recovery_pct < two.contrast_recovery_pct ||
        error("the one-pole image is not weaker and deeper than the two-pole image; revise Section 3.3")
end
# The one-pole model with the loss of the omitted pole added to its conductivity (exp_twopole.jl one_pole_loss).
from("numOnePoleLossReduction", "numOnePoleLossRecovery") do
    case(name) = (only_row(table(joinpath(DATA, "twopole_$(name).csv"))), table(joinpath(DATA, "twopole_$(name)_maps.csv")))
    (loss, loss_maps), (_, two_maps) = case("one_pole_loss"), case("two_pole")
    define("numOnePoleLossReduction", fixed(loss.data_reduction_pct, 1)); define("numOnePoleLossRecovery", pct(loss.contrast_recovery_pct))
    # Section 3.3 says that the largest value of this image lies at the depth of that of the two-pole image.
    peak_depth(loss_maps) == peak_depth(two_maps) || error("the image of the control run peaks at another depth than the two-pole image; revise the text")
    # ... and that the control restores most of the misfit reduction that the one-pole model loses.
    loss.data_reduction_pct > 90 || error("the control run removes less than 90% of the data misfit; revise the text")
end

# ---------------------------------------------------------------- noise
function noise_runs(root=DATA)
    folder = joinpath(root, "noise_runs")
    path = joinpath(root, "noise_summary.csv")
    isfile(path) && !isdir(folder) && error("noise summary has no seed files")
    files = filter(endswith(".csv"), readdir(folder; join=true))
    runs = [only_row(table(f)) for f in files]
    key(r) = (r.snr_db, r.seed)
    allunique(key, runs) || error("repeated noise seed at the same level")
    Set(key.(runs)) == Set(Iterators.product(10:10:60, 1:10)) ||
        error("noise study requires seeds 1 to 10 at each of the six levels")
    collected = keyed_rows(required_table(path), key, "noise summary")
    length(collected) == length(runs) && all(r -> isequal(get(collected, key(r), nothing), r), runs) ||
        error("noise summary disagrees with the individual runs")
    foreach(r -> check_cap(r, 300, "noise $(key(r))"), runs)
    # The old collector copied each seed row verbatim. For these files the
    # common provenance and a run reaching the budget are the available
    # evidence against a mixed or shortened campaign.
    if !hasproperty(first(runs), :iteration_cap)
        allequal(comment.(files)) && maximum(r.iterations for r in runs) == 300 ||
            error("inconsistent legacy noise provenance or no evidence of the 300-iteration cap")
    else
        # Explicit budgets do not establish that all seeds use the same solver.
        # Retain support for exports with all provenance comments omitted.
        function seed_note(path)
            line = open(readline, path)
            return startswith(line, '#') ? line : nothing
        end
        allequal(seed_note.(files)) || error("inconsistent noise provenance across seed files")
    end
    return runs
end

"Means over the noise realizations of each level, in the order of decreasing signal-to-noise ratio."
function noise_levels()
    runs = noise_runs()
    return map(60:-10:10) do db
        level = filter(r -> r.snr_db == db, runs)
        average(key) = mean(getproperty(r, key) for r in level)
        (; db=round(Int, db), seeds=length(level), recovery=average(:contrast_recovery_pct), rmse=average(:rmse),
           reduction=average(:data_reduction_pct), iterations=average(:iterations), scattered_db=average(:scattered_snr_db),
           floor_ratios=[r.data_final_over_noise_floor for r in level], gradients=unique(r.gradient for r in level))
    end
end
const NOISE_LABELS = ("Sixty", "Fifty", "Forty", "Thirty", "Twenty", "Ten")
const NOISE_MACROS = ["numNoise" * label * suffix for label in NOISE_LABELS
                      for suffix in ("Recovery", "Rmse", "Scattered", "ScatteredAbs")]
from("numNoiseSeeds", "numNoiseFloorPct", "numNoiseSixtyFloorPct", "numNoiseQuietRecovery",
     "numNoiseQuietRmseLow", "numNoiseQuietRmseHigh", NOISE_MACROS...) do
    levels = noise_levels()
    define("numNoiseSeeds", string(first(levels).seeds))
    all(l -> l.gradients == ["hand_adjoint"], levels) || error("the noise study must use the hand adjoint")
    # Final data misfit against the energy of the added noise, in every run from 50 dB down.
    ratios = reduce(vcat, [l.floor_ratios for l in levels if l.db <= 50])
    # Rounded up, so that "within" stays true.
    define("numNoiseFloorPct", fixed(ceil(1000 * maximum(abs, ratios .- 1)) / 10, 1))
    define("numNoiseSixtyFloorPct", pct(100 * (mean(only(filter(l -> l.db == 60, levels)).floor_ratios) - 1)))
    # Levels down to 30 dB: the text gives one contrast recovery and the range of the RMSE.
    quiet = filter(l -> l.db >= 30, levels)
    allequal(pct(l.recovery) for l in quiet) || error("the contrast recovery differs between the levels down to 30 dB")
    define("numNoiseQuietRecovery", pct(first(quiet).recovery))
    define("numNoiseQuietRmseLow", fixed_bound(minimum(l.rmse for l in quiet), 2, RoundDown))
    define("numNoiseQuietRmseHigh", fixed_bound(maximum(l.rmse for l in quiet), 2, RoundUp))
    words = Dict(zip(60:-10:10, NOISE_LABELS))
    for l in levels
        name = "numNoise" * words[l.db]
        define(name * "Recovery", pct(l.recovery)); define(name * "Rmse", fixed(l.rmse, 2))
        # Without the primary summary (a partial copy of the data) the host RMSE is unknown, and the
        # comparison and the table rows that need it are left to the blocks that report it missing.
        l.db == 10 && !isnan(host_rmse[]) && !(l.rmse > host_rmse[]) && error("at 10 dB the RMSE is not above that of the host model; revise Section 3.3")
        define(name * "Scattered", pct(l.scattered_db)); define(name * "ScatteredAbs", pct(abs(l.scattered_db)))
        l.db in (30, 20, 10) && !isnan(host_rmse[]) && inversion_row("noise_$(l.db)", "Primary problem, SNR $(l.db)~dB", 2091, l.iterations,
                                               l.reduction, pct(l.recovery), host_rmse[], l.rmse)
    end
end

# The noise is white up to the Nyquist frequency of the time step (exp_noise_band.jl).
from("numNoiseBandShare", "numNoiseBandGHz", "numNyquistGHz", "numNoiseThirtyBandSnr") do
    t = table(joinpath(DATA, "noise_band.csv"))
    thirty = row(t, :snr_db, 30.0)
    0.99 < thirty.data_share_in_band <= 1 ||
        error("the band does not contain over 99% of the data energy; revise Section 3.3")
    define("numNoiseBandShare", sig(100 * thirty.noise_share_in_band, 2)); define("numNoiseBandGHz", sig(thirty.band_hz / 1e9, 2))
    define("numNyquistGHz", sig(thirty.nyquist_hz / 1e9, 2)); define("numNoiseThirtyBandSnr", pct(thirty.band_snr_db))
    # Section 3.3 says that at 30 dB the noise within the band is as strong as the scattered field.
    abs(thirty.scattered_band_snr_db) < 0.5 ||
        error("at 30 dB the noise within the band differs from the scattered field by more than 0.5 dB; revise the text on the noise")
    # The nominal ratio to the scattered field must be the one that the noise runs record.
    recorded = only(filter(l -> l.db == 30, noise_levels())).scattered_db
    abs(recorded - thirty.scattered_snr_db) < 0.05 || error("noise_band.csv and the noise runs disagree on the scattered field")
end

# ---------------------------------------------------------------- host model
from("numWrongHostMisfitRatio", "numWrongHostReduction", "numWrongHostPeak", "numWrongHostRmse", "numWrongHostShiftCm", "numHoldoutFactor",
     "numUpperLayerError", "numLowerEpsEstimate", "numEstInterfaceCm", "numEstHostReduction", "numEstHostRmse") do
    t = table(joinpath(DATA, "background_summary.csv"))
    wrong, est = row(t, :case, "wrong_host"), row(t, :case, "estimated_host")
    define("numWrongHostMisfitRatio", sig(wrong.data_initial / first(table(joinpath(DATA, "primary_history.csv")).data), 2))
    define("numWrongHostReduction", pct(wrong.data_reduction_pct))
    define("numWrongHostPeak", fixed(wrong.target_extreme, 1)); define("numWrongHostRmse", fixed(wrong.rmse, 2))
    define("numHoldoutFactor", sig(wrong.host_holdout_loss / est.host_holdout_loss, 2))
    worst = 100 * maximum(abs, (est.eps_upper / 4 - 1, est.strength_scale - 1, est.tau_scale - 1, est.sigma_scale - 1))
    define("numUpperLayerError", sig_up(worst, 1))
    define("numLowerEpsEstimate", fixed(est.eps_lower, 2))
    # How far the estimated interface lies above the true one, read from the "true host" note of the table.
    truth = match(r"true host \(([\d.]+), ([\d.]+), ([\d.]+) m", comment(joinpath(DATA, "background_summary.csv")))
    isnothing(truth) && error("background_summary.csv states no true host")
    define("numEstInterfaceCm", fixed(100 * (parse(Float64, truth[3]) - est.interface_depth_m), 1))
    parse(Float64, truth[3]) > est.interface_depth_m || error("the estimated interface is not too shallow; revise Section 3.4")
    define("numEstHostReduction", fixed(est.data_reduction_pct, 1)); define("numEstHostRmse", fixed(est.rmse, 2))
    let maps = table(joinpath(DATA, "background_wrong_host_maps.csv"))
        centre = mean(maps.depth_m[maps.eps_true .== 15])
        define("numWrongHostShiftCm", sig(100 * (peak_depth(maps) - centre), 1))
        peak_depth(maps) > centre || error("the maximum of the wrong-host image is not below the true centre; revise Section 3.4")
    end
    for (key, name, r) in (("wrong_host", "Wrong host model", wrong), ("estimated_host", "Estimated host model", est))
        maps = table(joinpath(DATA, "background_$(key)_maps.csv"))
        inversion_row(key, name, length(maps.i), r.iterations, r.data_reduction_pct, pct(r.contrast_recovery_pct),
                      window_rmse(maps, :eps_start), r.rmse)
    end
end

function check_arrivals(t, geometry)
    sources = geometry.x_m[geometry.item .== "source"]
    receivers = geometry.x_m[geometry.item .== "receiver"]
    length(sources) == 5 && length(receivers) == 44 && allunique(sources) && allunique(receivers) &&
        length(t.shot) == length(sources) * length(receivers) && allunique(zip(t.shot, t.receiver_x_m)) ||
        error("incomplete or repeated interface acquisition")
    for (shot, x) in enumerate(sources)
        rows = findall(==(shot), t.shot)
        Set(t.receiver_x_m[rows]) == Set(receivers) || error("incomplete interface receiver set for shot $shot")
        closest = minimum(abs, t.offset_m[rows])
        # Coordinates and offsets are computed on the same grid, with one
        # rounding of each position before subtraction.
        all(k -> t.source_x_m[k] == x &&
                 isapprox(t.receiver_x_m[k] - x, t.offset_m[k]; atol=2eps(Float64), rtol=0) &&
                 t.nearest[k] == string(abs(t.offset_m[k]) == closest), rows) ||
            error("interface source, offset or nearest receiver disagrees with the acquisition")
    end
end
# Section 3.4: the 12 ns record holds only the onset of the reflection from the interface
# (data_generation/exp_interface_arrival.jl, the host with and without its interface on a record of
# 36 ns). At the receiver of zero offset the largest value of the reflection arrives after the end of
# the record, as at every receiver next to a source, and less than half of its energy over all shots
# and receivers lies inside the record. numInterfaceShareInRecord is a percentage.
from("numInterfacePeakNs", "numInterfaceShareInRecord") do
    path = joinpath(DATA, "interface_arrival.csv")
    toolchain(path) == toolchain(joinpath(DATA, "primary_summary.csv")) || error("the interface table names another toolchain")
    m = match(r"record of the inversions (\d+) steps of ([0-9.e+-]+) s", comment(path))
    isnothing(m) && error("the interface table does not state the record of the inversions")
    record_ns = 1e9 * parse(Int, m[1]) * parse(Float64, m[2])
    t = table(path)
    check_arrivals(t, required_table(joinpath(DATA, "primary_geometry.csv")))
    nearest = t.nearest .== "true"
    origin = only(findall(iszero, t.offset_m))
    nearest[origin] || error("the receiver at zero offset is not the nearest one")
    # The long record holds the whole reflection: its last third adds almost nothing.
    sum(t.energy_two_records_V2s_per_m2) >= 0.99 * sum(t.energy_long_record_V2s_per_m2) ||
        error("the long record of the interface table does not hold the whole reflection")
    share = sum(t.energy_in_record_V2s_per_m2) / sum(t.energy_long_record_V2s_per_m2)
    all(>(record_ns), t.peak_time_ns[nearest]) && share < 0.5 ||
        error("the 12 ns record holds more than the onset of the reflection from the interface; revise Section 3.4")
    define("numInterfacePeakNs", fixed(t.peak_time_ns[origin], 1))
    define("numInterfaceShareInRecord", sig(100 * share, 2))
end
from("numNoPoleMisfitLow", "numNoPoleMisfitHigh", "numNoPoleReductionMax", "numNoPoleRecoveryMax",
     "numNoPoleEpsInfRecovery", "numNoPoleStaticRecovery", "numNoPoleEffectiveRecovery", "numNoPoleEffectiveBelow") do
    cases = [only_row(table(joinpath(DATA, "physics_$(m).csv"))) for m in ("eps_inf", "eps_static", "effective")]
    reference = first(table(joinpath(DATA, "primary_history.csv")).data)
    ratios = [c.data_initial / reference for c in cases]
    define("numNoPoleMisfitLow", sig(minimum(ratios), 2)); define("numNoPoleMisfitHigh", sig(maximum(ratios), 2))
    define("numNoPoleReductionMax", pct_up(maximum(c.data_reduction_pct for c in cases)))
    define("numNoPoleRecoveryMax", pct(maximum(c.contrast_recovery_pct for c in cases)))
    define("numNoPoleEpsInfRecovery", signed(cases[1].contrast_recovery_pct))
    cases[1].contrast_recovery_pct < 0 || error("without the pole the image no longer has the wrong sign of contrast; revise Section 3.4")
    define("numNoPoleStaticRecovery", pct(cases[2].contrast_recovery_pct))
    define("numNoPoleEffectiveRecovery", pct(cases[3].contrast_recovery_pct))
    # Lowest value on the vertical profile of the effective-medium image below the target.
    profile = table(joinpath(DATA, "physics_effective_profile.csv"))
    # Depths are cell top edges, so include the cell just after the deepest target cell.
    target_rows = profile.eps_goal .!= profile.eps_start
    below = profile.depth_m .> maximum(profile.depth_m[target_rows])
    define("numNoPoleEffectiveBelow", fixed(minimum(profile.eps_est[below]), 1))
end

# ---------------------------------------------------------------- conductivity
from("numJointContrastLong", "numJointUnscaled", "numJointScaledMatched", "numJointTruePoleLong", "numJointIterations",
     "numJointTruePoleIterations", "numJointScaledLow", "numJointScaledHigh", "numSigmaOnlyContrast") do
    joint(name) = only_row(table(joinpath(DATA, "joint_runs", "joint_$(name).csv")))
    main, true_pole = joint("scaled_lambda0"), joint("true_poles_lambda0")
    define("numJointContrastLong", signed(1e3 * main.est_sigma_contrast))
    define("numJointTruePoleLong", signed(1e3 * true_pole.est_sigma_contrast))
    define("numJointIterations", count_text(main.iterations)); define("numJointTruePoleIterations", count_text(true_pole.iterations))
    # Section 3.5 gives both contrasts after 300 iterations.
    main.iterations == true_pole.iterations == 300 || error("the joint runs do not end after 300 iterations; revise Section 3.5")
    # Section 3.5: with the permittivity and the pole at their true values, the cell-wise conductivity
    # alone has the sign of the true contrast, so the residual of the permittivity image causes the drift.
    sigma_only = joint("true_model_sigma")
    sigma_only.case == "true_model_sigma" && sigma_only.iterations == 300 &&
        sigma_only.assumed_poles == true_pole.assumed_poles == "true" &&
        sigma_only.lambda_sigma == true_pole.lambda_sigma == main.lambda_sigma == 0 &&
        sigma_only.sigma_scale == true_pole.sigma_scale == main.sigma_scale &&
        iszero(sigma_only.eps_rmse) && sigma_only.est_eps_contrast == sigma_only.true_eps_contrast ||
        error("the conductivity-only run must use the true permittivity and pole and match the joint controls; revise Section 3.5")
    isapprox(sigma_only.true_sigma_contrast, target.sigma - host.sigma) &&
        sigma_only.est_sigma_contrast < 0 < true_pole.est_sigma_contrast ||
        error("the conductivity-only run does not restore the sign of the contrast; revise Section 3.5")
    define("numSigmaOnlyContrast", signed(1e3 * sigma_only.est_sigma_contrast))
    # The run without scaling is set against the scaled run of the same penalty weight.
    unscaled, matched = joint("unscaled"), joint("scaled")
    unscaled.lambda_sigma == matched.lambda_sigma == 1e4 || error("the joint scaling comparison requires a penalty weight of 1e4")
    define("numJointUnscaled", signed(1e3 * unscaled.est_sigma_contrast))
    define("numJointScaledMatched", signed(1e3 * matched.est_sigma_contrast))
    sign(unscaled.est_sigma_contrast) == sign(matched.est_sigma_contrast) != 0 ||
        error("the scaling changes the sign of the conductivity contrast; revise Section 3.5 and the Discussion")
    scaled = [1e3 * joint(n).est_sigma_contrast for n in ("scaled_lambda0", "scaled_lambda1e2", "scaled", "scaled_lambda1e6")]
    all(>(0), scaled) || error("the conductivity contrast is not positive for every penalty weight: $scaled")
    define("numJointScaledLow", signed(minimum(scaled), 2)); define("numJointScaledHigh", signed(maximum(scaled), 2))
end
# Matching aggregate contrast and RMSE do not identify a fixed image.
function check_fixed_image(control, source)
    function image(m)
        length(m.i) == 51 * 41 && all(in(75:125), m.i) && all(in(85:125), m.j) &&
            allunique(zip(m.i, m.j)) && all(isfinite, m.eps_est) ||
            error("invalid fixed-image window")
        return Dict(zip(zip(m.i, m.j), m.eps_est))
    end
    image(control) == image(source) || error("fixed permittivity differs from the joint image")
end

# Section 3.5: the residual of the smoothed image of eps_inf causes the drift. The control of the
# true eps_inf changes two things, the values of eps_inf and their removal from the unknowns; the
# image control removes eps_inf from the unknowns at the image of the joint run with the true pole
# (exp_joint.jl image_eps_sigma), with the settings of both. With the image the conductivity takes
# the wrong sign of the drift and drifts at least as far as in the joint run; with the true eps_inf
# it comes out within a quarter of the true contrast.
from("numDriftImageEps") do
    joint(name) = only_row(table(joinpath(DATA, "joint_runs", "joint_$(name).csv")))
    path = joinpath(DATA, "joint_runs", "joint_image_eps_sigma.csv")
    toolchain(path) == toolchain(joinpath(DATA, "primary_summary.csv")) || error("the image control names another toolchain")
    image, true_pole, sigma_only = joint("image_eps_sigma"), joint("true_poles_lambda0"), joint("true_model_sigma")
    image.case == "image_eps_sigma" && image.assumed_poles == true_pole.assumed_poles == "true" &&
        image.iterations == true_pole.iterations == sigma_only.iterations == 300 &&
        image.lambda_sigma == true_pole.lambda_sigma == sigma_only.lambda_sigma == 0 &&
        image.sigma_scale == true_pole.sigma_scale == sigma_only.sigma_scale &&
        image.est_eps_contrast == true_pole.est_eps_contrast && image.eps_rmse == true_pole.eps_rmse ||
        error("the image control must fix eps_inf at the image of the joint run with the true pole, with its settings; revise Section 3.5")
    check_fixed_image(required_table(joinpath(DATA, "joint_runs", "joint_image_eps_sigma_maps.csv")),
                      required_table(joinpath(DATA, "joint_runs", "joint_true_poles_lambda0_maps.csv")))
    truth = target.sigma - host.sigma
    isapprox(image.true_sigma_contrast, truth) || error("the image control has another true conductivity contrast")
    image.est_sigma_contrast >= true_pole.est_sigma_contrast > 0 > truth ||
        error("with eps_inf fixed at its image the conductivity does not drift as in the joint run; revise Section 3.5")
    sigma_only.est_sigma_contrast < 0 && abs(sigma_only.est_sigma_contrast / truth - 1) < 0.25 ||
        error("with the true eps_inf the conductivity contrast is not near the true value; revise Section 3.5")
    define("numDriftImageEps", signed(1e3 * image.est_sigma_contrast))
end
from("numSensEps", "numSensStrength", "numSensTau", "numSensSigma", "numSensSigmaPct", "numSensPole", "numResidualOverSigma") do
    t = table(joinpath(DATA, "sensitivity.csv"))
    misfit(name) = row(t, :replaced, name).data_misfit
    define("numSensEps", sig(misfit("eps_inf"), 3)); define("numSensStrength", sig(misfit("strength"), 3))
    define("numSensTau", sig(misfit("tau"), 3)); define("numSensSigma", sig(misfit("sigma"), 3))
    define("numSensSigmaPct", sig(100 * row(t, :replaced, "sigma").fraction_of_host_misfit, 1))
    define("numSensPole", sig(misfit("strength_and_tau"), 3))
    isnan(primary_final[]) && unavailable("the primary summary is missing")
    define("numResidualOverSigma", derived(primary_final[], misfit("sigma"); quoted=3))
end

function check_sweep(t, band)
    fractions = [0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    t.fraction == fractions && all(==(band), t.bands) ||
        error("incomplete or mislabeled cross-talk sweep for $band")
end
from("numSignChangeOne", "numSignChangeTwo", "numSweepFullOne", "numSweepFullTwo") do
    function crossing(t)
        k = findfirst(>(0), t.fit_sigma_contrast)
        a, b = t.fit_sigma_contrast[k-1], t.fit_sigma_contrast[k]
        return 100 * (t.fraction[k-1] + (t.fraction[k] - t.fraction[k-1]) * (-a) / (b - a))
    end
    one = table(joinpath(DATA, "crosstalk_single_band.csv"))
    two = required_table(joinpath(DATA, "crosstalk_dual_band.csv"))
    check_sweep(one, "single_band")
    check_sweep(two, "dual_band")
    define("numSignChangeOne", pct(crossing(one))); define("numSignChangeTwo", pct(crossing(two)))
    define("numSweepFullOne", signed(1e3 * last(one.fit_sigma_contrast), 2))
    define("numSweepFullTwo", signed(1e3 * last(two.fit_sigma_contrast), 2))
    # Section 3.5, the Discussion and the response: the second band (900 MHz) does not reduce the error.
    # At every pole mismatch of the sweep the fit of two bands lies at least as far from the true
    # contrast as that of one band (to 1e-6 S/m, the size of rounding at no mismatch).
    truth = target.sigma - host.sigma
    all(abs.(two.fit_sigma_contrast .- truth) .>= abs.(one.fit_sigma_contrast .- truth) .- 1e-6) && last(one.fit_sigma_contrast) > 0 ||
        error("the second band reduces the conductivity error; revise Section 3.5")
end
# The fitted object and the true target can have different outlines.
# Recompute the metrics over the true disk, including any missed cells.
function check_object_map(m, model)
    length(model.x) == m.eligible_cells == 51 * 41 && allunique(zip(model.x, model.y)) &&
        all(in(75:125), model.x) && all(in(85:125), model.y) ||
        error("incomplete or repeated primary object cells")
    target = (model.x .- 100).^2 .+ (model.y .- 105).^2 .<= 100
    count(target) == m.true_target_cells && model.true_support == string.(target) &&
        all(in(("true", "false")), model.estimated_support) ||
        error("invalid primary object support")
    fitted = model.estimated_support .== "true"
    agrees(m.support_iou, count(fitted .& target) / count(fitted .| target)) &&
        agrees(m.est_target_eps, mean(model.eps[target])) &&
        agrees(m.est_target_deps, mean(model.deps[target])) &&
        agrees(m.est_target_tau_ns, 1e9 * mean(model.tau_s[target])) &&
        agrees(m.est_target_sigma_Spm, mean(model.sigma_Spm[target])) &&
        agrees(m.est_sigma_contrast_Spm, mean(model.sigma_Spm[target]) - mean(model.sigma_Spm[.!target])) ||
        error("primary object metrics and model disagree")
    return fitted
end

function check_object_history(free, h, profile)
    unique(h.stage) == ["smooth", "binary", "boundary"] || error("unexpected stages in the history of the object fit")
    # The profile stores the optimizer loss and a separate native three-band score.
    last(h.stage) == "boundary" && last(h.loss) == profile.free_loss &&
        agrees(profile.free_loss_native, 1.5 * free.fitted_band_train_relative^2) ||
        error("the object history, profile and training score disagree")
end

from("numObjectSigmaContrast", "numObjectEps", "numObjectStrength", "numObjectTau", "numObjectHeldout", "numObjectHeldoutLow",
     "numObjectHeldoutHigh", "numObjectSigmaContrastNoise") do
    metric(case) = only_row(table(joinpath(DATA, "dispersive_joint", "primary_$(case)_metrics.csv")))
    m = metric("four_material")
    define("numObjectSigmaContrast", "\$" * fixed(1e3 * m.est_sigma_contrast_Spm, 2) * "\$")
    m.heldout_sources == 4 ||
        error("the free object fit does not have four unused transmitter positions; revise Section 3.5")
    m.est_sigma_contrast_Spm * m.true_sigma_contrast_Spm > 0 && abs(m.est_sigma_contrast_Spm / m.true_sigma_contrast_Spm - 1) <= 0.2 ||
        error("the free object fit does not recover the conductivity contrast; revise Section 3.5")
    # The material values that the fit returns: the object is uniform inside its fitted outline.
    noisy = metric("four_material_noise")
    m.scene == noisy.scene == "primary" && m.case == "four_material" && m.train_snr_db == Inf &&
        noisy.case == "four_material_noise" && noisy.train_snr_db == 30 ||
        error("mislabeled clean or noisy primary object metrics")
    model = required_table(joinpath(DATA, "dispersive_joint", "primary_four_material_model.csv"))
    fitted = check_object_map(m, model)
    value(key) = (v = unique(getproperty(model, key)[fitted]); length(v) == 1 ? only(v) : error("the fitted object is not uniform in $key"))
    define("numObjectEps", fixed(value(:eps), 1)); define("numObjectStrength", fixed(value(:deps), 1))
    define("numObjectTau", fixed(1e9 * value(:tau_s), 2)); define("numObjectHeldout", sig(100 * m.heldout_clean_relative, 1))
    # The held-out error of each band: the lowest and the highest of the three.
    bands = (m.heldout_low_relative, m.heldout_nominal_relative, m.heldout_high_relative)
    define("numObjectHeldoutLow", sig(100 * minimum(bands), 1)); define("numObjectHeldoutHigh", sig_up(100 * maximum(bands), 1))
    define("numObjectSigmaContrastNoise", "\$" * fixed(1e3 * noisy.est_sigma_contrast_Spm, 2) * "\$")
end
# The same fit with the pole of the target fixed at that of the host, and the last stage of the free fit,
# which moves outline cells ranked by the AD gradient with respect to the four properties.
from("numObjectFixedPoleContrast", "numObjectLastStepFactor") do
    metric(case) = only_row(table(joinpath(DATA, "dispersive_joint", "primary_$(case)_metrics.csv")))
    free, control = metric("four_material"), metric("common_support_fixed_poles")
    same = (:train_sources, :fitted_gathers, :fitted_frequencies_hz, :train_snr_db)
    all(k -> getproperty(free, k) == getproperty(control, k), same) || error("the control fit uses other data than the free fit")
    control.est_target_deps == 4 && isapprox(control.est_target_tau_ns, 0.3) || error("the control fit did not keep the pole of the host")
    define("numObjectFixedPoleContrast", signed(1e3 * control.est_sigma_contrast_Spm, 2))
    control.est_sigma_contrast_Spm * free.true_sigma_contrast_Spm < 0 < free.est_sigma_contrast_Spm * free.true_sigma_contrast_Spm ||
        error("freeing the pole no longer changes the sign of the conductivity contrast; revise the Discussion")
    h = required_table(joinpath(DATA, "dispersive_joint", "primary_four_material_history.csv"))
    profile = only_row(required_table(joinpath(DATA, "dispersive_joint", "primary_four_material_profile.csv")))
    check_object_history(free, h, profile)
    before, after = last(h.loss[h.stage .== "binary"]), last(h.loss[h.stage .== "boundary"])
    define("numObjectLastStepFactor", sig(before / after, 2))
end

function check_directions(g)
    directions = (("two_pole", "eps_inf"), ("single_pole", "eps_inf"), ("single_pole", "sigma"),
                  ("single_pole", "deps"), ("single_pole", "tau"))
    steps = (1e-3, 5e-4, 1e-4, 1e-5)
    length(g.solver) == length(directions) * length(steps) || error("incomplete gradient check grid")
    for (solver, property) in directions
        rows = findall((g.solver .== solver) .& (g.property .== property))
        length(rows) == length(steps) && Set(g.relative_step[rows]) == Set(steps) ||
            error("incomplete or repeated gradient steps for $solver $property")
        allequal(g.ad_directional[rows]) &&
            all(k -> agrees(g.relative_error[k], abs(g.ad_directional[k] - g.fd_directional[k]) /
                                                 abs(g.fd_directional[k])), rows) &&
            minimum(g.relative_error[rows]) < 1e-6 || error("invalid directional check for $solver $property")
    end
end
# Best central difference per AD direction on the center shot (exp_gradient_checks.jl).
from("numAdOnlyFdAgreement") do
    g = table(joinpath(DATA, "gradient_checks.csv"))
    check_directions(g)
    cases = (("two_pole", "eps_inf"), ("single_pole", "deps"), ("single_pole", "tau"))
    best = map(cases) do (solver, property)
        errors = g.relative_error[(g.solver .== solver) .& (g.property .== property)]
        minimum(errors)
    end
    define("numAdOnlyFdAgreement", power(maximum(best)))
end

# ---------------------------------------------------------------- cost of the 2D gradient
# Every repetition of a benchmark row times the row and the forward solve and hand adjoint of
# its problem in turn, in one process (examples/peak_memory.jl). A ratio is the median over the
# repetitions of the ratio within one repetition, whose two calls share the load of the moment;
# an absolute time is the fastest run of its row. Each row also records the processors that the
# rest of the machine kept busy during its timed calls; the Method section gives the largest such
# load of the rows quoted in the text (numLoadHigh, at the end of this file).
# Equal load measurements can belong to different methods or repetitions.
const TIMING_LOADS = Set{NamedTuple}()

# Median(time / ref) >= min(time) * median(1 / ref) >= min(time) / median(ref).
# For even counts the latter inequality is the arithmetic-harmonic mean
# inequality on the middle pair. Division by min(ref) gives the upper bound.
function check_2d_time(r)
    lo, mid = r.minimum_seconds, r.median_seconds
    0 < lo <= mid < Inf || error("inconsistent 2D minimum and median")
    isinteger(r.peak_memory_rise_bytes) && 0 <= r.peak_memory_rise_bytes <= r.process_high_water_bytes ||
        error("invalid 2D memory rise")
    # Even counts also round the two middle values and their average.
    # Bound four normal-range roundings. Published odd counts stay exact.
    slack = isodd(Int(r.repetitions)) ? 0.0 : 4eps(Float64)
    for (paired, ratio, fastest, typical) in (
            (r.paired_over_forward, r.time_over_own_forward, r.own_forward_minimum_seconds, r.own_forward_seconds),
            (r.paired_over_hand, r.time_over_hand_adjoint, r.hand_adjoint_minimum_seconds, r.hand_adjoint_seconds))
        0 < fastest <= typical < Inf && ratio == mid / typical && 0 < paired < Inf ||
            error("invalid 2D paired time or reference at $(r.block_size) steps")
        (1 - slack) * (lo / typical) <= paired <= (1 + slack) * (mid / fastest) ||
            error("the speed-up does not follow from the paired times for $(r.loops) at $(r.block_size) steps")
        r.repetitions == 1 && (lo != mid || fastest != typical) && error("inconsistent single 2D timing")
    end
end

"The row `r` of a timing table; its load enters the largest load named in the text."
function timed(r)
    hasproperty(r, :other_load_processors) || error("the timing table does not give the load of the machine")
    hasproperty(r, :loops) && check_2d_time(r)
    push!(TIMING_LOADS, r)
    return r
end
over_forward(r) = r.paired_over_forward
over_hand(r) = r.paired_over_hand
"Two gradients compared through the hand adjoint that the process of each has timed, so that no times of different processes are divided."
against(a, b) = over_hand(a) / over_hand(b)
"Memory rise of a single sweep per cell and step, in Float64 values: the record of the sweep."
values_per_cell_step(r) = r.peak_memory_rise_bytes / (8 * r.nt * r.nx * r.ny)
# The fine problem refines each axis and the CPML by four. The continuous
# memory model and the measured curves must use the same single-pole state.
function check_loop_grid(t, scale; sweep=false)
    k = scale == "fine" ? 4 : 1
    state = 8 * (4 * 200 * 170 + 4 * 10 * (200 + 170)) * k^2
    nt, cells = 1028k, 2091k^2
    allequal(t.repetitions) && all(n -> isinteger(n) && n > 0, t.repetitions) ||
        error("inconsistent repetition count for the 2D comparison")
    for i in eachindex(t.mode)
        (t.scale[i], t.nx[i], t.ny[i], t.nt[i], t.parameters[i], t.state_bytes[i]) ==
            (scale, 200k, 170k, nt, cells, state) || error("wrong 2D grid or state size for $scale")
        if t.mode[i] != "ad"
            !sweep || (t.mode[i], t.loops[i], t.block_size[i]) == ("hand", "regions", 0) ||
                error("wrong hand reference for the 2D block sweep")
            continue
        end
        sweep && continue  # The sweep has its own block and record checks.
        window = t.loops[i] == "window"
        step = window ? 24cells : 0
        b = window ? (nt * step <= 2^28 ? nt : round(Int, sqrt(nt * state / step))) :
            t.block_size[i] == nt ? nt : round(Int, sqrt(nt / 1.8))
        t.block_size[i] == b && t.record_bytes[i] == b * step &&
            t.restart_states[i] == (nt - 1) ÷ b && t.replayed_steps[i] == t.restart_states[i] * b ||
            error("wrong 2D loop schedule for $scale")
    end
end

# The window gradient of the loop table, for the comparison with the block-length table below.
loops_reference = Ref{Any}(nothing)
from("numAdOverForward", "numHandOverForward", "numAdOverHand", "numGradAgreement", "numBenchReps", "numAdRecordMB",
     "numAdMemoryMB", "numHandMemoryMB", "numRegionRecord", "numRegionSweepGB", "numRegionSweepOverForward",
     "numRegionBlock", "numRegionBlockMB", "numRegionBlockOverForward", "numStepSpeedup", "numStepHandReference", "numCellRecord",
     "numCellSweepOverForward", "numCellSweepGB", "numCostRowsTwoD") do
    t = table(joinpath(BENCH, "loops_primary.csv"))
    check_loop_grid(t, "primary")
    rows(loops, mode) = [at(t, k) for k in findall(i -> t.loops[i] == loops && t.mode[i] == mode, eachindex(t.mode))]
    single(loops) = timed(only(filter(r -> r.block_size == r.nt, rows(loops, "ad"))))
    blocks(loops) = timed(only(filter(r -> r.block_size != r.nt, rows(loops, "ad"))))
    forward, cell_forward = timed(only(rows("regions", "forward"))), timed(only(rows("cell_tests", "forward")))
    hand = timed(only(rows("regions", "hand")))
    # The window gradient with its default schedule (first row) and once more in another process
    # (second row); on the primary problem both are one sweep.
    window = map(timed, rows("window", "ad"))
    length(window) == 2 && all(r -> r.block_size == r.nt, window) ||
        error("the window gradient of the primary problem is not one sweep measured in two processes")
    ad = first(window)
    loops_reference[] = (; window, hand)
    region_sweep, region_blocks = single("regions"), blocks("regions")
    cell_sweep, cell_blocks = single("cell_tests"), blocks("cell_tests")
    define("numBenchReps", count_text(ad.repetitions))
    display_cost = ratio_display(over_forward(ad), over_forward(hand))
    define("numAdOverForward", display_cost.a); define("numHandOverForward", display_cost.b)
    define("numAdOverHand", display_cost.ratio)
    # The caption of Table 3 puts the AD step at about twice the cost of the hand adjoint, and the
    # response says that hand adjoints cost about two forward solves (3D: below).
    1.5 <= over_forward(ad) / over_forward(hand) <= 2.6 ||
        error("the AD step does not cost about twice the hand adjoint; revise the caption of Table 3")
    1.5 <= over_forward(hand) <= 2.6 ||
        error("the 2D hand adjoint does not cost about two forward solves; revise the response")
    # Section 2.3: the record holds three values per window cell and step; the window of the
    # primary problem is its 51 x 41 unknowns.
    ad.record_bytes == 3 * 8 * ad.parameters * ad.nt || error("the record is not three values per window cell and step")
    define("numAdRecordMB", megabytes(ad.record_bytes)); define("numAdMemoryMB", megabytes(ad.peak_memory_rise_bytes))
    define("numHandMemoryMB", megabytes(hand.peak_memory_rise_bytes))
    define("numGradAgreement", power(maximum(r.gradient_relative_l2 for r in (window..., region_sweep, region_blocks, cell_sweep, cell_blocks))))
    define("numRegionRecord", sig(values_per_cell_step(region_sweep), 2))
    define("numRegionSweepGB", gigabytes(region_sweep.peak_memory_rise_bytes))
    define("numRegionSweepOverForward", sig(over_forward(region_sweep), 2))
    define("numRegionBlock", count_text(region_blocks.block_size)); define("numRegionBlockMB", megabytes(region_blocks.peak_memory_rise_bytes))
    define("numRegionBlockOverForward", sig(over_forward(region_blocks), 2))
    # Section 3.1 calls these blocks the length of least memory for this record: sqrt(nt/r), with
    # the record of one step r in states from the single sweep.
    r = region_sweep.peak_memory_rise_bytes / (region_sweep.nt * region_sweep.state_bytes)
    abs(region_blocks.block_size - sqrt(region_sweep.nt / r)) <= 2 ||
        error("the blocks of the forward step are not the length of least memory ($(sqrt(region_sweep.nt / r))); revise Section 3.1")
    # Section 3.1: the AD step is faster than either schedule of the step as it stands and needs less memory than either.
    speedup = min(against(region_blocks, ad), against(region_sweep, ad))
    speedup > 1 || error("the AD step is not faster than the forward step as it stands; revise Section 3.1")
    ad.peak_memory_rise_bytes < min(region_blocks.peak_memory_rise_bytes, region_sweep.peak_memory_rise_bytes) ||
        error("the AD step does not need less memory than the forward step as it stands; revise Section 3.1")
    for r in (forward, cell_forward, region_blocks, region_sweep, window..., hand, cell_sweep, cell_blocks)
        r.repetitions == ad.repetitions && isodd(Int(r.repetitions)) && r.repetitions > 0 ||
            error("inconsistent repetition count for the paired 2D timings")
    end
    # Use forward solves throughout Table 3. Give the independent comparison
    # with the hand adjoint as reference separately, since load affects them differently.
    faster = min(over_forward(region_blocks), over_forward(region_sweep))
    factor = ratio_digits(string(faster), string(over_forward(ad)), 1)
    factor == ratio_digits(sig(faster, 2), display_cost.a, 1) && faster > over_forward(ad) ||
        error("the speed-up does not follow from the forward solves of Table 3; revise Section 3.1")
    words = Dict("2" => "two", "3" => "three", "4" => "four", "5" => "five", "6" => "six", "7" => "seven", "8" => "eight", "9" => "nine")
    # The Conclusions apply this same factor to the block schedule specifically.
    blocked = over_forward(region_blocks)
    factor == ratio_digits(string(blocked), string(over_forward(ad)), 1) ==
              ratio_digits(sig(blocked, 2), display_cost.a, 1) ||
        error("the block schedule gives a different speed-up in the Conclusions")
    define("numStepSpeedup", get(words, factor, factor))
    define("numStepHandReference", sig(speedup, 2))
    # The caption of Table 3 compares the AD step with all the listed AD gradients.
    over_forward(ad) < min(over_forward(cell_blocks), over_forward(cell_sweep)) ||
        error("the AD step is not the cheapest AD gradient in Table 3")
    # Section 3.1: tests in the loop body enlarge the record.
    values_per_cell_step(cell_sweep) > values_per_cell_step(region_sweep) ||
        error("the cell-test record is not larger than the region-loop record; revise Section 3.1")
    define("numCellRecord", sig(values_per_cell_step(cell_sweep), 2))
    define("numCellSweepOverForward", sig(over_forward(cell_sweep), 2)); define("numCellSweepGB", gigabytes(cell_sweep.peak_memory_rise_bytes))
    # A forward solve is one forward solve by definition.
    line(name, r; solves=sig(over_forward(r), 2)) =
        "$name & $(sig(r.minimum_seconds, 3)) & $solves & $(megabytes(r.peak_memory_rise_bytes)) \\\\"
    define("numCostRowsTwoD", join([
        line("Forward solve", forward; solves="1"),
        line("Hand adjoint", hand; solves=display_cost.b),
        line("AD gradient", ad; solves=display_cost.a),
        line("AD of the forward step, blocks of $(count_text(region_blocks.block_size))", region_blocks),
        line("AD of the forward step, single sweep", region_sweep),
        line("Forward solve, cell-branch loops", cell_forward; solves="1"),
        line("AD, cell-branch loops, blocks of $(count_text(cell_blocks.block_size))", cell_blocks),
        line("AD, cell-branch loops, single sweep", cell_sweep)], "\n    "))
end
# The cell-test loops with the Enzyme release that the first versions of the solver used: a table of
# the same benchmark, kept from then (ratios of medians, as that table was written).
from("numOldEnzymeVersion", "numOldJuliaVersion", "numOldCellOverForward", "numOldCellArrays", "numOldCellSweepGB") do
    path = joinpath(BENCH, "archive", "loops_primary_enzyme0.13.129.csv")
    t = table(path)
    r = at(t, only(findall(i -> t.loops[i] == "cell_tests" && t.mode[i] == "ad" && t.block_size[i] == t.nt[i], eachindex(t.mode))))
    0 < r.own_forward_seconds < Inf && 0 < r.median_seconds < Inf &&
        r.time_over_own_forward == r.median_seconds / r.own_forward_seconds ||
        error("the historical cost disagrees with its median times")
    define("numOldEnzymeVersion", toolchain(path).enzyme); define("numOldJuliaVersion", toolchain(path).julia)
    define("numOldCellOverForward", sig(r.time_over_own_forward, 2))
    define("numOldCellArrays", count_text(r.large_arrays_per_step))
    # The response: the memory of the first revision's configuration with the release of that revision.
    define("numOldCellSweepGB", gigabytes(r.peak_memory_rise_bytes))
end
# The primary problem on cells of a quarter of the size, whose record no longer fits one sweep.
from("numFineGrid", "numFineSteps", "numFineBlock", "numFineAdOverForward", "numFineAdOverHand", "numFineHandOverForward") do
    t = table(joinpath(BENCH, "loops_fine.csv"))
    check_loop_grid(t, "fine")
    pick(loops, mode) = timed(at(t, only(findall(i -> t.loops[i] == loops && t.mode[i] == mode, eachindex(t.mode)))))
    hand, ad = pick("regions", "hand"), pick("window", "ad")
    define("numFineGrid", "\$$(round(Int, ad.nx))\\times$(round(Int, ad.ny))\$"); define("numFineSteps", count_text(ad.nt))
    ad.block_size < ad.nt || error("the fine-grid gradient is one sweep; revise Section 3.1")
    define("numFineBlock", count_text(ad.block_size))
    costs = ratio_display(over_forward(ad), over_forward(hand))
    define("numFineAdOverForward", costs.a); define("numFineAdOverHand", costs.ratio)
    define("numFineHandOverForward", costs.b)
end
# The primary problem with a window over its whole subsurface (scripts/data_generation/exp_window_cost.jl):
# both gradients, timed in turn with the forward solve as for Table 3.
subsurface_window() = timed(row(table(joinpath(BENCH, "window_cost_primary.csv")), :window, "whole_subsurface"))
from("numSubsurfaceShare", "numSubsurfaceBlock", "numSubsurfaceAdOverHand") do
    t = table(joinpath(BENCH, "window_cost_primary.csv"))
    small, whole = timed(row(t, :window, "inversion_window")), subsurface_window()
    isinteger(whole.repetitions) && whole.repetitions == small.repetitions > 0 ||
        error("inconsistent window repetition count")
    # Section 2.5: the computing thread is bound to one processor, which the table records.
    hasproperty(small, :processor) && small.processor >= 0 && whole.processor == small.processor ||
        error("the window table does not record the processor of its bound thread; revise Section 2.5")
    # Ten CPML cells on each side. Soil begins at row 25 of the primary grid.
    nx, ny, nt, p = 200, 170, 1028, 10
    state = 8 * (4nx * ny + 4p * (nx + ny))
    for (r, cells) in ((small, 51 * 41), (whole, (nx - 2p) * (ny - p - 25 + 1)))
        step = 3 * 8 * cells
        block = nt * step <= 2^28 ? nt : round(Int, sqrt(nt * state / step))
        (r.nx,r.ny,r.nt) == (nx,ny,nt) && r.cells == cells && r.grid_share == cells / (nx * ny) &&
            r.block_size == block && r.record_bytes == step * block && r.hand_history_bytes == 8 * cells * (nt + 1) ||
            error("inconsistent window geometry or storage in $(r.window); revise Section 3.1")
        0 <= r.gradient_relative_difference < 1e-12 ||
            error("the two gradients of the window table differ; revise Section 3.1")
    end
    whole.paired_ad_over_forward > small.paired_ad_over_forward > 0 &&
        whole.paired_hand_over_forward > small.paired_hand_over_forward > 0 ||
        error("both gradients must cost more over the whole subsurface; revise Section 3.1")
    for r in (small, whole)
        0 < r.ad_over_forward_low <= r.paired_ad_over_forward <= r.ad_over_forward_high < Inf &&
            0 < r.hand_over_forward_low <= r.paired_hand_over_forward <= r.hand_over_forward_high < Inf ||
            error("a paired window cost is outside the measured range")
    end
    define("numSubsurfaceShare", count_text(100 * whole.grid_share)); define("numSubsurfaceBlock", count_text(whole.block_size))
    # The text quotes the ratio of the two gradients, which load changes less than their costs in
    # forward solves (the memory-bound AD gradient slows more under load than the forward solve).
    ratio = whole.paired_ad_over_forward / whole.paired_hand_over_forward
    1.5 <= ratio <= 2.6 || error("the AD gradient over the whole subsurface is not about twice the hand adjoint; revise Section 3.1")
    define("numSubsurfaceAdOverHand", sig(ratio, 2))
    # The text quotes this ratio and not the two costs; it lies in the range of the Abstract (below).
end
# The survey comparison needs both gradients of the same objective. The
# center-shot checks above cover a different data set and perturbation.
function survey_error(t)
    hand = findall(==("hand"), t.method)
    ad = findall(==("checkpoint"), t.method)
    !isempty(hand) && !isempty(ad) || error("missing five-shot gradient method")
    ids = vcat(hand, ad)
    all(k -> (t.scale[k], t.nx[k], t.ny[k], t.nt[k], t.parameters[k], t.parameter_type[k],
              t.shots[k], t.receivers_per_shot[k]) == ("primary", 200, 170, 1028, 2091, "eps_inf", 5, 44), ids) &&
        allequal(t.observations_sha256[ids]) && allequal(t.fd_step[ids]) &&
        first(t.fd_step[ids]) > 0 && allequal(t.fd_directional[ids]) ||
        error("inconsistent five-shot gradient inputs")
    for k in ids
        fd = t.fd_directional[k]
        agrees(t.directional_relative_error[k], abs(t.gradient_dot_direction[k] - fd) / abs(fd)) ||
            error("inconsistent five-shot directional error")
    end
    return maximum(t.directional_relative_error[ids])
end
from("numFdAgreement", "numHostMemoryGB") do
    t = table(joinpath(BENCH, "gradients_primary.csv"))
    define("numFdAgreement", power(survey_error(t)))
    # The memory of the workstation, in the 1e9-byte units of every other size in the text.
    allequal(t.host_physical_bytes) || error("the gradient rows come from different machines")
    define("numHostMemoryGB", sig(first(t.host_physical_bytes) / 1e9, 2))
end
# The AD gradient of the primary problem against the block length (window step).
# A custom checkpoint series can contain a single sweep and a short
# block without containing the minimum measured by the complete series.
function check_block_sweep(t)
    ids = findall(==("ad"), t.mode)
    sizes = t.block_size[ids]
    expected = (2, 4, 8, 16, 24, 33, 48, 64, 96, 128, 192, 257, 514, 1028)
    length(sizes) == length(expected) && issetequal(sizes, expected) ||
        error("missing, repeated or extra 2D block lengths")
    all(k -> (t.scale[k], t.nx[k], t.ny[k], t.nt[k], t.parameters[k]) == ("primary", 200, 170, 1028, 2091),
        eachindex(t.mode)) && all(k -> t.loops[k] == "window" &&
        t.record_bytes[k] == 3 * 8 * t.parameters[k] * t.block_size[k], ids) ||
        error("the 2D block sweep does not measure the primary window gradient")
    return ids
end

from("numBlockModel", "numBlockBest", "numBlockBestMB", "numBlockBestOverForward", "numBlockSweepOverForward", "numBlockReplay", "numRunDifference") do
    t = table(joinpath(BENCH, "blocks_primary.csv"))
    check_loop_grid(t, "primary"; sweep=true)
    ad = [timed(at(t, k)) for k in check_block_sweep(t)]
    sweep = only(filter(r -> r.block_size == r.nt, ad))
    # Repeated time steps count work, independent of the paired timings.
    for r in ad
        0 < r.block_size <= sweep.nt && isinteger(r.block_size) && r.nt == sweep.nt &&
            r.restart_states == cld(Int(r.nt), Int(r.block_size)) - 1 &&
            r.replayed_steps == r.restart_states * r.block_size ||
            error("inconsistent 2D replay count at $(r.block_size) steps")
        isfinite(over_forward(r)) && over_forward(r) > 0 ||
            error("invalid 2D paired time at $(r.block_size) steps")
        isinteger(r.peak_memory_rise_bytes) && 0 < r.peak_memory_rise_bytes <= r.process_high_water_bytes ||
            error("invalid 2D memory rise at $(r.block_size) steps")
    end
    blocks = filter(r -> r.block_size < r.nt, ad)
    # The record of one step is the same for every block length.
    R = sweep.record_bytes / sweep.nt
    all(r -> r.record_bytes == R * r.block_size, blocks) || error("the record is not proportional to the block length")
    define("numBlockModel", count_text(round(Int, sqrt(sweep.nt * sweep.state_bytes / R))))
    best = argmin(r -> (r.peak_memory_rise_bytes, r.block_size), ad)
    # All blocks except the last are replayed. Its length can be any
    # integer from one through B, including B when B divides the step count.
    last_length = mod1(Int(sweep.nt), Int(best.block_size))
    best.block_size < sweep.nt && best.replayed_steps == sweep.nt - last_length ||
        error("the minimum is not a blocked 2D replay of the earlier steps")
    define("numBlockBest", count_text(best.block_size)); define("numBlockBestMB", megabytes(best.peak_memory_rise_bytes))
    define("numBlockBestOverForward", sig(over_forward(best), 2))
    define("numBlockReplay", count_text(best.replayed_steps))
    define("numBlockSweepOverForward", sig(over_forward(sweep), 2))
    # Section 3.1: recomputing the earlier blocks adds about one forward solve to the single sweep.
    0.5 <= over_forward(best) - over_forward(sweep) <= 1.6 ||
        error("recomputing the earlier blocks does not add about one forward solve; revise Section 3.1")
    # The figure and Table 3 give the single sweep and the hand adjoint from different processes;
    # the caption bounds the difference of each.
    reference = loops_reference[]
    isnothing(reference) && unavailable("the loop-structure table is missing")
    hand_line = timed(only([at(t, k) for k in findall(==("hand"), t.mode)]))
    spread(v) = maximum(v) / minimum(v) - 1
    difference = max(spread([over_forward(r) for r in (sweep, reference.window...)]),
                     spread([over_forward(hand_line), over_forward(reference.hand)]))
    define("numRunDifference", pct_up(100 * difference))
end
# The split and scatter trials share a forward row within each file.
function check_pass_times(t, key)
    f = row(t, key, "forward")
    0 < f.minimum_seconds <= f.median_seconds < Inf || error("invalid forward reference for $key")
    for k in eachindex(t.repetitions)
        lo, mid = t.minimum_seconds[k], t.median_seconds[k]
        n = t.repetitions[k]
        0 < lo <= mid < Inf && n == f.repetitions && isinteger(n) && n > 0 &&
            t.minimum_over_forward[k] == lo / f.minimum_seconds &&
            t.median_over_forward[k] == mid / f.median_seconds &&
            0 < t.paired_over_forward[k] < Inf &&
            (!isodd(Int(n)) || lo / f.median_seconds <= t.paired_over_forward[k] <= mid / f.minimum_seconds) ||
            error("inconsistent paired time for $(getproperty(t, key)[k])")
    end
end

# The two passes of each gradient (examples/benchmark_split.jl).
from("numSplitAdForward", "numSplitAdReverse", "numSplitHandForward", "numSplitHandReverse") do
    t = table(joinpath(BENCH, "split_primary.csv"))
    part(name) = timed(row(t, :part, name))
    adf, adr, hf, hr = part("ad_forward"), part("ad_reverse"), part("hand_forward"), part("hand_reverse")
    define("numSplitAdForward", sig(adf.paired_over_forward, 2)); define("numSplitAdReverse", sig(adr.paired_over_forward, 2))
    define("numSplitHandForward", sig(hf.paired_over_forward, 2)); define("numSplitHandReverse", sig(hr.paired_over_forward, 2))
    # Section 3.1 places most of the remaining factor in the reverse sweep.
    adr.paired_over_forward - hr.paired_over_forward > adf.paired_over_forward - hf.paired_over_forward ||
        error("the reverse sweep does not carry most of the remaining factor; revise Section 3.1")
end
# The reverse of the interior update written as scatters and as gathers (examples/benchmark_scatter.jl).
from("numScatterStores", "numGatherStores", "numScatterOverForward", "numGatherOverForward", "numScatterOverGather") do
    t = table(joinpath(BENCH, "scatter_primary.csv"))
    form(name) = timed(row(t, :form, name))
    scatter, gather = form("scatter"), form("gather")
    scatter.stores_per_cell > gather.stores_per_cell ||
        error("the scattering reverse does not write more values per cell; revise the Discussion")
    define("numScatterStores", count_text(scatter.stores_per_cell)); define("numGatherStores", count_text(gather.stores_per_cell))
    define("numScatterOverForward", sig(scatter.paired_over_forward, 2)); define("numGatherOverForward", sig(gather.paired_over_forward, 2))
    ratio = scatter.paired_over_forward / gather.paired_over_forward
    define("numScatterOverGather", sig(ratio, 2))
    # Section 3.1 calls this ratio most of the factor between the two reverse passes of the
    # solver: more than half of it on a logarithmic scale, and no more than all of it.
    split = table(joinpath(BENCH, "split_primary.csv"))
    solver = row(split, :part, "ad_reverse").paired_over_forward / row(split, :part, "hand_reverse").paired_over_forward
    sqrt(solver) < ratio <= solver ||
        error("the scatter-to-gather ratio ($ratio) is not most of the factor between the reverse passes ($solver); revise Section 3.1")
    # The Discussion: this test places most of the factor between the AD gradient and the hand
    # adjoint in the form of the reverse code. Without the scattered form (the AD reverse pass
    # divided by the ratio) more than half of that factor vanishes on a logarithmic scale.
    adf, adr, hf, hr = (row(split, :part, p).paired_over_forward for p in ("ad_forward", "ad_reverse", "hand_forward", "hand_reverse"))
    total, gathered = (adf + adr) / (hf + hr), (adf + adr / ratio) / (hf + hr)
    log(total / gathered) > log(total) / 2 ||
        error("the scattered reverse code is not most of the factor against the hand adjoint; revise the Discussion")
end
# The AD gradient of Table 3 with two default threads against one (data_generation/exp_threads.jl,
# the worker of the AD row, one process per setting). With more than one default thread Enzyme
# compiles the reverse sweep with atomic additions, although a shot runs on one thread. The factor
# is the ratio of the medians of the paired costs in forward solves; the atomic additions in the
# generated code are a count that does not depend on the load. These rows
# enter both numThreadLoadHigh and the overall numLoadHigh.
function load_bound(loads)
    # The workstation in Section 2.5 has twenty logical processors.
    # A short call contributes a fraction of a processor to a one-second sample.
    high = maximum(loads)
    all(isfinite, loads) && 0 <= high <= 20 || error("invalid processor load")
    return count_text(ceil(high))
end

function quoted_load_bound(tables, quoted=TIMING_LOADS)
    rows = Set{NamedTuple}(at(t, k) for t in tables for k in eachindex(t.other_load_processors))
    issubset(quoted, rows) || error("a quoted timing row is missing from the load tables")
    return load_bound([r.other_load_processors for r in rows])
end

function check_thread_repetitions(t)
    one = (t.default_threads .== 1) .& (t.interactive_threads .== 1)
    two = (t.default_threads .== 2) .& (t.interactive_threads .== 1)
    n = count(one)
    n >= 3 && 2n == length(t.repetition) && sort(t.repetition[one]) == 1:n &&
        sort(t.repetition[two]) == 1:n ||
        error("the thread table needs the same complete set of at least three repetitions for both settings")
    return one, two
end
function check_thread_ratios(t)
    all(k -> isfinite(t.ad_seconds[k]) && t.ad_seconds[k] > 0 &&
        isfinite(t.forward_seconds[k]) && t.forward_seconds[k] > 0 &&
        t.ad_over_forward[k] == t.ad_seconds[k] / t.forward_seconds[k], eachindex(t.repetition)) ||
        error("the paired times and ratios disagree")
end
from("numThreadFactor", "numThreadAtomicAdds", "numThreadLoadHigh") do
    path = joinpath(BENCH, "threads_primary.csv")
    toolchain(path) == toolchain(joinpath(DATA, "primary_summary.csv")) || error("the thread table names another toolchain")
    t = table(path)
    one, two = check_thread_repetitions(t)
    loops = table(joinpath(BENCH, "loops_primary.csv"))
    ad = at(loops, first(findall(k -> loops.loops[k] == "window" && loops.mode[k] == "ad", eachindex(loops.mode))))
    all(==(ad.nt), t.nt) && all(==(ad.block_size), t.block_size) && all(==(ad.record_bytes), t.record_bytes) ||
        error("the thread table does not time the AD gradient of Table 3")
    # The setting changes the code and the time, not the gradient beyond rounding.
    maximum(t.gradient_relative_difference) < 1e-12 || error("the gradient depends on the number of default threads")
    atomics = unique(t.atomic_fadd_instructions[two])
    all(iszero, t.atomic_fadd_instructions[one]) && length(atomics) == 1 && only(atomics) > 0 ||
        error("Enzyme's code has atomic additions with one default thread or none with two; revise the text on threads")
    factor = median(t.ad_over_forward[two]) / median(t.ad_over_forward[one])
    factor > 1.2 || error("two default threads do not slow the AD gradient; revise the text on threads")
    check_thread_ratios(t)
    for k in eachindex(t.repetition)
        timed(at(t, k))
    end
    define("numThreadFactor", sig(factor, 2))
    define("numThreadAtomicAdds", count_text(only(atomics)))
    define("numThreadLoadHigh", load_bound(t.other_load_processors))
end
# Section 2.3: a coefficient that reaches the loops through an array is stored for every cell at every
# step unless its load carries the mark of `_ldc`, and the record of the step as it stands grows by about
# eight values per cell and step (data_generation/exp_enzyme_record.jl, one process per row).
from("numRecordAsWritten", "numRecordConstCoeffs") do
    path = joinpath(BENCH, "enzyme_record.csv")
    toolchain(path) == toolchain(joinpath(DATA, "primary_summary.csv")) || error("the record table names another toolchain")
    t = table(path)
    case(experiment, variant) = at(t, only(findall(k -> t.experiment[k] == experiment && t.variant[k] == variant, eachindex(t.variant))))
    index, plain, marked, frozen = (case("minimal_loop", v) for v in ("index", "ld", "ldc", "tuple"))
    # Every form of the minimal loop gives the same derivative, that of the oracle 2L(1) to rounding.
    all(r -> r.derivative_relative_error < 1e-12 && r.derivative == index.derivative, (index, plain, marked, frozen)) ||
        error("the forms of the minimal loop do not give the same, correct derivative")
    # A coefficient read from an array, by indexing or by the unmarked load, is stored once per cell and step;
    all(r -> 0.75 < r.values_per_coefficient_cell_step < 1.25, (index, plain)) ||
        error("a coefficient read from an array is not stored once per cell and step; revise Section 2.3")
    # the marked load stores nothing, and nor does a coefficient in a tuple, which no store can change.
    all(r -> r.values_per_coefficient_cell_step < 0.05, (marked, frozen)) ||
        error("the marked load or the immutable coefficient is stored; revise Section 2.3")
    active, constant = case("package_step", "active"), case("package_step", "const")
    loops = table(joinpath(BENCH, "loops_primary.csv"))
    sweep = at(loops, only(findall(k -> loops.loops[k] == "regions" && loops.mode[k] == "ad" && loops.block_size[k] == loops.nt[k],
                                   eachindex(loops.mode))))
    active.cells == constant.cells == sweep.nx * sweep.ny && active.steps == constant.steps == sweep.nt ||
        error("the record table does not measure the step of the primary problem")
    # The step as it stands, as the package differentiates it: about eight values per cell and step,
    # as the single sweep of the cost table measures ...
    7 < active.values_per_cell_step < 9 ||
        error("the record of the step as it stands is not about eight values per cell and step; revise Section 2.3")
    abs(active.values_per_cell_step / values_per_cell_step(sweep) - 1) < 0.05 ||
        error("the record of the step as it stands disagrees with the cost table; revise Section 2.3")
    # ... and with constant coefficients, whose derivatives need no field values, one value of each of
    # the five coefficient arrays per cell and step, with the same field derivative.
    abs(constant.values_per_cell_step / constant.coefficient_arrays - 1) < 0.1 && constant.derivative == active.derivative ||
        error("with constant coefficients the step does not store each coefficient once per cell and step; revise Section 2.3")
    define("numRecordAsWritten", sig(active.values_per_cell_step, 2))
    define("numRecordConstCoeffs", sig(constant.values_per_cell_step, 2))
end

# ---------------------------------------------------------------- cost of the 3D gradient
"Bytes of the reverse-sweep record per time step: slope of the memory beyond the stored states against the block length."
function record_per_step(rows)
    x = [r.block_size for r in rows]
    y = [r.peak_memory_rise_bytes - r.restart_bytes for r in rows]
    return sum((x .- mean(x)) .* (y .- mean(y))) / sum(abs2, x .- mean(x))
end

# The schedule identifiers come from the experiment design. Additional methods
# are valid, but dropping a slow schedule changes the slope and fastest time.
const BLOCK_SCHEDULES = (4, 8, 13, 24, 48, 96)
const SEGMENT_SCHEDULES = ((2, 34), (8, 64), (13, 91))
const REQUIRED_3D = (
    cylinder = ("forward", "hand_adjoint", "checkpointed", "two_level", "hand_adjoint_poles", "two_level_poles"),
    cylinder_blocks = (("block_$b" for b in BLOCK_SCHEDULES)...,
                       ("two_level_$(b)_$s" for (b, s) in SEGMENT_SCHEDULES)...),
    extruded = ("forward", "hand_adjoint", "two_level"),
    cylinder_together = ("forward_x5", "hand_adjoint_x5", "two_level_x5"))

# A joined observation and its source can contain the same stale field.
# Compare times within the row before using them across processes.
function check_3d_time(r)
    low, mid = r.minimum_seconds, r.median_seconds
    n = r.repeats
    0 < low <= mid < Inf && isinteger(n) && n > 0 && (n != 1 || low == mid) ||
        error("inconsistent 3D minimum, median or repetition count for $(r.method)")
    isinteger(r.peak_memory_rise_bytes) && 0 <= r.peak_memory_rise_bytes <= r.process_high_water_bytes ||
        error("invalid 3D memory rise")
    r.scale == "cylinder_together" && return  # No paired times across workers.
    # For an even count each median averages the two middle values.
    # Bound four normal-range roundings. Odd counts need no slack.
    slack = isodd(Int(n)) ? 0.0 : 4eps(Float64)
    for (kind, fastest, typical, paired) in (
            ("forward", r.own_forward_minimum_seconds, r.own_forward_seconds, r.paired_over_forward),
            ("hand", r.hand_adjoint_minimum_seconds, r.hand_adjoint_seconds, r.paired_over_hand))
        kind == "hand" && startswith(r.method, "forward") && continue
        0 < fastest <= typical < Inf && (n != 1 || fastest == typical) ||
            error("inconsistent 3D $kind reference for $(r.method)")
        # Median(1 / reference) >= 1 / median(reference). For a single
        # call the bounds coincide and give the exact measured ratio.
        0 < paired < Inf && (1 - slack) * (low / typical) <= paired <= (1 + slack) * (mid / fastest) ||
            error("impossible 3D paired cost against $kind for $(r.method)")
        if startswith(r.method, kind)
            (fastest, typical, paired) == (low, mid, 1) || error("inconsistent 3D $kind self-reference")
        end
    end
end

function check_scale(t, scale)
    all(==(scale), t.scale) && allunique(t.method) &&
        all(in(t.method), getproperty(REQUIRED_3D, Symbol(scale))) ||
        error("incomplete, duplicate or mislabeled 3D methods for $scale")
    wanted = getproperty(REQUIRED_3D, Symbol(scale))
    ids = findall(in(wanted), t.method)
    allequal(t.repeats[ids]) || error("mixed 3D repetition counts for $scale")
    foreach(k -> check_3d_time(at(t, k)), eachindex(t.method))
    if scale == "cylinder_blocks"
        for k in eachindex(t.method)
            b, s = t.block_size[k], t.segment_size[k]
            isinteger(b) && isinteger(s) && b > 0 && s >= 0 &&
                t.method[k] == (s == 0 ? "block_$(Int(b))" : "two_level_$(Int(b))_$(Int(s))") ||
                error("3D schedule disagrees with its block and segment sizes")
            # Checkpoint payload is subtracted before fitting the record slope.
            n = cld(Int(t.nt[k]), Int(b))
            per = s == 0 ? n : min(n, Int(s) ÷ Int(b))
            per > 0 || error("invalid 3D segment length")
            segments = cld(n, per)
            t.nt[k] == 560 && t.restart_states[k] == segments + per - 2 &&
                t.restart_bytes[k] == t.restart_states[k] * t.state_bytes[k] &&
                t.replayed_steps[k] == ((segments - 1) * per + n - segments) * b ||
                error("3D schedule disagrees with checkpoint or replay counts")
        end
    end
    return t
end

# The comparison has one pole, ten CPML cells and fixed windows. A method
# label alone does not establish that two rows measure the same problem.
function check_3d_grid(t, scale; previous=false)
    x, y, z, nt, cells = scale == "extruded" ? (200, 170, 170, 1312, 51 * 41^2) :
                                             (100, 80, 64, 560, 46 * 34 * 23)
    state = 8 * (9x*y*z + 80 * (x*y + y*z + x*z))
    for k in eachindex(t.method)
        (t.nx[k], t.ny[k], t.nz[k], t.nt[k], t.mask_voxels[k], t.threads[k]) ==
            (x, y, z, nt, cells, 1) || error("wrong 3D grid or thread count for $scale")
        m = t.method[k]
        m in getproperty(REQUIRED_3D, Symbol(scale)) || continue
        (startswith(m, "forward") || startswith(m, "hand")) && continue
        b, s = t.block_size[k], t.segment_size[k]
        isinteger(b) && 0 < b <= nt && isinteger(s) && s >= 0 && s % b == 0 ||
            error("invalid 3D block or segment length")
        step = (endswith(m, "_poles") ? 12 : 9) * 8 * cells
        t.state_bytes[k] == state && t.record_bytes[k] == (previous ? 0 : b * step) ||
            error("wrong 3D state or record size for $m")
        scale == "cylinder_blocks" && continue  # check_scale validates these replay counts.
        if m == "checkpointed"
            b == ceil(Int, sqrt(nt)) && s == 0 || error("wrong checkpointed schedule")
        elseif previous
            s > 0 || error("missing previous segment length")
        else
            b == round(Int, sqrt(nt * state / step)) && s == 0 || error("wrong default 3D schedule")
        end
        n = cld(nt, Int(b))
        per = s == 0 ? n : min(n, Int(s) ÷ Int(b))
        groups = cld(n, per)
        t.restart_states[k] == groups + per - 2 && t.restart_bytes[k] == state * t.restart_states[k] &&
            t.replayed_steps[k] == ((groups - 1) * per + n - groups) * b ||
            error("3D checkpoint or replay_steps_per_survey mismatch for $m")
    end
    return t
end

# Compare every field, including the intentionally undefined (NaN) references.
# A successful join from an earlier run cannot stand in for today's parts.
function ad3d(bench=BENCH)
    joined = table(joinpath(bench, "ad3d.csv"))
    rows = keyed_rows(joined, r -> (r.scale, r.method), "joined 3D benchmark")
    for name in keys(REQUIRED_3D)
        part = check_scale(required_table(joinpath(bench, "ad3d_$name.csv")), String(name))
        check_3d_grid(part, String(name))
        for k in eachindex(part.method)
            key = (part.scale[k], part.method[k])
            isequal(pop!(rows, key, nothing), at(part, k)) ||
                error("joined 3D benchmark disagrees with $key")
        end
    end
    isempty(rows) || error("joined 3D benchmark has rows absent from the parts")
    return joined
end

"Rows of one scale of the 3D benchmark, by method."
# The forward solve and the hand adjoint are timed in every process of a 3D table, next to the
# method of the row (the hand adjoint of the _poles rows returns the pole gradients as well). Their
# time in Table 5 and in the text is the fastest repetition over all processes of the table, the
# fastest of N: one process can run under a heavier load of the rest of the machine than the others.
# The forward solves of each row remain the paired ratios of its own process.
function fastest_reference(rows, kind; poles=false)
    times = Float64[]
    for (m, r) in rows
        if kind === :forward
            push!(times, m == "forward" ? r.minimum_seconds : r.own_forward_minimum_seconds)
        else
            endswith(m, "_poles") == poles || continue
            push!(times, m == (poles ? "hand_adjoint_poles" : "hand_adjoint") ? r.minimum_seconds : r.hand_adjoint_minimum_seconds)
        end
    end
    times = filter(isfinite, times)
    isempty(times) && error("no repetition of the $(kind) reference in the 3D table")
    return minimum(times)
end
function ad3d_rows(t, scale)
    keep = findall(==(scale), t.scale)
    return Dict(t.method[k] => at(t, k) for k in keep)
end
# The tables of the package before the AD step (commit 3dc07fc), measured on the same machine by the
# benchmark script of the current package (run_benchmarks.sh with GPR_BENCH_SCRIPTS naming the current
# examples and GPR_DATA=data/previous), which writes the paired-ratio columns.
function previous3d(scale)
    path = joinpath(DATA, "previous", "bench", "ad3d_$scale.csv")
    t = scale == "cylinder_blocks" ? required_table(path) : table(path)
    return check_3d_grid(check_scale(t, scale), scale; previous=true)
end

# Check the full cylinder window, even when both comparison files lost the
# same slice. The order of the voxels does not matter.
function check_cylinder(s, m)
    n = length(m.i)
    n == s.parameters == 46 * 34 * 23 &&
        allunique(zip(m.i, m.j, m.k)) && all(in(28:73), m.i) && all(in(24:57), m.j) && all(in(22:44), m.k) ||
        error("incomplete, duplicate or different voxel coordinates in the 3D window")
    all(isfinite, m.eps_est) && all(isfinite, m.eps_true) && all(isfinite, m.eps_host) &&
        all(k -> m.x_m[k] == (m.i[k] - 0.5) * s.spacing_m &&
                 m.y_m[k] == (m.j[k] - 0.5) * s.spacing_m &&
                 m.depth_m[k] == (m.k[k] - 18 + 0.5) * s.spacing_m, eachindex(m.i)) ||
        error("inconsistent 3D model coordinates or values")
    inside = m.eps_true .!= m.eps_host
    m.target == inside && count(inside) == s.target_voxels > 0 || error("inconsistent 3D target mask")
    estimate, truth, background = m.eps_est[inside], m.eps_true[inside], m.eps_host[inside]
    contrast = mean(truth .- background)
    extreme = contrast > 0 ? maximum(estimate) : minimum(estimate)
    agrees(s.rmse, window_rmse(m, :eps_est)) && agrees(s.target_mean, mean(estimate)) &&
        s.target_extreme == extreme &&
        agrees(s.contrast_recovery_pct, 100 * (mean(estimate .- background) / contrast)) ||
        error("3D summary and model disagree")
end

function inversion3d(label, root=DATA)
    stem = joinpath(root, "inversion3d_$label")
    mode, weight, short = match(r"^(cuda|ad)_lambda([0-9.]+)(_50)?$", label).captures
    cap = isnothing(short) ? 300 : 50
    s = only_row(table(stem * "_summary.csv"))
    check_cap(s, cap, label)
    s.gradient == mode && s.lambda == parse(Float64, weight) && s.iterations == cap &&
        (s.nx, s.ny, s.nz, s.steps, s.shots, s.traces_per_shot, s.spacing_m) == (100, 80, 64, 560, 5, 468, 0.01) ||
        error("3D run does not match the requested mode, penalty, iterations or grid for $label")
    h = required_table(stem * "_history.csv")
    check_history(s, h, label)
    last(h.reg_eps) == s.penalty_final || error("3D penalty disagrees with the history for $label")
    m = required_table(stem * "_model.csv")
    check_cylinder(s, m)
    return s, m
end
from("numThreeDAdOverForward", "numThreeDHandOverForward", "numThreeDAdOverHand", "numThreeDAgreement", "numPoleGradientForward",
     "numPoleGradientAgreement", "numThreeDReps", "numThreeDBlock", "numThreeDRecordMB", "numThreeDWindowCells",
     "numThreeDSingleSweep", "numThreeDMemoryGB", "numThreeDAdIterMinutes", "numThreeDPreviousOverForward", "numThreeDPreviousReps", "numRecordStates",
     "numThreeDPreviousSweepGB", "numCostRowsThreeD", "numThreeDHandIterMinutes", "numThreeDPreviousFastest",
     "numThreeDPreviousForwardSeconds", "numThreeDCurrentForwardSeconds"; partial_benchmark=true) do
    c = ad3d_rows(ad3d(), "cylinder")
    forward, hand, ad, poles = timed(c["forward"]), timed(c["hand_adjoint"]), timed(c["two_level"]), timed(c["two_level_poles"])
    hand_poles = timed(c["hand_adjoint_poles"])
    costs = ratio_display(over_forward(ad), over_forward(hand))
    define("numThreeDAdOverForward", costs.a); define("numThreeDHandOverForward", costs.b)
    1.5 <= over_forward(hand) <= 2.6 ||
        error("the 3D hand adjoint does not cost about two forward solves; revise the response")
    define("numThreeDAdOverHand", costs.ratio)
    # The caption of Table 5: in 3D the AD gradient costs less than twice the hand adjoint, with two
    # and with four properties (the extruded grid is checked below).
    over_forward(ad) / over_forward(hand) < 2 && over_forward(poles) / over_forward(hand_poles) < 2 ||
        error("the 3D AD gradient does not cost less than twice the hand adjoint; revise the caption of Table 5")
    # The four-property gradient also includes permittivity and conductivity.
    bulk = (ad.eps_gradient_relative_l2, ad.sigma_gradient_relative_l2,
            poles.eps_gradient_relative_l2, poles.sigma_gradient_relative_l2)
    all(x -> 0 <= x < Inf, bulk) || error("invalid 3D permittivity or conductivity gradient error")
    define("numThreeDAgreement", power(max(maximum(bulk), 1e-16)))
    # Section 4.1 and the response: the gradient with respect to all four properties costs within about
    # a tenth of that with respect to two (both numbers are given; 0.97 and 1.10 in two runs).
    abs(over_forward(poles) / over_forward(ad) - 1) < 0.15 ||
        error("the four-property 3D gradient does not cost within about a tenth of the two-property one; revise Section 4.1")
    define("numPoleGradientForward", sig(over_forward(poles), 2))
    define("numPoleGradientAgreement", power(max(poles.strength_gradient_relative_l2, poles.relaxation_gradient_relative_l2, 1e-16)))
    # Table 5: every row of this grid has the stated number of runs, except the forward step as it stands;
    # the rows of the extruded grid are single runs (checked with that grid below).
    all(r -> r.repeats == ad.repeats, (forward, hand, poles, hand_poles)) || error("the rows of the 3D inversion grid have different numbers of runs; revise Table 5")
    define("numThreeDReps", count_text(ad.repeats))
    # The record of the 3D AD step: nine values per window cell and step for one pole (Section 3.6).
    R = ad.record_bytes / ad.block_size
    R == 9 * 8 * ad.mask_voxels || error("the 3D record is not nine values per window cell and step")
    # Section 3.6 calls this grid that of the inversion: 100 x 80 x 64 cells, 560 steps, the same window.
    s3 = only_row(table(joinpath(DATA, "inversion3d_cuda_lambda0.001_summary.csv")))
    (ad.nx, ad.ny, ad.nz, ad.nt) == (s3.nx, s3.ny, s3.nz, s3.steps) == (100, 80, 64, 560) && ad.mask_voxels == s3.parameters ||
        error("the 3D benchmark grid is not that of the 3D inversion; revise Section 3.6")
    define("numThreeDRecordMB", sig(R / 1e6, 2)); define("numThreeDWindowCells", count_text(ad.mask_voxels))
    define("numThreeDSingleSweep", gigabytes(R * ad.nt))
    # Section 3.6: this record exceeds the budget of one sweep, so the gradient runs in blocks.
    R * ad.nt > 2^28 && ad.block_size < ad.nt || error("the 3D gradient of the inversion grid is one sweep; revise Section 3.6")
    define("numThreeDBlock", count_text(ad.block_size)); define("numThreeDMemoryGB", gigabytes(ad.peak_memory_rise_bytes))
    # The gradients of the five shots of the 3D inversion, one after the other on one thread.
    define("numThreeDAdIterMinutes", sig(5 * ad.minimum_seconds / 60, 2))
    # The same five gradients with the hand adjoint on one thread, which Section 3.6 sets beside them.
    define("numThreeDHandIterMinutes", sig(5 * fastest_reference(c, :hand) / 60, 2))
    # The Conclusions set these minutes against the seconds of an iteration on the GPU.
    5 * ad.minimum_seconds >= 60 || error("the five AD gradients of an iteration take less than a minute; revise the Conclusions")
    # The forward step as it stands, differentiated by the package before the AD step (two levels by default).
    before = ad3d_rows(previous3d("cylinder"), "cylinder")["two_level"]
    timed(before)
    define("numThreeDPreviousOverForward", sig(over_forward(before), 2)); define("numThreeDPreviousReps", count_text(before.repeats))
    # A minimum from a different process can give the opposite order to the
    # paired ratios. Identify the fastest forward solve in each AD process.
    for (name, r) in (("numThreeDPreviousForwardSeconds", before), ("numThreeDCurrentForwardSeconds", ad))
        isfinite(r.own_forward_minimum_seconds) && 0 < r.own_forward_minimum_seconds <= r.own_forward_seconds ||
            error("inconsistent 3D forward reference")
        define(name, sig(r.own_forward_minimum_seconds, 3))
    end
    before.own_forward_minimum_seconds > ad.own_forward_minimum_seconds ||
        error("the earlier 3D forward solve is not slower; revise Appendix C")
    # Sections 3.6 and 4 compare costs in forward solves. Check the order
    # with each method normalized to its hand adjoint as well.
    over_forward(before) > over_forward(ad) && against(before, ad) > 1 ||
        error("the 3D AD step no longer lowers the paired cost of the forward step as written; revise Section 3.6")
    ad.peak_memory_rise_bytes < before.peak_memory_rise_bytes ||
        error("the 3D AD step does not need less memory than the step as it stands; revise the Discussion")
    sweep = ad3d_rows(previous3d("cylinder_blocks"), "cylinder_blocks")
    record = record_per_step([r for (m, r) in sweep if startswith(m, "block_")])
    define("numRecordStates", sig(record / before.state_bytes, 2)); define("numThreeDPreviousSweepGB", gigabytes(record * before.nt))
    # The appendix reports the lowest cost in forward solves for the original step.
    # Compare the new schedule with that cost.
    fastest = minimum(over_forward(timed(r)) for r in vcat([before], [r for (m, r) in sweep]))
    over_forward(ad) < fastest || error("the 3D AD step no longer costs fewer forward solves than every measured schedule of the original step; revise the Discussion")
    define("numThreeDPreviousFastest", sig(fastest, 2))
    grid = "\$100\\times80\\times64\$"
    line(name, r; solves=sig(over_forward(r), 2), time=r.minimum_seconds) = "$grid & $name & $(sig(time, 3)) & $solves & $(gigabytes(r.peak_memory_rise_bytes)) \\\\"
    define("numCostRowsThreeD", join([
        line("Forward solve", forward; solves="1", time=fastest_reference(c, :forward)),
        line("Hand adjoint", hand; solves=costs.b, time=fastest_reference(c, :hand)),
        line("AD gradient, blocks of $(count_text(ad.block_size))", ad; solves=costs.a),
        line("AD gradient, four properties", poles),
        line("Hand adjoint, four properties", hand_poles; time=fastest_reference(c, :hand; poles=true)),
        line("AD of the forward step as it stands", before)], "\n    "))
end
# Five shots at once, each on a core of its own, against one shot alone.
from("numConcurrentForward", "numConcurrentHand", "numConcurrentAd"; partial_benchmark=true) do
    t = ad3d()
    alone, group = ad3d_rows(t, "cylinder"), ad3d_rows(t, "cylinder_together")
    single = Dict("forward" => fastest_reference(alone, :forward), "hand_adjoint" => fastest_reference(alone, :hand),
                  "two_level" => timed(alone["two_level"]).minimum_seconds)
    together(method) = timed(group[method * "_x5"]).minimum_seconds / single[method]
    # Section 3.6 says that shots computed at once take longer than one shot alone.
    all(m -> together(m) > 1, ("forward", "hand_adjoint", "two_level")) ||
        error("concurrent shots are not slower than one shot alone; revise the text on concurrent shots")
    define("numConcurrentForward", sig(together("forward"), 2)); define("numConcurrentHand", sig(together("hand_adjoint"), 2))
    define("numConcurrentAd", sig(together("two_level"), 2))
end
# The primary problem extruded to 3D (scale extruded, single runs).
from("numRefSteps", "numRefRecordMB", "numRefBlock", "numRefMemoryGB", "numRefAdMinutes", "numRefHandMinutes", "numRefHand",
     "numRefAdOverHand", "numCostRowsExtruded"; partial_benchmark=true) do
    e = ad3d_rows(ad3d(), "extruded")
    forward, hand, ad = timed(e["forward"]), timed(e["hand_adjoint"]), timed(e["two_level"])
    # Single runs: the forward solves of a row are the ratio of its time to that of the forward
    # solve of the table, so that Table 5, the minutes in the text and the ratio agree.
    fwd, hnd = fastest_reference(e, :forward), fastest_reference(e, :hand)
    time_of(r) = r === forward ? fwd : r === hand ? hnd : r.minimum_seconds
    seconds(r) = sig(time_of(r), 4)
    single(r) = derived(time_of(r), fwd; quoted=4)
    R = ad.record_bytes / ad.block_size
    # Section 3.6 and the response: nine values per cell of the 51 x 41 x 41 window of the 200 x 170 x 170 grid.
    all(r -> r.repeats == 1, (forward, hand, ad)) || error("the rows of the extruded grid are not single runs; revise Table 5")
    (ad.nx, ad.ny, ad.nz) == (200, 170, 170) && ad.mask_voxels == 51 * 41 * 41 && R == 9 * 8 * ad.mask_voxels ||
        error("the record of the extruded grid is not nine values per cell of its window")
    define("numRefSteps", count_text(ad.nt)); define("numRefRecordMB", sig(R / 1e6, 2))
    define("numRefBlock", count_text(ad.block_size)); define("numRefMemoryGB", gigabytes(ad.peak_memory_rise_bytes))
    minutes = ratio_display(ad.minimum_seconds / 60, hnd / 60)
    ad.minimum_seconds / hnd < 2 ||
        error("the AD gradient of the extruded grid does not cost less than twice the hand adjoint; revise the caption of Table 5")
    define("numRefAdMinutes", minutes.a); define("numRefHandMinutes", minutes.b)
    # Section 3.6 derives the ratio from the minutes that it quotes.
    define("numRefHand", gigabytes(hand.peak_memory_rise_bytes))
    define("numRefAdOverHand", minutes.ratio)
    # The Discussion says that the record no longer limits this grid: one shot takes a small part of the workstation.
    memory = first(table(joinpath(BENCH, "gradients_primary.csv")).host_physical_bytes)
    ad.peak_memory_rise_bytes < 0.2 * memory ||
        error("one AD shot of the extruded grid takes a fifth of the workstation or more; revise Section 4.1")
    grid = "\$200\\times170\\times170\$"
    line(name, r; solves=single(r)) = "$grid & $name & $(seconds(r)) & $solves & $(gigabytes(r.peak_memory_rise_bytes)) \\\\"
    define("numCostRowsExtruded", join([
        line("Forward solve", forward; solves="1"),
        line("Hand adjoint", hand),
        line("AD gradient, blocks of $(count_text(ad.block_size))", ad)], "\n    "))
end
# Match the five-shot estimates to the actual single-shot schedule. These payloads
# omit working arrays and the receiver tape. The measured RSS rise is separate.
from("numRefHalo", "numStateMB", "numCpmlMB", "numTrafficMB", "numFullStateTB", "numAllGB", "numBlockedGB",
     "numRestartCount", "numReplayCount", "numCheckpointIO", "numGradientMB"; partial_benchmark=true) do
    ad = ad3d_rows(ad3d(), "extruded")["two_level"]
    t = table(joinpath(VALIDATION, "resources_3d.csv"))
    rows = findall(k -> t.poles[k] == 1 && t.active_shots[k] == 5 && t.block_size[k] == ad.block_size,
                   eachindex(t.metric))
    !isempty(rows) && all(rows) do k
        (t.nx[k],t.ny[k],t.nz[k],t.nt[k],t.segment_size[k],t.npml[k],t.parameters[k],
         t.shots[k],t.word_bytes[k],t.px[k],t.py[k],t.pz[k]) ==
        (ad.nx,ad.ny,ad.nz,ad.nt,ad.nt,10,2*ad.mask_voxels,5,8,2,2,2)
    end || error("3D resource estimates do not match the extruded experiment")
    estimate(name) = t.estimate[only(filter(k -> t.metric[k] == name, rows))]
    state, record = ad.state_bytes, ad.record_bytes / ad.block_size
    faces = ad.ny*ad.nz + ad.nx*ad.nz + ad.nx*ad.ny
    state == 9*8*ad.nx*ad.ny*ad.nz + 8*8*10*faces || error("unexpected single-pole state size")
    for (name, expected) in (
        ("cpml_bytes", 8*8*10*faces),
        ("state_bytes", state),
        ("record_bytes_per_step", record),
        ("per_shot_restart_states", ad.restart_states),
        ("replay_steps_per_survey", 5*ad.replayed_steps),
        ("simultaneous_store_all_bytes", 5*(state + ad.nt*record)),
        ("simultaneous_block_trajectory_bytes", 5*(state + ad.restart_bytes + ad.record_bytes)),
        ("state_read_write_bytes_per_step", 2state),
        ("survey_disk_checkpoint_io_bytes", 10*ad.restart_bytes),
        ("accumulated_gradient_bytes", 16*ad.mask_voxels),
        ("halo_sent_bytes_per_step_per_shot", 32faces))
        estimate(name) == expected || error("inconsistent extruded-grid estimate for $name")
    end
    define("numRefHalo", megabytes(estimate("halo_sent_bytes_per_step_per_shot")))
    define("numStateMB", megabytes(state, 3))
    define("numCpmlMB", megabytes(estimate("cpml_bytes")))
    define("numTrafficMB", megabytes(estimate("state_read_write_bytes_per_step"), 3))
    define("numFullStateTB", sig(5 * (ad.nt + 1) * state / 1e12, 3))
    define("numAllGB", gigabytes(estimate("simultaneous_store_all_bytes"), 3))
    define("numBlockedGB", gigabytes(estimate("simultaneous_block_trajectory_bytes"), 3))
    define("numRestartCount", count_text(ad.restart_states))
    define("numReplayCount", count_text(ad.replayed_steps))
    define("numCheckpointIO", gigabytes(estimate("survey_disk_checkpoint_io_bytes"), 3))
    define("numGradientMB", megabytes(estimate("accumulated_gradient_bytes"), 3))
end

# Range of the measured ratio of the AD gradient to the hand adjoint over the
# two primary windows, the fine grid and the 3D cylinder and extruded grids.
from("numRatioLow", "numRatioHigh", "numAdForwardLow", "numAdForwardHigh"; partial_benchmark=true) do
    two = table(joinpath(BENCH, "loops_primary.csv")); fine = table(joinpath(BENCH, "loops_fine.csv")); t = ad3d()
    first_row(u, loops, mode) = at(u, first(findall(i -> u.loops[i] == loops && u.mode[i] == mode, eachindex(u.mode))))
    cylinder, extruded = ad3d_rows(t, "cylinder"), ad3d_rows(t, "extruded")
    fwd, hnd = fastest_reference(extruded, :forward), fastest_reference(extruded, :hand)
    single(r) = (r.method == "hand_adjoint" ? hnd : r.minimum_seconds) / fwd
    # The forward solves of the AD gradient and of the hand adjoint on each grid, as quoted for it.
    pairs = [(over_forward(first_row(u, "window", "ad")), over_forward(first_row(u, "regions", "hand"))) for u in (two, fine)]
    push!(pairs, (over_forward(cylinder["two_level"]), over_forward(cylinder["hand_adjoint"])))
    push!(pairs, (single(extruded["two_level"]), single(extruded["hand_adjoint"])))
    # The four Debye properties on the grid of the 3D inversion, the one comparison of gradients with
    # respect to the pole properties (Table 5).
    push!(pairs, (over_forward(cylinder["two_level_poles"]), over_forward(cylinder["hand_adjoint_poles"])))
    # Both property sets use the cylinder inversion window. Only the
    # whole-subsurface control lies outside the range in the Discussion.
    forwards = first.(pairs)
    whole = subsurface_window()
    push!(pairs, (whole.paired_ad_over_forward, whole.paired_hand_over_forward))
    ratios = [a / h for (a, h) in pairs]
    # The Discussion says that the AD gradient costs more than the hand adjoint, by the range quoted.
    all(r -> 1 < r < 3, ratios) || error("the AD gradient does not cost more than the hand adjoint on every grid, by less than three times ($ratios); revise the Discussion")
    define("numRatioLow", sig(minimum(ratios), 2)); define("numRatioHigh", sig(maximum(ratios), 2))
    define("numAdForwardLow", sig(minimum(forwards), 2)); define("numAdForwardHigh", sig(maximum(forwards), 2))
end

# ---------------------------------------------------------------- 3D solver and inversion
from("numCavityPhase", "numCavityDecay") do
    t = table(joinpath(VALIDATION, "physics3d_cavity.csv"))
    finest = t.refinement .== maximum(t.refinement)
    decay = [something(tryparse(Float64, string(x)), NaN) for x in t.decay_rel_error[finest]]
    define("numCavityPhase", sig_up(100 * maximum(t.phase_rel_error[finest]), 1))
    define("numCavityDecay", sig_up(100 * maximum(filter(!isnan, decay)), 1))
end
from("numGprmaxOhmic", "numGprmaxDebye") do
    t = table(joinpath(VALIDATION, "gprmax3d_performance.csv"))
    # The agreement of GPRADFWI with gprMax in double precision (the solver column names the code).
    double = (t.precision_bits .== 64) .& (t.solver .== "GPRADFWI")
    worst(pattern) = maximum(t.worst_resolved_channel_relative_l2[double .& occursin.(pattern, t.case)])
    define("numGprmaxOhmic", power(worst(r"ohmic"i))); define("numGprmaxDebye", power(worst(r"debye"i)))
end
from("numThreeDSamples", "numThreeDUnknowns", "numThreeDReduction", "numThreeDRecovery", "numThreeDRmse", "numThreeDHostRmse",
     "numThreeDIterations", "numThreeDGpuMinutes", "numThreeDOtherRmseLow", "numThreeDOtherRmseHigh",
     "numThreeDPeak", "numThreeDGpuIterSeconds", "numThreeDOtherRecoveryLow", "numThreeDOtherRecoveryHigh") do
    s, model = inversion3d("cuda_lambda0.001")
    define("numThreeDSamples", count_text(s.shots * s.traces_per_shot * s.steps)); define("numThreeDUnknowns", count_text(s.parameters))
    define("numThreeDReduction", fixed(s.data_reduction_pct, 1)); define("numThreeDRecovery", pct(s.contrast_recovery_pct))
    define("numThreeDRmse", fixed(s.rmse, 2)); define("numThreeDPeak", fixed(s.target_extreme, 1))
    define("numThreeDIterations", count_text(s.iterations)); define("numThreeDGpuMinutes", sig(s.wall_seconds / 60, 2))
    s.shots == 5 || error("the 3D inversion does not have the five shots that the text counts")
    define("numThreeDGpuIterSeconds", sig(s.wall_seconds / s.iterations, 2))
    s.wall_seconds / s.iterations < 30 || error("an iteration on the GPU takes half a minute or more; revise the Conclusions")
    start = sqrt(mean(abs2, model.eps_host .- model.eps_true))
    define("numThreeDHostRmse", fixed(start, 2))
    # The weight 1e-3 was fixed before these runs; the other weights show how
    # much the image depends on it. None of them is chosen by its error.
    others = [first(inversion3d("cuda_lambda$(weight)")) for weight in ("0.0", "0.0002", "0.003")]
    define("numThreeDOtherRmseLow", fixed_bound(minimum(o.rmse for o in others), 2, RoundDown))
    define("numThreeDOtherRmseHigh", fixed_bound(maximum(o.rmse for o in others), 2, RoundUp))
    define("numThreeDOtherRecoveryLow", fixed_bound(minimum(o.contrast_recovery_pct for o in others), 0, RoundDown))
    define("numThreeDOtherRecoveryHigh", fixed_bound(maximum(o.contrast_recovery_pct for o in others), 0, RoundUp))
    inversion_row("cylinder", "3D cylinder", s.parameters, s.iterations, s.data_reduction_pct,
                  pct(s.contrast_recovery_pct), start, s.rmse)
end
from("numThreeDAdIterations", "numThreeDAdHours", "numThreeDAdGpuMinutes", "numThreeDModelDifference",
     "numThreeDAdRmse", "numThreeDAdRecovery") do
    (a, a_model), (g, g_model) = inversion3d("ad_lambda0.001_50"), inversion3d("cuda_lambda0.001_50")
    a.iterations == g.iterations || error("the two 3D runs stopped at different iterations")
    define("numThreeDAdIterations", count_text(a.iterations)); define("numThreeDAdHours", sig(a.wall_seconds / 3600, 2))
    define("numThreeDAdGpuMinutes", sig(g.wall_seconds / 60, 2))
    voxels(m) = Dict(zip(zip(m.i, m.j, m.k), m.eps_est))
    av, gv = voxels(a_model), voxels(g_model)
    keys(av) == keys(gv) || error("the 3D model tables use different voxel coordinates")
    difference = maximum(abs(value - gv[position]) for (position, value) in av)
    define("numThreeDModelDifference", power(max(difference, 1e-16)))
    difference <= 1e-5 || error("the AD run no longer reproduces the GPU run; revise Section 3.7")
    define("numThreeDAdRmse", fixed(a.rmse, 2)); define("numThreeDAdRecovery", pct(a.contrast_recovery_pct))
end

# ---------------------------------------------------------------- inversion table
from("numInversionRows") do
    order = ("primary", "lambda_low", "lambda_high", "lambda_zero", "two_targets", "window", "two_pole", "one_pole",
             "wrong_host", "estimated_host", "noise_30", "noise_20", "noise_10", "cylinder")
    absent = filter(k -> !haskey(inversion_rows, k), collect(order))
    isempty(absent) || unavailable("no data for the rows " * join(absent, ", "))
    define("numInversionRows", join((inversion_rows[k] for k in order), "\n    "))
end

# Sections 2.5 and 3.2: every 2D inversion stops after at most 300 iterations, except the window run
# continued to 1,500 (checked with its section).
from("numIterationCap") do
    counts = Pair{String,Float64}[]
    for label in ("primary_lambda0.0", "primary_lambda0.1", "primary_lambda10.0", "two_targets", "window")
        push!(counts, label => convergence(label).iterations)
    end
    tables = vcat(joinpath.(DATA, ["primary_summary.csv", "background_summary.csv", "physics_eps_inf.csv", "physics_eps_static.csv",
                                   "physics_effective.csv", "twopole_one_pole.csv", "twopole_one_pole_loss.csv", "twopole_two_pole.csv"]),
                  [joinpath(DATA, "joint_runs", f) for f in readdir(joinpath(DATA, "joint_runs")) if !occursin(r"_(maps|trace)\.csv$", f)],
                  [joinpath(DATA, "noise_runs", f) for f in readdir(joinpath(DATA, "noise_runs")) if endswith(f, ".csv")])
    foreach(path -> append!(counts, basename(path) .=> table(path).iterations), tables)
    over = filter(c -> !(last(c) <= 300), counts)
    isempty(over) || error("2D inversions beyond 300 iterations: $(first.(over)); revise Sections 2.5 and 3.2")
    define("numIterationCap", "300")
end

# The largest load that the rest of the machine put on it during the timings of the text and the
# figures: every row of each timing table (Fig. 2 plots rows that no sentence quotes).
from("numLoadHigh") do
    isempty(TIMING_LOADS) && unavailable("no timing row was read")
    tables = vcat(joinpath.(BENCH, ["loops_primary.csv", "loops_fine.csv", "blocks_primary.csv", "split_primary.csv",
                                     "scatter_primary.csv", "window_cost_primary.csv", "threads_primary.csv", "ad3d.csv"]),
                  joinpath.(DATA, "previous", "bench", ["ad3d_cylinder.csv", "ad3d_cylinder_blocks.csv"]))
    inputs = table.(tables)
    # Check the complete timing set here so partial comparisons can use just the ratios.
    check_pass_times(only(t for t in inputs if hasproperty(t, :part)), :part)
    check_pass_times(only(t for t in inputs if hasproperty(t, :form)), :form)
    define("numLoadHigh", quoted_load_bound(inputs))
end

# A macro that the manuscript uses but no table defines is written as "??",
# so that the text still compiles and the gap is visible.
# Without the manuscript next to the data (a copy of these scripts in the package),
# every macro is written and none is checked against the text.
let used = Set{String}(), root = PAPER
    sections = joinpath(root, "sections")
    sources = vcat(isdir(sections) ? filter(endswith(".tex"), readdir(sections; join=true)) : String[],
                   filter(isfile, joinpath.(root, ["main.tex", "response.tex", "highlights.tex", "coverletter.tex"])))
    for file in sources, m in eachmatch(r"\\(num[A-Z][A-Za-z]+)", read(file, String))
        push!(used, m[1])
    end
    defined = Set(first.(MACROS))
    for name in sort(collect(setdiff(used, defined)))
        define(name, placeholder(name))
        push!(MISSING, name * "  <- used in the text, no table defines it")
    end
    unused = sort(collect(setdiff(defined, used)))
    isempty(sources) || isempty(unused) || println("defined but not used: ", join(unused, ", "))
end

mkpath(dirname(OUT))
open(OUT, "w") do io
    println(io, "% Generated by scripts/numbers.jl from the data tables. Do not edit.")
    for (name, value) in MACROS
        println(io, "\\newcommand{\\", name, "}{", value, "}")
    end
end
println("wrote $(length(MACROS)) macros to $OUT")
isempty(MISSING) || (println("missing:"); foreach(m -> println("  ", m), MISSING))
