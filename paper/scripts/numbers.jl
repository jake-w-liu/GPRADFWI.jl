# Every number quoted in the manuscript, computed from the data tables and
# written as LaTeX macros, so that text, tables and abstract cannot disagree.
#   julia numbers.jl
# A macro whose table is missing is written as "??" and listed on the terminal.
using Statistics, Printf

const HERE = @__DIR__
# GPR_DATA names another data folder, as for the experiment and figure scripts.
const DATA = normpath(get(ENV, "GPR_DATA", joinpath(HERE, "..", "data")))
const BENCH = joinpath(DATA, "bench")
# GPR_PACKAGE names the package checkout, as for the launchers in data_generation/.
const PACKAGE_RESULTS = normpath(joinpath(get(ENV, "GPR_PACKAGE", joinpath(HERE, "..", "GPRADFWI.jl")), "benchmarks", "results"))
# The manuscript that reads the macros; GPR_PAPER names another revision folder.
const PAPER = normpath(get(ENV, "GPR_PAPER", joinpath(HERE, "..", "paper_revise2")))
const OUT = joinpath(PAPER, "numbers.tex")

# ---------------------------------------------------------------- tables
"Columns of a CSV file with `#` comment lines, as a NamedTuple of vectors."
function table(path)
    lines = filter(l -> !startswith(l, '#') && !isempty(strip(l)), readlines(path))
    names = Symbol.(split(first(lines), ','))
    cells = [split(l, ',') for l in lines[2:end]]
    # A column is numeric when its filled cells are numbers; an empty cell is then NaN.
    function column(k)
        v = [c[k] for c in cells]
        filled = filter(!isempty, v)
        numeric = !isempty(filled) && all(x -> tryparse(Float64, x) !== nothing, filled)
        return numeric ? [isempty(x) ? NaN : parse(Float64, x) for x in v] : String.(v)
    end
    return NamedTuple{Tuple(names)}(Tuple(column(k) for k in eachindex(names)))
end
comment(path) = first(filter(startswith('#'), readlines(path)))
"Row `k` of the table `t`."
at(t, k) = NamedTuple{keys(t)}(Tuple(c[k] for c in t))
"The single row of `t` in which column `key` equals `value`."
row(t, key, value) = at(t, only(findall(==(value), getproperty(t, key))))
only_row(t) = at(t, only(eachindex(first(t))))

# ---------------------------------------------------------------- formats
"`x` with `n` significant figures and thousands separators."
function sig(x, n=3)
    x == 0 && return "0"
    digits = n - 1 - floor(Int, log10(abs(x)))
    r = round(x; digits)
    s = digits > 0 ? @sprintf("%.*f", digits, r) : string(round(Int, r))
    whole, frac = occursin('.', s) ? split(s, '.') : (s, "")
    sign = startswith(whole, '-') ? "-" : ""
    whole = lstrip(whole, '-')
    length(whole) > 3 && (whole = replace(whole, r"(?<=\d)(?=(\d{3})+$)" => "{,}"))
    return sign * whole * (isempty(frac) ? "" : "." * frac)
end
fixed(x, d) = @sprintf("%.*f", d, x)
"A percentage as a whole number."
pct(x) = fixed(x, 0)
signed(x, n=2) = (x < 0 ? "\$-" : "\$+") * sig(abs(x), n) * "\$"
"`x` as a power of ten with a one-digit mantissa."
function power(x)
    e = floor(Int, log10(abs(x)))
    m = round(Int, x / 10.0^e)
    m == 10 && ((m, e) = (1, e + 1))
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
"Run `body`, which defines macros from one table; on failure define `names` as ??."
function from(body, names...)
    start = length(MACROS)
    try
        body()
    catch err
        resize!(MACROS, start)
        foreach(n -> define(n, placeholder(n)), names)
        push!(MISSING, join(names, ", ") * "  <- " * first(sprint(showerror, err), 90))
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
# Second pole of the upper layer in the two-pole test (scripts/exp_twopole.jl).
define("numSecondPoleSigma", sig(1e3 * pole_conductivity(FC, 1.0, 2e-9), 2))
define("numSecondPoleEps", sig(1.0 / (1 + (2π * FC * 2e-9)^2), 1))


# ---------------------------------------------------------------- inversions of the permittivity
from("numCpuModel", "numJuliaVersion", "numEnzymeVersion") do
    line = comment(joinpath(DATA, "primary_summary.csv"))
    m = match(r"Julia ([\d.]+), Enzyme ([\d.]+), GPRADFWI [\d.]+(?: \([^)]*\))?, (.*), threads", line)
    isnothing(m) && error("unrecognized provenance line: $line")
    define("numJuliaVersion", m[1]); define("numEnzymeVersion", m[2])
    define("numCpuModel", strip(replace(m[3], "(R)" => "", "(TM)" => "")))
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
     "numEdgeShare", "numHostRmse") do
    t = table(joinpath(DATA, "primary_summary.csv"))
    ad, hand = row(t, :gradient, "checkpointed_ad"), row(t, :gradient, "hand_adjoint")
    primary_final[] = ad.data_final
    define("numPrimaryIterations", count_text(ad.iterations)); define("numPrimaryHandIterations", count_text(hand.iterations))
    define("numPrimaryAdHandDiff", power(max(hand.max_abs_difference_from_ad, 1e-16)))
    define("numPrimaryReduction", fixed(ad.data_reduction_pct, 1))
    define("numPrimaryPeak", fixed(ad.target_extreme, 1))
    define("numPrimaryRecovery", pct(ad.contrast_recovery_pct))
    define("numPrimaryRmse", fixed(ad.rmse, 2))
    define("numPrimaryDataFinal", sig(ad.data_final, 3))
    m = table(joinpath(DATA, "primary_maps.csv"))
    window = m.in_window .== 1
    inside = window .& (m.eps_true .!= m.eps_host)
    rows = sort(unique(m.j[inside]))
    mean_row(j) = mean(m.eps_ad[inside .& (m.j .== j)])
    define("numPrimaryTopRow", fixed(mean_row(first(rows)), 1))
    define("numPrimaryBottomRow", fixed(mean_row(last(rows)), 1))
    # Share of the squared error in the cells whose centres lie within three
    # cells of the circle that bounds the target.
    ci, cj, radius = mean(m.i[inside]), mean(m.j[inside]), sqrt(count(inside) / π)
    near = window .& (abs.(hypot.(m.i .- ci, m.j .- cj) .- radius) .<= 3)
    square = abs2.(m.eps_ad .- m.eps_true)
    define("numEdgeShare", pct(100 * sum(square[near]) / sum(square[window])))
    host_rmse[] = sqrt(mean(abs2, (m.eps_host .- m.eps_true)[window]))
    define("numHostRmse", fixed(host_rmse[], 2))
    abs(ad.rmse - sqrt(mean(square[window]))) < 1e-9 || error("summary and maps of the primary inversion disagree")
    inversion_row("primary", "Primary problem", ad.parameters, ad.iterations, ad.data_reduction_pct,
                  pct(ad.contrast_recovery_pct), host_rmse[], ad.rmse)
end

"Trace of an inversion scored after every iteration (scripts/exp_convergence.jl)."
function convergence(label)
    path = joinpath(DATA, "$(label)_convergence.csv")
    note = comment(path)
    number(key) = parse(Int, match(Regex(key * "=(\\d+)"), note)[1])
    return (; t=table(path), iterations=number("iterations completed"), parameters=number("parameters"),
              gradient=match(r"gradient=(\w+)", note)[1])
end
reduction(t, k=lastindex(t.data)) = 100 * (1 - t.data[k] / first(t.data))
from("numLambdaLowRecovery", "numLambdaLowRmse", "numLambdaHighRecovery", "numLambdaZeroRecovery",
     "numLambdaZeroBestRmse", "numLambdaZeroBestIter") do
    low, high, zero = convergence("primary_lambda0.1"), convergence("primary_lambda10.0"), convergence("primary_lambda0.0")
    all(c -> c.gradient == "checkpointed", (low, high, zero)) || error("the penalty sweep must use the AD gradient")
    define("numLambdaLowRecovery", pct(last(low.t.target_recovery_pct))); define("numLambdaLowRmse", fixed(last(low.t.rmse), 2))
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
from("numTwoTargetPipeRecovery", "numTwoTargetVoidRecovery", "numVoidSignalShare") do
    c = convergence("two_targets")
    c.gradient == "checkpointed" || error("the two-target inversion must use the AD gradient")
    pipe, void = pct(last(c.t.pipe_recovery_pct)), pct(last(c.t.void_recovery_pct))
    define("numTwoTargetPipeRecovery", pipe); define("numTwoTargetVoidRecovery", void)
    define("numTwoTargetIterations", count_text(c.iterations)); define("numTwoTargetRmse", fixed(last(c.t.rmse), 2))
    s = table(joinpath(DATA, "two_targets_signal.csv"))
    define("numVoidSignalShare", sig(100 * row(s, :target, "void").data_misfit / row(s, :target, "pipe").data_misfit, 2))
    inversion_row("two_targets", "Two targets", c.parameters, c.iterations, reduction(c.t), pipe * " and " * void,
                  first(c.t.rmse), last(c.t.rmse))
end
from("numWindowIterations", "numWindowRecovery", "numWindowRmse", "numWindowHostRmse", "numWindowLongIterations",
     "numWindowLongRecovery", "numWindowLongRmse") do
    c = convergence("window")
    c.gradient == "checkpointed" || error("the window inversion must use the AD gradient")
    define("numWindowIterations", count_text(c.iterations)); define("numWindowRecovery", pct(last(c.t.target_recovery_pct)))
    define("numWindowRmse", fixed(last(c.t.rmse), 2)); define("numWindowHostRmse", fixed(first(c.t.rmse), 2))
    inversion_row("window", "Larger window", c.parameters, c.iterations, reduction(c.t),
                  pct(last(c.t.target_recovery_pct)), first(c.t.rmse), last(c.t.rmse))
    long = convergence("window_1500")
    define("numWindowLongIterations", count_text(long.iterations))
    define("numWindowLongRecovery", pct(last(long.t.target_recovery_pct))); define("numWindowLongRmse", fixed(last(long.t.rmse), 2))
    # The continued run must follow the reported one over the iterations that they share.
    k = min(length(c.t.rmse), length(long.t.rmse))
    define("numWindowPathDifference", power(max(abs(c.t.rmse[k] - long.t.rmse[k]), 1e-16)))
end
from("numTwoPoleReduction", "numTwoPoleRecovery", "numOnePoleReduction", "numOnePoleRecovery") do
    case(name) = (only_row(table(joinpath(DATA, "twopole_$(name).csv"))), table(joinpath(DATA, "twopole_$(name)_maps.csv")))
    (two, two_maps), (one, one_maps) = case("two_pole"), case("one_pole")
    define("numTwoPoleReduction", fixed(two.data_reduction_pct, 1)); define("numTwoPoleRecovery", pct(two.contrast_recovery_pct))
    define("numOnePoleReduction", pct(one.data_reduction_pct)); define("numOnePoleRecovery", pct(one.contrast_recovery_pct))
    inversion_row("two_pole", "Two-pole medium", length(two_maps.i), two.iterations, two.data_reduction_pct,
                  pct(two.contrast_recovery_pct), window_rmse(two_maps, :eps_host), two.rmse)
    inversion_row("one_pole", "Two-pole data, one-pole model", length(one_maps.i), one.iterations, one.data_reduction_pct,
                  pct(one.contrast_recovery_pct), window_rmse(one_maps, :eps_host), one.rmse)
end

# ---------------------------------------------------------------- noise
"Means over the noise realizations of each level, in the order of decreasing signal-to-noise ratio."
function noise_levels()
    folder = joinpath(DATA, "noise_runs")
    runs = [only_row(table(joinpath(folder, f))) for f in readdir(folder) if endswith(f, ".csv")]
    return map(sort(unique(r.snr_db for r in runs); rev=true)) do db
        level = filter(r -> r.snr_db == db, runs)
        average(key) = mean(getproperty(r, key) for r in level)
        (; db=round(Int, db), seeds=length(level), recovery=average(:contrast_recovery_pct), rmse=average(:rmse),
           reduction=average(:data_reduction_pct), iterations=average(:iterations), scattered_db=average(:scattered_snr_db),
           floor_ratios=[r.data_final_over_noise_floor for r in level], gradients=unique(r.gradient for r in level))
    end
end
from("numNoiseSeeds", "numNoiseFloorPct", "numNoiseQuietRecovery", "numNoiseQuietRmseLow", "numNoiseQuietRmseHigh") do
    levels = noise_levels()
    allequal(l.seeds for l in levels) || error("the noise levels have different numbers of realizations")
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
    define("numNoiseQuietRmseLow", fixed(minimum(l.rmse for l in quiet), 2))
    define("numNoiseQuietRmseHigh", fixed(maximum(l.rmse for l in quiet), 2))
    words = Dict(60 => "Sixty", 50 => "Fifty", 40 => "Forty", 30 => "Thirty", 20 => "Twenty", 10 => "Ten")
    for l in levels
        name = "numNoise" * words[l.db]
        define(name * "Recovery", pct(l.recovery)); define(name * "Rmse", fixed(l.rmse, 2))
        define(name * "Scattered", pct(l.scattered_db)); define(name * "ScatteredAbs", pct(abs(l.scattered_db)))
        l.db in (30, 20, 10) && inversion_row("noise_$(l.db)", "Primary problem, SNR $(l.db)~dB", 2091, l.iterations,
                                               l.reduction, pct(l.recovery), host_rmse[], l.rmse)
    end
end

# ---------------------------------------------------------------- host model
from("numWrongHostMisfitRatio", "numWrongHostReduction", "numWrongHostPeak", "numWrongHostRmse", "numHoldoutFactor",
     "numUpperLayerError", "numLowerEpsEstimate", "numEstInterfaceCm", "numEstHostReduction", "numEstHostRmse") do
    t = table(joinpath(DATA, "background_summary.csv"))
    wrong, est = row(t, :case, "wrong_host"), row(t, :case, "estimated_host")
    define("numWrongHostMisfitRatio", sig(wrong.data_initial / first(table(joinpath(DATA, "primary_history.csv")).data), 2))
    define("numWrongHostReduction", pct(wrong.data_reduction_pct))
    define("numWrongHostPeak", fixed(wrong.target_extreme, 1)); define("numWrongHostRmse", fixed(wrong.rmse, 2))
    define("numHoldoutFactor", sig(wrong.host_holdout_loss / est.host_holdout_loss, 2))
    worst = 100 * maximum(abs, (est.eps_upper / 4 - 1, est.strength_scale - 1, est.tau_scale - 1, est.sigma_scale - 1))
    define("numUpperLayerError", sig(worst, 1))
    define("numLowerEpsEstimate", fixed(est.eps_lower, 2))
    # How far the estimated interface lies above the true one, read from the "true host" note of the table.
    truth = match(r"true host \(([\d.]+), ([\d.]+), ([\d.]+) m", comment(joinpath(DATA, "background_summary.csv")))
    isnothing(truth) && error("background_summary.csv states no true host")
    define("numEstInterfaceCm", fixed(100 * (parse(Float64, truth[3]) - est.interface_depth_m), 1))
    define("numEstHostReduction", fixed(est.data_reduction_pct, 1)); define("numEstHostRmse", fixed(est.rmse, 2))
    for (key, name, r) in (("wrong_host", "Wrong host model", wrong), ("estimated_host", "Estimated host model", est))
        maps = table(joinpath(DATA, "background_$(key)_maps.csv"))
        inversion_row(key, name, length(maps.i), r.iterations, r.data_reduction_pct, pct(r.contrast_recovery_pct),
                      window_rmse(maps, :eps_start), r.rmse)
    end
end
from("numNoPoleMisfitLow", "numNoPoleMisfitHigh", "numNoPoleReductionMax") do
    cases = [only_row(table(joinpath(DATA, "physics_$(m).csv"))) for m in ("eps_inf", "eps_static", "effective")]
    reference = first(table(joinpath(DATA, "primary_history.csv")).data)
    ratios = [c.data_initial / reference for c in cases]
    define("numNoPoleMisfitLow", sig(minimum(ratios), 2)); define("numNoPoleMisfitHigh", sig(maximum(ratios), 2))
    define("numNoPoleReductionMax", pct(maximum(c.data_reduction_pct for c in cases)))
    define("numNoPoleRecoveryMax", pct(maximum(c.contrast_recovery_pct for c in cases)))
    define("numNoPoleEpsInfRecovery", signed(cases[1].contrast_recovery_pct))
    define("numNoPoleStaticRecovery", pct(cases[2].contrast_recovery_pct))
    define("numNoPoleEffectiveRecovery", pct(cases[3].contrast_recovery_pct))
    # Lowest value on the vertical profile of the effective-medium image below the target.
    profile = table(joinpath(DATA, "physics_effective_profile.csv"))
    below = profile.depth_m .> 0.455
    define("numNoPoleEffectiveBelow", fixed(minimum(profile.eps_est[below]), 1))
end

# ---------------------------------------------------------------- conductivity
from("numJointContrastLong", "numJointUnscaled", "numJointTruePoleLong", "numJointIterations") do
    joint(name) = only_row(table(joinpath(DATA, "joint_runs", "joint_$(name).csv")))
    main, true_pole = joint("scaled_lambda0"), joint("true_poles_lambda0")
    define("numJointContrastLong", signed(1e3 * main.est_sigma_contrast))
    define("numJointTruePoleLong", signed(1e3 * true_pole.est_sigma_contrast))
    define("numJointIterations", count_text(main.iterations)); define("numJointTruePoleIterations", count_text(true_pole.iterations))
    define("numJointUnscaled", signed(1e3 * joint("unscaled").est_sigma_contrast))
    scaled = [1e3 * joint(n).est_sigma_contrast for n in ("scaled_lambda0", "scaled_lambda1e2", "scaled", "scaled_lambda1e6")]
    all(>(0), scaled) || error("the conductivity contrast is not positive for every penalty weight: $scaled")
    define("numJointScaledLow", signed(minimum(scaled), 2)); define("numJointScaledHigh", signed(maximum(scaled), 2))
end
from("numSensEps", "numSensStrength", "numSensTau", "numSensSigma", "numSensSigmaPct", "numSensPole", "numResidualOverSigma") do
    t = table(joinpath(DATA, "sensitivity.csv"))
    misfit(name) = row(t, :replaced, name).data_misfit
    define("numSensEps", sig(misfit("eps_inf"), 3)); define("numSensStrength", sig(misfit("strength"), 3))
    define("numSensTau", sig(misfit("tau"), 3)); define("numSensSigma", sig(misfit("sigma"), 3))
    define("numSensSigmaPct", sig(100 * row(t, :replaced, "sigma").fraction_of_host_misfit, 1))
    define("numSensPole", sig(misfit("strength_and_tau"), 3))
    define("numResidualOverSigma", sig(primary_final[] / misfit("sigma"), 2))
end
from("numSignChangeOne", "numSignChangeTwo", "numSweepFullOne", "numSweepFullTwo") do
    function crossing(t)
        k = findfirst(>(0), t.fit_sigma_contrast)
        a, b = t.fit_sigma_contrast[k-1], t.fit_sigma_contrast[k]
        return 100 * (t.fraction[k-1] + (t.fraction[k] - t.fraction[k-1]) * (-a) / (b - a))
    end
    one, two = table(joinpath(DATA, "crosstalk_single_band.csv")), table(joinpath(DATA, "crosstalk_dual_band.csv"))
    define("numSignChangeOne", pct(crossing(one))); define("numSignChangeTwo", pct(crossing(two)))
    define("numSweepFullOne", signed(1e3 * last(one.fit_sigma_contrast), 2))
    define("numSweepFullTwo", signed(1e3 * last(two.fit_sigma_contrast), 2))
end
from("numObjectSigmaContrast", "numObjectEps", "numObjectStrength", "numObjectTau", "numObjectHeldout", "numObjectHeldoutLow",
     "numObjectHeldoutHigh", "numObjectSigmaContrastNoise") do
    metric(case) = only_row(table(joinpath(DATA, "dispersive_joint", "primary_$(case)_metrics.csv")))
    m = metric("four_material")
    define("numObjectSigmaContrast", "\$" * fixed(1e3 * m.est_sigma_contrast_Spm, 2) * "\$")
    # The material values that the fit returns: the object is uniform inside its fitted outline.
    model = table(joinpath(DATA, "dispersive_joint", "primary_four_material_model.csv"))
    fitted = model.estimated_support .== "true"
    value(key) = (v = unique(getproperty(model, key)[fitted]); length(v) == 1 ? only(v) : error("the fitted object is not uniform in $key"))
    define("numObjectEps", fixed(value(:eps), 1)); define("numObjectStrength", fixed(value(:deps), 1))
    define("numObjectTau", fixed(1e9 * value(:tau_s), 2)); define("numObjectHeldout", sig(100 * m.heldout_clean_relative, 1))
    # The held-out error of each band: the lowest and the highest of the three.
    bands = (m.heldout_low_relative, m.heldout_nominal_relative, m.heldout_high_relative)
    define("numObjectHeldoutLow", sig(100 * minimum(bands), 1)); define("numObjectHeldoutHigh", sig(100 * maximum(bands), 1))
    define("numObjectSigmaContrastNoise", "\$" * fixed(1e3 * metric("four_material_noise").est_sigma_contrast_Spm, 2) * "\$")
end

# ---------------------------------------------------------------- cost of the 2D gradient
# Every benchmark process times the forward solve and the hand adjoint of its
# own problem; the ratios of a row use those references (examples/peak_memory.jl).
ns_per_cell_step(r) = 1e9 * r.median_seconds / (r.nx * r.ny * r.nt)
from("numAdCkptOverForward", "numHandOverForward", "numAdOverHand", "numAbstractRatio", "numGradAgreement", "numBenchReps",
     "numCellOneOverForward", "numCellCkptOverForward", "numLoopRatio", "numRegionRecord", "numCellRecord", "numCellArrays",
     "numCollectorShare", "numCostRowsTwoD", "numPrimaryForwardNs", "numPrimaryAdNs", "numPrimaryStateMB",
     "numUsualTimeRatio", "numUsualMemoryRatio", "numCellSweepGB", "numForwardAllocMB") do
    t = table(joinpath(BENCH, "loops_primary.csv"))
    function pick(loops, mode; single=false)
        k = only(findall(i -> t.loops[i] == loops && t.mode[i] == mode &&
                              (mode != "ad" || (t.block_size[i] == t.nt[i]) == single), eachindex(t.mode)))
        return at(t, k)
    end
    forward, cell_forward, hand = pick("regions", "forward"), pick("cell_tests", "forward"), pick("regions", "hand")
    blocks, sweep = pick("regions", "ad"), pick("regions", "ad"; single=true)
    cell_blocks, cell_sweep = pick("cell_tests", "ad"), pick("cell_tests", "ad"; single=true)
    define("numBenchReps", count_text(blocks.repetitions))
    define("numAdCkptOverForward", sig(blocks.time_over_own_forward, 2)); define("numHandOverForward", sig(hand.time_over_own_forward, 2))
    define("numAdOverHand", sig(blocks.time_over_hand_adjoint, 2)); define("numAbstractRatio", sig(blocks.time_over_hand_adjoint, 1))
    define("numCellOneOverForward", sig(cell_sweep.time_over_own_forward, 2))
    define("numCellCkptOverForward", sig(cell_blocks.time_over_own_forward, 2))
    define("numLoopRatio", sig(cell_sweep.median_seconds / sweep.median_seconds, 2))
    define("numGradAgreement", power(maximum(r.gradient_relative_l2 for r in (blocks, sweep, cell_blocks, cell_sweep))))
    values_per_cell_step(r) = r.peak_memory_rise_bytes / (8 * r.nt * r.nx * r.ny)
    define("numRegionRecord", sig(values_per_cell_step(sweep), 2)); define("numCellRecord", sig(values_per_cell_step(cell_sweep), 2))
    define("numCellArrays", count_text(cell_sweep.large_arrays_per_step))
    define("numCollectorShare", pct(100 * cell_sweep.collector_seconds / cell_sweep.median_seconds))
    define("numPrimaryForwardNs", sig(ns_per_cell_step(forward), 2)); define("numPrimaryAdNs", sig(ns_per_cell_step(blocks), 2))
    define("numPrimaryStateMB", megabytes(blocks.state_bytes))
    # The usual setup (cell-test loops, one reverse sweep) against region loops with blocks.
    define("numUsualTimeRatio", sig(cell_sweep.median_seconds / blocks.median_seconds, 2))
    define("numUsualMemoryRatio", sig(cell_sweep.peak_memory_rise_bytes / blocks.peak_memory_rise_bytes, 2))
    define("numCellSweepGB", gigabytes(cell_sweep.peak_memory_rise_bytes))
    # The caption of the table says that the forward solve allocates this much
    # without raising the resident memory, which holds when the rise is zero.
    iszero(forward.peak_memory_rise_bytes) || error("the forward solve raised the resident memory; revise the caption of the cost table")
    define("numForwardAllocMB", megabytes(forward.julia_allocated_bytes))
    # A forward solve is one forward solve by definition.
    line(name, r; solves=sig(r.time_over_own_forward, 2)) =
        "$name & $(sig(r.median_seconds, 3)) & $solves & $(megabytes(r.peak_memory_rise_bytes)) \\\\"
    define("numCostRowsTwoD", join([
        line("Forward solve, region loops", forward; solves="1"),
        line("Hand adjoint", hand),
        line("AD, region loops, block checkpointing", blocks),
        line("AD, region loops, single sweep", sweep),
        line("Forward solve, cell-test loops", cell_forward; solves="1"),
        line("AD, cell-test loops, block checkpointing", cell_blocks),
        line("AD, cell-test loops, single sweep", cell_sweep)], "\n    "))
end
# The primary problem on cells of a quarter of the size, whose arrays exceed the caches.
from("numFineGrid", "numFineSteps", "numFineAdOverForward", "numFineHandOverForward", "numFineAdOverHand",
     "numFineForwardNs", "numFineAdNs", "numFineStateMB", "numFineAdMinutes") do
    t = table(joinpath(BENCH, "loops_fine.csv"))
    pick(mode) = at(t, only(findall(i -> t.loops[i] == "regions" && t.mode[i] == mode, eachindex(t.mode))))
    forward, hand, ad = pick("forward"), pick("hand"), pick("ad")
    define("numFineGrid", "\$$(round(Int, ad.nx))\\times$(round(Int, ad.ny))\$"); define("numFineSteps", count_text(ad.nt))
    define("numFineAdOverForward", sig(ad.time_over_own_forward, 2)); define("numFineHandOverForward", sig(hand.time_over_own_forward, 2))
    define("numFineAdOverHand", sig(ad.time_over_hand_adjoint, 2))
    define("numFineForwardNs", sig(ns_per_cell_step(forward), 2)); define("numFineAdNs", sig(ns_per_cell_step(ad), 2))
    define("numFineStateMB", sig(ad.state_bytes / 1e6, 2)); define("numFineAdMinutes", sig(ad.median_seconds / 60, 2))
end
# Caches of the benchmark processor (GetLogicalProcessorInformation): every
# performance core, logical processor 19 among them, has a private 3 MB
# second-level cache, and the 30 MB third-level cache is shared by all cores
# (Win32_Processor.L3CacheSize = 30720 KB).
define("numLtwoMB", "3"); define("numCacheMB", "30")
# Cost per cell and step of the primary problem with cells divided k x k
# (examples/benchmark_cache.jl). The working set counts the arrays that one 2D
# forward step reads: the fields Ez, Hx, Hy and Pz and the coefficients ca,
# cb, cp, c1 and c2 of every cell (src/fdtd.jl, _debye_cell!).
from("numPrimaryWorkingMB", "numCacheWorkingTwoMB", "numCacheWorkingThreeMB", "numFineWorkingMB",
     "numCacheForwardNsOne", "numCacheForwardNsTwo", "numCacheForwardNsThree", "numCacheForwardNsFour",
     "numCacheAdNsOne", "numCacheAdNsTwo", "numCacheAdNsThree", "numCacheAdNsFour") do
    t = table(joinpath(BENCH, "cache_primary.csv"))
    pick(k, mode) = at(t, only(findall(i -> t.k[i] == k && t.mode[i] == mode, eachindex(t.k))))
    for (k, word) in enumerate(("One", "Two", "Three", "Four"))
        define("numCacheForwardNs" * word, sig(pick(k, "forward").ns_per_cell_step, 2))
        define("numCacheAdNs" * word, sig(pick(k, "ad").ns_per_cell_step, 2))
    end
    megabytes_k(k) = megabytes(pick(k, "forward").working_set_bytes)
    define("numPrimaryWorkingMB", megabytes_k(1)); define("numCacheWorkingTwoMB", megabytes_k(2))
    define("numCacheWorkingThreeMB", megabytes_k(3)); define("numFineWorkingMB", megabytes_k(4))
end
from("numFdAgreement", "numHostMemoryGB") do
    t = table(joinpath(BENCH, "gradients_primary.csv"))
    errors = [t.directional_relative_error[k] for k in eachindex(t.method) if t.method[k] in ("hand", "checkpoint")]
    define("numFdAgreement", power(maximum(abs, errors)))
    # The memory of the workstation, in the 1e9-byte units of every other size in the text.
    allequal(t.host_physical_bytes) || error("the gradient rows come from different machines")
    define("numHostMemoryGB", sig(first(t.host_physical_bytes) / 1e9, 2))
end
from("numSingleSweepGB", "numBlockSize", "numRestartStates", "numStateMB", "numBlockMB", "numRecordStatesTwoD",
     "numBlockBest", "numBlockBestMB", "numBlockShortest", "numBlockShortLow", "numBlockShortHigh", "numSingleSweepOverForward",
     "numBlockUsualOverForward", "numBlockRecordMB") do
    t = table(joinpath(BENCH, "blocks_primary.csv"))
    ad = [at(t, k) for k in findall(==("ad"), t.mode)]
    sweep = only(filter(r -> r.block_size == r.nt, ad))
    # The default block length of the package, round(sqrt(nt/1.8)) (checkpoint.jl).
    usual = only(filter(r -> r.block_size == round(Int, sqrt(r.nt / 1.8)), ad))
    best = ad[argmin([r.peak_memory_rise_bytes for r in ad])]
    # Every block length up to the usual one.
    short = filter(r -> r.block_size <= usual.block_size, ad)
    define("numSingleSweepGB", gigabytes(sweep.peak_memory_rise_bytes)); define("numBlockSize", count_text(usual.block_size))
    define("numRestartStates", count_text(usual.restart_states)); define("numStateMB", megabytes(usual.state_bytes))
    define("numBlockMB", megabytes(usual.peak_memory_rise_bytes))
    define("numRecordStatesTwoD", sig(sweep.peak_memory_rise_bytes / (sweep.nt * sweep.state_bytes), 2))
    define("numBlockBest", count_text(best.block_size)); define("numBlockBestMB", megabytes(best.peak_memory_rise_bytes))
    define("numBlockShortest", count_text(minimum(r.block_size for r in short)))
    define("numBlockShortLow", sig(minimum(r.time_over_own_forward for r in short), 2))
    define("numBlockShortHigh", sig(maximum(r.time_over_own_forward for r in short), 2))
    define("numSingleSweepOverForward", sig(sweep.time_over_own_forward, 2)); define("numBlockUsualOverForward", sig(usual.time_over_own_forward, 2))
    # The record of one block of the usual length: record per step (single sweep) times the block length.
    define("numBlockRecordMB", sig(sweep.peak_memory_rise_bytes / sweep.nt * usual.block_size / 1e6, 2))
end

# ---------------------------------------------------------------- cost of the 3D gradient
"Bytes of the reverse-sweep record per time step: slope of the memory beyond the stored states against the block length."
function record_per_step(rows)
    x = [r.block_size for r in rows]
    y = [r.peak_memory_rise_bytes - r.restart_bytes for r in rows]
    return sum((x .- mean(x)) .* (y .- mean(y))) / sum(abs2, x .- mean(x))
end
ad3d() = table(joinpath(BENCH, "ad3d.csv"))
"Rows of one scale of the 3D benchmark, by method."
function ad3d_rows(t, scale)
    keep = findall(==(scale), t.scale)
    return Dict(t.method[k] => at(t, k) for k in keep)
end
from("numThreeDAdOverForward", "numThreeDOneLevelOverForward", "numThreeDHandOverForward", "numThreeDAdOverHand",
     "numThreeDAgreement", "numPoleGradientExtra", "numPoleGradientAgreement", "numRecordStates", "numThreeDSingleSweep",
     "numThreeDOneLevelGB", "numThreeDTwoLevelGB", "numThreeDBlocks", "numThreeDBlockBest", "numThreeDBlock", "numThreeDSegment",
     "numThreeDForwardNs", "numThreeDAdNs", "numThreeDStateMB", "numThreeDReps", "numThreeDOneLevelBlock", "numCostRowsThreeD", "numConcurrentForward", "numConcurrentHand",
     "numConcurrentAd") do
    t = ad3d()
    c, sweep = ad3d_rows(t, "cylinder"), ad3d_rows(t, "cylinder_blocks")
    forward, hand, one, two = c["forward"], c["hand_adjoint"], c["checkpointed"], c["two_level"]
    ns(r) = 1e9 * r.median_seconds / (r.nx * r.ny * r.nz * r.nt)
    define("numThreeDAdOverForward", sig(two.median_seconds / two.own_forward_seconds, 2))
    define("numThreeDOneLevelOverForward", sig(one.median_seconds / one.own_forward_seconds, 2))
    define("numThreeDHandOverForward", sig(hand.median_seconds / hand.own_forward_seconds, 2))
    define("numThreeDAdOverHand", sig(two.median_seconds / two.hand_adjoint_seconds, 2))
    define("numThreeDAgreement", power(max(two.eps_gradient_relative_l2, two.sigma_gradient_relative_l2, 1e-16)))
    poles = c["two_level_poles"]
    define("numPoleGradientExtra", pct(100 * (poles.median_seconds / two.median_seconds - 1)))
    define("numPoleGradientAgreement", power(max(poles.strength_gradient_relative_l2, poles.relaxation_gradient_relative_l2, 1e-16)))
    levels = [r for (m, r) in sweep if startswith(m, "block_")]
    push!(levels, one)
    record = record_per_step(levels)
    best = levels[argmin([r.peak_memory_rise_bytes for r in levels])]
    define("numRecordStates", sig(record / two.state_bytes, 2)); define("numThreeDStateMB", sig(two.state_bytes / 1e6, 2))
    define("numThreeDSingleSweep", gigabytes(record * two.nt)); define("numThreeDBlocks", gigabytes(best.peak_memory_rise_bytes))
    define("numThreeDBlockBest", count_text(best.block_size))
    define("numThreeDOneLevelGB", gigabytes(one.peak_memory_rise_bytes)); define("numThreeDTwoLevelGB", gigabytes(two.peak_memory_rise_bytes))
    define("numThreeDBlock", count_text(two.block_size)); define("numThreeDSegment", count_text(two.segment_size))
    define("numThreeDOneLevelBlock", count_text(one.block_size))
    define("numThreeDReps", count_text(two.repeats))
    define("numThreeDForwardNs", sig(ns(forward), 2)); define("numThreeDAdNs", sig(ns(two), 2))
    grid = "\$100\\times80\\times64\$"
    over(r) = sig(r.median_seconds / r.own_forward_seconds, 2)
    line(name, r; solves=over(r)) = "$grid & $name & $(sig(r.median_seconds, 3)) & $solves & $(gigabytes(r.peak_memory_rise_bytes)) \\\\"
    define("numCostRowsThreeD", join([
        line("Forward solve", forward; solves="1"),
        line("Hand adjoint", hand),
        line("AD, one level, blocks of $(count_text(one.block_size))", one),
        line("AD, two levels, $(count_text(two.block_size)) in $(count_text(two.segment_size))", two),
        line("AD, two levels, four properties", poles),
        "$grid & AD, single sweep & -- & -- & \\textit{$(gigabytes(record * two.nt))} \\\\"], "\n    "))
    together(method) = sig(c[method * "_x5"].median_seconds / c[method].median_seconds, 2)
    define("numConcurrentForward", together("forward")); define("numConcurrentHand", together("hand_adjoint"))
    define("numConcurrentAd", together("two_level"))
end
# The primary problem extruded to 3D. The record of one step is measured on a
# short record (scale extruded_short); the one-level and single-sweep memories
# are that record times the number of steps they would hold.
from("numRefSteps", "numRefSingleSweep", "numRefBlocks", "numRefSegment", "numRefBlock", "numRefTwoLevel", "numRefAdMinutes",
     "numRefHandMinutes", "numRefHand", "numRefWindowCells", "numRefRecordStates", "numRefAdOverHand", "numCostRowsExtruded") do
    t = ad3d()
    e = ad3d_rows(t, "extruded")
    forward, hand, two = e["forward"], e["hand_adjoint"], e["two_level"]
    record = record_per_step(collect(values(ad3d_rows(t, "extruded_short"))))
    state, nt = two.state_bytes, round(Int, two.nt)
    # The solver stores cld(nt, b) - 1 states (the first state is zero) and the record of one block.
    one_level = minimum((cld(nt, b) - 1) * state + b * record for b in 1:nt)
    define("numRefSteps", count_text(nt)); define("numRefWindowCells", count_text(two.mask_voxels))
    define("numRefRecordStates", sig(record / state, 2))
    define("numRefSingleSweep", sig(record * nt / 1e12, 2)); define("numRefBlocks", gigabytes(one_level))
    define("numRefSegment", count_text(two.segment_size)); define("numRefBlock", count_text(two.block_size))
    define("numRefTwoLevel", gigabytes(two.peak_memory_rise_bytes)); define("numRefHand", gigabytes(hand.peak_memory_rise_bytes))
    define("numRefAdMinutes", sig(two.median_seconds / 60, 2)); define("numRefHandMinutes", sig(hand.median_seconds / 60, 2))
    define("numRefAdOverHand", sig(two.median_seconds / two.hand_adjoint_seconds, 2))
    grid = "\$200\\times170\\times170\$"
    over(r) = sig(r.median_seconds / r.own_forward_seconds, 2)
    line(name, r; solves=over(r)) = "$grid & $name & $(count_text(r.median_seconds)) & $solves & $(gigabytes(r.peak_memory_rise_bytes)) \\\\"
    define("numCostRowsExtruded", join([
        line("Forward solve", forward; solves="1"),
        line("Hand adjoint", hand),
        line("AD, two levels, $(count_text(two.block_size)) in $(count_text(two.segment_size))", two),
        "$grid & AD, one level & -- & -- & \\textit{$(gigabytes(one_level))} \\\\",
        "$grid & AD, single sweep & -- & -- & \\textit{$(count_text(record * nt / 1e9))} \\\\"], "\n    "))
end
# Halo exchange and disk traffic of the extruded grid (examples/estimate_3d_resources.jl):
# one pole, one active shot, one level of blocks of ceil(sqrt(nt)) steps, eight subdomains.
from("numRefHalo", "numRefRestartIO") do
    t = table(joinpath(PACKAGE_RESULTS, "resources_3d.csv"))
    pick(metric) = only(t.estimate[findall(k -> t.metric[k] == metric && t.poles[k] == 1 && t.active_shots[k] == 1 &&
                                              t.segment_size[k] == t.nt[k], eachindex(t.metric))])
    define("numRefHalo", sig(pick("halo_sent_bytes_per_step_per_shot") / 1e6, 2))
    define("numRefRestartIO", sig(pick("survey_disk_checkpoint_io_bytes") / first(t.shots) / 1e9, 2))
end

# Range of the measured ratio of the AD gradient to the hand adjoint over the
# 2D primary and fine grids and the 3D cylinder and extruded grids.
from("numRatioLow", "numRatioHigh", "numAdForwardLow", "numAdForwardHigh") do
    two = table(joinpath(BENCH, "loops_primary.csv")); fine = table(joinpath(BENCH, "loops_fine.csv")); t = ad3d()
    blocks(u) = at(u, only(findall(i -> u.loops[i] == "regions" && u.mode[i] == "ad" && u.block_size[i] != u.nt[i], eachindex(u.mode))))
    three(scale) = (r = ad3d_rows(t, scale)["two_level"]; r.median_seconds / r.hand_adjoint_seconds)
    ratios = [blocks(two).time_over_hand_adjoint, blocks(fine).time_over_hand_adjoint, three("cylinder"), three("extruded")]
    define("numRatioLow", sig(minimum(ratios), 2)); define("numRatioHigh", sig(maximum(ratios), 2))
    # The same four AD gradients in forward solves of their own grid.
    solves(scale) = (r = ad3d_rows(t, scale)["two_level"]; r.median_seconds / r.own_forward_seconds)
    forwards = [blocks(two).time_over_own_forward, blocks(fine).time_over_own_forward, solves("cylinder"), solves("extruded")]
    define("numAdForwardLow", sig(minimum(forwards), 2)); define("numAdForwardHigh", sig(maximum(forwards), 2))
end

# ---------------------------------------------------------------- 3D solver and inversion
from("numCavityPhase", "numCavityDecay") do
    t = table(joinpath(PACKAGE_RESULTS, "physics3d_cavity.csv"))
    finest = t.refinement .== maximum(t.refinement)
    decay = [something(tryparse(Float64, string(x)), NaN) for x in t.decay_rel_error[finest]]
    define("numCavityPhase", sig(100 * maximum(t.phase_rel_error[finest]), 1))
    define("numCavityDecay", sig(100 * maximum(filter(!isnan, decay)), 1))
end
from("numGprmaxOhmic", "numGprmaxDebye") do
    t = table(joinpath(PACKAGE_RESULTS, "gprmax3d_performance.csv"))
    # The agreement of GPRADFWI with gprMax in double precision (the solver column names the code).
    double = (t.precision_bits .== 64) .& (t.solver .== "GPRADFWI")
    worst(pattern) = maximum(t.worst_resolved_channel_relative_l2[double .& occursin.(pattern, t.case)])
    define("numGprmaxOhmic", power(worst(r"ohmic"i))); define("numGprmaxDebye", power(worst(r"debye"i)))
end
"Summary row and model table of one 3D inversion (scripts/exp_3d.jl)."
inversion3d(label) = (only_row(table(joinpath(DATA, "inversion3d_$(label)_summary.csv"))),
                      table(joinpath(DATA, "inversion3d_$(label)_model.csv")))
from("numThreeDSamples", "numThreeDUnknowns", "numThreeDReduction", "numThreeDRecovery", "numThreeDRmse", "numThreeDHostRmse",
     "numThreeDIterations", "numThreeDGpuMinutes", "numThreeDOtherRmseLow", "numThreeDOtherRmseHigh") do
    s, model = inversion3d("cuda_lambda0.001")
    define("numThreeDSamples", count_text(s.shots * s.traces_per_shot * s.steps)); define("numThreeDUnknowns", count_text(s.parameters))
    define("numThreeDReduction", fixed(s.data_reduction_pct, 1)); define("numThreeDRecovery", pct(s.contrast_recovery_pct))
    define("numThreeDRmse", fixed(s.rmse, 2)); define("numThreeDPeak", fixed(s.target_extreme, 1))
    define("numThreeDIterations", count_text(s.iterations)); define("numThreeDGpuMinutes", sig(s.wall_seconds / 60, 2))
    start = sqrt(mean(abs2, model.eps_host .- model.eps_true))
    define("numThreeDHostRmse", fixed(start, 2))
    # The weight 1e-3 was fixed before these runs; the other weights show how
    # much the image depends on it. None of them is chosen by its error.
    others = [first(inversion3d("cuda_lambda$(weight)")) for weight in ("0.0", "0.0002", "0.003")]
    define("numThreeDOtherRmseLow", fixed(minimum(o.rmse for o in others), 2))
    define("numThreeDOtherRmseHigh", fixed(maximum(o.rmse for o in others), 2))
    define("numThreeDOtherRecoveryLow", pct(minimum(o.contrast_recovery_pct for o in others)))
    define("numThreeDOtherRecoveryHigh", pct(maximum(o.contrast_recovery_pct for o in others)))
    inversion_row("cylinder", "3D cylinder", s.parameters, s.iterations, s.data_reduction_pct,
                  pct(s.contrast_recovery_pct), start, s.rmse)
end
from("numThreeDAdIterations", "numThreeDAdHours", "numThreeDAdGpuMinutes", "numThreeDModelDifference") do
    (a, a_model), (g, g_model) = inversion3d("ad_lambda0.001_50"), inversion3d("cuda_lambda0.001_50")
    a.iterations == g.iterations || error("the two 3D runs stopped at different iterations")
    define("numThreeDAdIterations", count_text(a.iterations)); define("numThreeDAdHours", sig(a.wall_seconds / 3600, 2))
    define("numThreeDAdGpuMinutes", sig(g.wall_seconds / 60, 2))
    define("numThreeDModelDifference", power(max(maximum(abs, a_model.eps_est .- g_model.eps_est), 1e-16)))
    define("numThreeDAdRmse", fixed(a.rmse, 2)); define("numThreeDAdRecovery", pct(a.contrast_recovery_pct))
end

# ---------------------------------------------------------------- inversion table
from("numInversionRows") do
    order = ("primary", "lambda_low", "lambda_high", "lambda_zero", "two_targets", "window", "two_pole", "one_pole",
             "wrong_host", "estimated_host", "noise_30", "noise_20", "noise_10", "cylinder")
    absent = filter(k -> !haskey(inversion_rows, k), collect(order))
    isempty(absent) || error("no data for the rows " * join(absent, ", "))
    define("numInversionRows", join((inversion_rows[k] for k in order), "\n    "))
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
