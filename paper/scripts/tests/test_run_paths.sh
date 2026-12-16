#!/bin/bash
# Exercise both path resolution and the window benchmark without running Julia.
set -euo pipefail
here="$(cd "$(dirname "$0")/../data_generation" && pwd)"
parent="$(cd "${TMPDIR:-/tmp}" && pwd -P)"
root="$(mktemp -d "$parent/gpr-paths.XXXXXX")"
[[ "$(dirname "$(cd "$root" && pwd -P)")" == "$parent" ]] || exit 2
trap 'rm -rf "$root"' EXIT
cd "$root"
mkdir bin frozen
export PATH="$root/bin:$PATH"
cat >bin/julia <<'SH'
#!/bin/bash
set -eu
[[ -f "$5" && "$4" == --project=* && -d "${4#--project=}" ]]
case "$5" in
    */exp_3d.jl) [[ "$3" == --threads=1,5 ]] ;;
    # Counting processes have one default thread and no interactive one.
    */exp_window_cost.jl) [[ "$3" == --threads=1,0 ]] ;;
    *) [[ "$3" == --threads=1,1 ]] ;;
esac
case "$5" in
    */exp_window_cost.jl)
        [[ ! -e "output/logs/bench_window.exit" ]] || exit 19
        [[ "${GPR_COUNT_JOBS:-}" == 4 ]]
        echo window >"$GPR_DATA/bench/window_cost_primary.csv" ;;
    */exp_joint.jl)
        [[ "$6" == true_model_sigma ]]
        mkdir -p "$GPR_DATA/joint_runs"
        echo sigma >"$GPR_DATA/joint_runs/joint_true_model_sigma.csv" ;;
    */exp_3d.jl)
        [[ ! -e "output/logs/exp3d_ad_lambda0.001_50.exit" ]] || exit 19
        [[ "$6" == ad ]]
        echo ad >"$GPR_DATA/inversion3d_ad_lambda0.001_50_summary.csv" ;;
    */exp_noise.jl)
        [[ "$6" == 60 && "$7" == 1 ]]
        mkdir -p "$GPR_DATA/noise_runs"
        echo seed >"$GPR_DATA/noise_runs/noise_60dB_seed_1.csv" ;;
    */collect_noise_runs.jl)
        [[ $# -eq 5 ]]
        cat "$GPR_DATA"/noise_runs/*.csv >"$GPR_DATA/noise_summary.csv" ;;
    *) exit 2 ;;
esac
SH
chmod +x bin/julia
unset GPR_COUNT_JOBS GPR_MAX_ITER GPR_SMOKE
export GPR_PACKAGE=frozen GPR_DATA=output
failed=0
mkdir -p output/logs
for name in bench_window exp3d_ad_lambda0.001_50; do
    echo 0 >"output/logs/$name.exit"
done
bash "$here/run_benchmarks.sh" window || failed=1
bash "$here/run_all.sh" 1 "exp_joint.jl true_model_sigma" || failed=1
[[ ! -e output/logs/collect_noise_runs_jl.exit ]] || failed=1
# A run with noisy inversions gathers them for Fig. 5; a run without them does not.
bash "$here/run_all.sh" 1 "exp_noise.jl 60 1" || failed=1
[[ -f output/logs/collect_noise_runs_jl.exit && $(<output/noise_summary.csv) == seed ]] || failed=1
bash "$here/run_3d.sh" ad || failed=1
[[ $(<output/bench/window_cost_primary.csv) == window ]] || failed=1
[[ $(<output/inversion3d_ad_lambda0.001_50_summary.csv) == ad ]] || failed=1
for name in bench_window exp3d_ad_lambda0.001_50; do
    [[ "$(cat "output/logs/$name.exit")" == 0 ]] || failed=1
    rm -f "output/logs/$name.exit"
    mkdir "output/logs/$name.exit.part"
done
# A successful process still needs a fresh exit record.
if bash "$here/run_benchmarks.sh" window; then failed=1; fi
if bash "$here/run_3d.sh" ad; then failed=1; fi
for name in bench_window exp3d_ad_lambda0.001_50; do
    [[ ! -e "output/logs/$name.exit" ]] || failed=1
done
exit "$failed"
