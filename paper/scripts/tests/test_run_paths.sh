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
    */exp_window_cost.jl)
        [[ ! -e "$GPR_DATA/logs/bench_window.exit" ]] || exit 19
        [[ "${GPR_BENCH_CPU:-}" == 10 && "$GPR_BENCH_REPS" == 7 ]] ;;
    */exp_joint.jl) [[ "$6" == true_model_sigma ]] ;;
    */exp_3d.jl)
        [[ ! -e "$GPR_DATA/logs/exp3d_ad_lambda0.001_50.exit" ]] || exit 19
        [[ "$6" == ad ]] ;;
    */exp_noise.jl) [[ "$6" == 60 && "$7" == 1 ]] ;;
    */collect_noise_runs.jl) [[ $# -eq 5 ]] ;;
    *) exit 2 ;;
esac
SH
chmod +x bin/julia
unset GPR_BENCH_CPU
export GPR_BENCH_CPUS=10,11 GPR_PACKAGE=frozen GPR_DATA=output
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
[[ -f output/logs/collect_noise_runs_jl.exit ]] || failed=1
bash "$here/run_3d.sh" ad || failed=1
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
