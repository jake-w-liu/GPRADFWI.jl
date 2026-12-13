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
    */exp_window_cost.jl) [[ "${GPR_BENCH_CPU:-}" == 10 && "$GPR_BENCH_REPS" == 7 ]] ;;
    */exp_joint.jl) [[ "$6" == true_model_sigma ]] ;;
    */exp_3d.jl) [[ "$6" == ad ]] ;;
    */exp_noise.jl) [[ "$6" == 60 && "$7" == 1 ]] ;;
    */collect_noise_runs.jl) [[ $# -eq 5 ]] ;;
    *) exit 2 ;;
esac
SH
chmod +x bin/julia
unset GPR_BENCH_CPU
export GPR_BENCH_CPUS=10,11 GPR_PACKAGE=frozen GPR_DATA=output
failed=0
bash "$here/run_benchmarks.sh" window || failed=1
bash "$here/run_all.sh" 1 "exp_joint.jl true_model_sigma" || failed=1
[[ ! -e output/logs/collect_noise_runs_jl.exit ]] || failed=1
# A run with noisy inversions gathers them for Fig. 5; a run without them does not.
bash "$here/run_all.sh" 1 "exp_noise.jl 60 1" || failed=1
[[ -f output/logs/collect_noise_runs_jl.exit ]] || failed=1
bash "$here/run_3d.sh" ad || failed=1
exit "$failed"
