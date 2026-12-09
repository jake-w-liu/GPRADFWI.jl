#!/bin/bash
# Run every manuscript inversion experiment. Each job is one single-thread
# Julia process; its exit status is written next to its log.
#   bash run_all.sh [parallel jobs] [job ...]
# With job arguments (for example "exp_physics.jl effective") only those run.
# A job may begin with settings of the form NAME=value for its process.
# The 3D inversions and the GPU fits use several threads and are started
# separately with run_3d.sh; the timing tables come from run_benchmarks.sh.
here="$(cd "$(dirname "$0")" && pwd)"
# GPR_PACKAGE names another checkout of the package, for example a frozen copy.
pkg="${GPR_PACKAGE:-$here/../../GPRADFWI.jl}"
# GPR_DATA redirects the outputs, as for the experiment scripts (common.jl).
logs="${GPR_DATA:-$here/../../data}/logs"
mkdir -p "$logs"
jobs=(
  "exp_primary.jl"
  "exp_physics.jl eps_inf" "exp_physics.jl eps_static" "exp_physics.jl effective"
  "exp_twopole.jl two_pole" "exp_twopole.jl one_pole"
  "exp_background.jl"
  "exp_crosstalk.jl sweep_single" "exp_crosstalk.jl sweep_dual"
  "exp_crosstalk.jl properties" "exp_crosstalk.jl properties_noisy"
  "exp_joint.jl unscaled" "exp_joint.jl scaled" "exp_joint.jl scaled_lambda0"
  "exp_joint.jl scaled_lambda1e2" "exp_joint.jl scaled_lambda1e6"
  "exp_joint.jl true_poles" "exp_joint.jl true_poles_lambda0"
  "exp_convergence.jl 300 primary 0" "exp_convergence.jl 300 primary 0.1" "exp_convergence.jl 300 primary 10"
  "exp_convergence.jl 300 two_targets" "exp_convergence.jl 300 window"
  "GPR_GRADIENT=adjoint exp_convergence.jl 1500 window"
  "exp_sensitivity.jl"
  "exp_noise.jl 60,50,40,30,20,10 1"
  "exp_noise.jl 60,50,40,30,20,10 2"
  "exp_noise.jl 60,50,40,30,20,10 3"
  "exp_noise.jl 60,50,40,30,20,10 4"
  "exp_noise.jl 60,50,40,30,20,10 5"
  "exp_noise.jl 60,50,40,30,20,10 6"
  "exp_noise.jl 60,50,40,30,20,10 7"
  "exp_noise.jl 60,50,40,30,20,10 8"
  "exp_noise.jl 60,50,40,30,20,10 9"
  "exp_noise.jl 60,50,40,30,20,10 10"
)
if [ "$#" -gt 1 ]; then
  jobs=("${@:2}")
fi
job_name() { echo "$1" | tr ' .=' '___'; }
run_one() {
  name="$(job_name "$1")"
  # A record left by an earlier run must not count as this run's result.
  rm -f "$logs/$name.exit"
  set -- $1
  settings=()
  while [[ "$1" == *=* ]]; do settings+=("$1"); shift; done
  ( cd "$here" && env "${settings[@]}" julia +1.13 --startup-file=no --threads=1 --project="$pkg" "$@" >"$logs/$name.log" 2>&1 )
  status=$?
  printf '%s\n' "$status" >"$logs/$name.exit.part" && mv "$logs/$name.exit.part" "$logs/$name.exit"
}
export -f run_one job_name
export here pkg logs
printf '%s\n' "${jobs[@]}" | xargs -P "${1:-12}" -I{} bash -c 'run_one "{}"'
# Count the jobs of this run only; a job without an exit record has failed.
failed=0
for job in "${jobs[@]}"; do
  [ "$(cat "$logs/$(job_name "$job").exit" 2>/dev/null)" = "0" ] || failed=$((failed + 1))
done
echo "finished; failed jobs: $failed"
[ "$failed" -eq 0 ]
