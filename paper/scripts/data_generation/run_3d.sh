#!/bin/bash
# The 3D inversions and the GPU fits of the conductivity study, one after
# another. Each run writes its log and an exit record to data/logs.
#   bash run_3d.sh [run ...]      runs: cuda ad joint
# cuda: hand adjoint on the GPU for four penalty weights (300 iterations) and
#       the 50-iteration reference of the AD comparison;
# ad:   the AD-driven inversion on the processor, with one default thread
#       (Enzyme then generates no atomic updates) and five interactive
#       threads that carry the five shots;
# joint: GPU object fits use the native Enzyme derivative for boundary
#        updates with active Debye poles. Keep one default thread.
set -euo pipefail
source "$(dirname "$0")/run_all.sh"
# GPR_3D_LOCK lets launches of different run groups share an output folder.
lock_output "3d${GPR_3D_LOCK:+-$GPR_3D_LOCK}"
# The manifest in each checkout's GPU environment points to that checkout.
default_gpu="$here/gpu"
[ -z "${GPR_PACKAGE:-}" ] || default_gpu="$pkg/paper/scripts/data_generation/gpu"
gpu="${GPR_GPU_PROJECT:-$default_gpu}"
[ "$#" -gt 0 ] || set -- cuda ad joint
failed=0
run() {
  local name="$1" threads="$2" project="$3" program="$4"
  shift 4
  if (( missing_gpu )); then rm -f -- "$data/logs/$name.exit"; return; fi
  new_stage
  if [[ $program == */run_dispersive_joint.jl ]]; then
    set -- "$work/dispersive_joint" "$@"
  fi
  run_logged "$name" yes env GPR_DATA="${work%"$smoke"}" \
    julia "$julia_channel" --startup-file=no --threads="$threads" --project="$project" \
    "$program" "$@" || ((failed+=1))
}
for group in "$@"; do
  missing_gpu=0
  if [[ "$group" == cuda || "$group" == joint ]] && [ ! -f "$gpu/Project.toml" ]; then
    echo "missing GPU project at $gpu; set GPR_GPU_PROJECT to its environment" >&2
    failed=$((failed + 1))
    missing_gpu=1
  fi
  case "$group" in
    cuda)
      for lambda in 1e-3 0.0 2e-4 3e-3; do run "exp3d_cuda_lambda$lambda" 4 "$gpu" "$here/exp_3d.jl" cuda 300 "$lambda"; done
      run exp3d_cuda_lambda0.001_50 4 "$gpu" "$here/exp_3d.jl" cuda 50 1e-3 ;;
    ad)
      run exp3d_ad_lambda0.001_50 1,5 "$pkg" "$here/exp_3d.jl" ad 50 1e-3 ;;
    joint)
      run joint_cuda_primary 1,4 "$gpu" "$pkg/examples/run_dispersive_joint.jl" cuda primary
      run joint_cuda_asymmetric 1,4 "$gpu" "$pkg/examples/run_dispersive_joint.jl" cuda asymmetric ;;
    *) echo "unknown run group $group"; failed=$((failed + 1)) ;;
  esac
done
echo "finished; failed runs: $failed"
[ "$failed" -eq 0 ]
