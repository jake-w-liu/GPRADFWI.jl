#!/bin/bash
# The 3D inversions and the GPU fits of the conductivity study, one after
# another. Each run writes its log and an exit record to data/logs.
#   bash run_3d.sh [run ...]      runs: cuda ad joint
# cuda: hand adjoint on the GPU for four penalty weights (300 iterations) and
#       the 50-iteration reference of the AD comparison;
# ad:   the AD-driven inversion on the processor, with one default thread
#       (Enzyme then generates no atomic updates) and five interactive
#       threads that carry the five shots;
# joint: the object fits of the conductivity study on the GPU.
here="$(cd "$(dirname "$0")" && pwd)"
# GPR_PACKAGE names another checkout of the package, for example a frozen copy.
pkg="${GPR_PACKAGE:-$here/../../GPRADFWI.jl}"
# The GPU runs use the environment in gpu/, which adds CUDA.jl to the package
# (developed from ../../GPRADFWI.jl) at the package's versions of Enzyme and
# KernelAbstractions; GPR_GPU_PROJECT names another such environment.
gpu="${GPR_GPU_PROJECT:-$here/gpu}"
# GPR_DATA redirects the outputs, as for the experiment scripts (common.jl).
data="${GPR_DATA:-$here/../../data}"
logs="$data/logs"
mkdir -p "$logs"
[ "$#" -gt 0 ] || set -- cuda ad joint
failed=0
run() {
  name="$1"; threads="$2"; project="$3"; shift 3
  ( cd "$here" && julia +1.13 --startup-file=no --threads="$threads" --project="$project" "$@" >"$logs/$name.log" 2>&1 )
  status=$?
  printf '%s\n' "$status" >"$logs/$name.exit.part" && mv "$logs/$name.exit.part" "$logs/$name.exit"
  [ "$status" -eq 0 ] || failed=$((failed + 1))
}
for group in "$@"; do
  case "$group" in
    cuda)
      for lambda in 1e-3 0.0 2e-4 3e-3; do run "exp3d_cuda_lambda$lambda" 4 "$gpu" exp_3d.jl cuda 300 "$lambda"; done
      run exp3d_cuda_lambda0.001_50 4 "$gpu" exp_3d.jl cuda 50 1e-3 ;;
    ad)
      run exp3d_ad_lambda0.001_50 1,5 "$pkg" exp_3d.jl ad 50 1e-3 ;;
    joint)
      run joint_cuda_primary 4 "$gpu" "$pkg/examples/run_dispersive_joint.jl" "$data/dispersive_joint" cuda primary
      run joint_cuda_asymmetric 4 "$gpu" "$pkg/examples/run_dispersive_joint.jl" "$data/dispersive_joint" cuda asymmetric ;;
    *) echo "unknown run group $group"; failed=$((failed + 1)) ;;
  esac
done
echo "finished; failed runs: $failed"
[ "$failed" -eq 0 ]
