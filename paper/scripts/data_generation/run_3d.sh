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
# Without it the package is the repository that holds these scripts, or the
# checkout next to them.
if [ -f "$here/../../../Project.toml" ]; then default_pkg="$here/../../.."; else default_pkg="$here/../../GPRADFWI.jl"; fi
pkg="${GPR_PACKAGE:-$default_pkg}"
# The manifest in each checkout's GPU environment points to that checkout.
default_gpu="$here/gpu"
[ -z "${GPR_PACKAGE:-}" ] || default_gpu="$pkg/paper/scripts/data_generation/gpu"
gpu="${GPR_GPU_PROJECT:-$default_gpu}"
# GPR_DATA redirects the outputs, as for the experiment scripts (common.jl).
data="${GPR_DATA:-$here/../../data}"
logs="$data/logs"
mkdir -p "$logs" || exit 1
# GPR_JULIA names the juliaup channel of every Julia process (default 1.13.5, the
# version of the manuscript), so that an update of a channel cannot mix versions.
julia_channel="+${GPR_JULIA:-1.13.5}"
[ "$#" -gt 0 ] || set -- cuda ad joint
failed=0
run() {
  name="$1"; threads="$2"; project="$3"; shift 3
  rm -f "$logs/$name.exit" || exit 1
  julia "$julia_channel" --startup-file=no --threads="$threads" --project="$project" "$@" >"$logs/$name.log" 2>&1
  status=$?
  printf '%s\n' "$status" >"$logs/$name.exit.part" && mv "$logs/$name.exit.part" "$logs/$name.exit" || exit 1
  [ "$status" -eq 0 ] || failed=$((failed + 1))
}
for group in "$@"; do
  if [[ "$group" == cuda || "$group" == joint ]] && [ ! -f "$gpu/Project.toml" ]; then
    echo "missing GPU project at $gpu; set GPR_GPU_PROJECT to its environment" >&2
    failed=$((failed + 1))
    continue
  fi
  case "$group" in
    cuda)
      for lambda in 1e-3 0.0 2e-4 3e-3; do run "exp3d_cuda_lambda$lambda" 4 "$gpu" "$here/exp_3d.jl" cuda 300 "$lambda"; done
      run exp3d_cuda_lambda0.001_50 4 "$gpu" "$here/exp_3d.jl" cuda 50 1e-3 ;;
    ad)
      run exp3d_ad_lambda0.001_50 1,5 "$pkg" "$here/exp_3d.jl" ad 50 1e-3 ;;
    joint)
      run joint_cuda_primary 4 "$gpu" "$pkg/examples/run_dispersive_joint.jl" "$data/dispersive_joint" cuda primary
      run joint_cuda_asymmetric 4 "$gpu" "$pkg/examples/run_dispersive_joint.jl" "$data/dispersive_joint" cuda asymmetric ;;
    *) echo "unknown run group $group"; failed=$((failed + 1)) ;;
  esac
done
echo "finished; failed runs: $failed"
[ "$failed" -eq 0 ]
