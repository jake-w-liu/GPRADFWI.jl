#!/bin/bash
# The 3D checks that the article quotes, written to data/validation: the analytic
# cavity mode, the CPML reflection and the Fresnel interface (validate_3d.jl), the
# memory and halo estimates of the extruded grid (estimate_3d_resources.jl), and the
# comparison with gprMax 4.0.2 on the processor and the GPU (benchmark_gprmax3d.jl).
# For the last, GPRMAX_PYTHON names a Python interpreter with gprMax 4.0.2 and PyCUDA,
# and the CUDA compiler with its host compiler must be on the PATH. Each stage writes
# its log and an exit record to data/logs.
#   bash run_validation.sh [stage ...]      stages: physics resources gprmax
set -euo pipefail
source "$(dirname "$0")/run_all.sh"
lock_output validation
# The manifest in each checkout's GPU environment points to that checkout.
default_gpu="$here/gpu"
[ -z "${GPR_PACKAGE:-}" ] || default_gpu="$pkg/paper/scripts/data_generation/gpu"
gpu="${GPR_GPU_PROJECT:-$default_gpu}"
[ "$#" -gt 0 ] || set -- physics resources gprmax
failed=0
jl() { julia "$julia_channel" --startup-file=no "$@"; }
resources() {
  jl --threads=1,4 --project="$pkg" "$pkg/examples/estimate_3d_resources.jl" >"$work/validation/resources_3d.csv"
}
# The processor rows with one and four threads, then the GPU rows, in one table:
# the driver extends a table only with rows of the same code.
gprmax() {
  local out="$work/validation/gprmax3d_performance.csv"
  jl --threads=1,4 --project="$pkg" "$pkg/examples/benchmark_gprmax3d.jl" "$out" "$GPRMAX_PYTHON" cpu 1,4 5 standard &&
    jl --threads=1,4 --project="$gpu" "$pkg/examples/benchmark_gprmax3d.jl" "$out" "$GPRMAX_PYTHON" cuda 1 5 standard
}
for group in "$@"; do
  new_stage
  mkdir -p -- "$work/validation"
  case "$group" in
    physics)
      run_logged validation_physics yes \
        jl --threads=1,4 --project="$pkg" "$pkg/examples/validate_3d.jl" "$work/validation" || ((failed+=1)) ;;
    resources)
      run_logged validation_resources yes resources || ((failed+=1)) ;;
    gprmax)
      if [[ -z ${GPRMAX_PYTHON:-} ]]; then
        echo "set GPRMAX_PYTHON to a Python interpreter with gprMax 4.0.2 and PyCUDA" >&2
        failed=$((failed + 1))
      elif [ ! -f "$gpu/Project.toml" ]; then
        echo "missing GPU project at $gpu; set GPR_GPU_PROJECT to its environment" >&2
        failed=$((failed + 1))
      else
        run_logged validation_gprmax yes gprmax || ((failed+=1))
      fi ;;
    *) echo "unknown stage $group" >&2; failed=$((failed + 1)) ;;
  esac
done
echo "finished; failed stages: $failed"
[ "$failed" -eq 0 ]
