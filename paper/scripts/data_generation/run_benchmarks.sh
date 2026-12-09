#!/bin/bash
# Timing and memory tables of the manuscript (data/bench). Run on an idle
# machine: every row is measured in a fresh process whose computing thread is
# bound to one of the processors listed in GPR_BENCH_CPUS, here five
# performance cores of the Core Ultra 7 265K.
#   bash run_benchmarks.sh [stage ...]     stages: loops fine blocks gradients cache ad3d
# The exit status of each stage is written next to its log.
here="$(cd "$(dirname "$0")" && pwd)"
# GPR_PACKAGE names another checkout of the package, for example a frozen copy.
pkg="${GPR_PACKAGE:-$here/../../GPRADFWI.jl}"
# GPR_DATA redirects the outputs, as for the experiment scripts (common.jl).
data="${GPR_DATA:-$here/../../data}"
out="$data/bench"
logs="$data/logs"
mkdir -p "$out" "$logs"
export GPR_BENCH_CPUS="${GPR_BENCH_CPUS:-19,18,9,8,7}"
julia_run() { julia +1.13 --startup-file=no --threads=1 --project="$pkg" "$@"; }
[ "$#" -gt 0 ] || set -- loops fine blocks gradients cache ad3d
failed=0
for stage in "$@"; do
  case "$stage" in
    loops)     julia_run "$pkg/examples/benchmark_loop_structure.jl" primary "$out/loops_primary.csv" 5 ;;
    fine)      julia_run "$pkg/examples/benchmark_loop_structure.jl" fine "$out/loops_fine.csv" 3 ;;
    blocks)    julia_run "$pkg/examples/benchmark_checkpoint_blocks.jl" primary "$out/blocks_primary.csv" 3 \
                         2 4 8 16 24 33 48 64 96 128 192 257 514 nt ;;
    gradients) julia_run "$pkg/examples/benchmark_gradients.jl" primary "$out/gradients_primary.csv" 3 ;;
    # One process, bound to the first processor of the list.
    cache)     GPR_BENCH_CPU="${GPR_BENCH_CPUS%%,*}" julia_run "$pkg/examples/benchmark_cache.jl" "$out/cache_primary.csv" 3 4 ;;
    ad3d)      julia_run "$pkg/examples/benchmark_ad3d.jl" "$out/ad3d.csv" cylinder cylinder_blocks extruded_short extruded ;;
    *)         echo "unknown stage $stage"; false ;;
  esac >"$logs/bench_$stage.log" 2>&1
  status=$?
  printf '%s\n' "$status" >"$logs/bench_$stage.exit.part" && mv "$logs/bench_$stage.exit.part" "$logs/bench_$stage.exit"
  [ "$status" -eq 0 ] || failed=$((failed + 1))
done
echo "finished; failed stages: $failed"
[ "$failed" -eq 0 ]
