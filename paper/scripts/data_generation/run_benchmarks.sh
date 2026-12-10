#!/bin/bash
# Timing and memory tables of the manuscript (data/bench). Every row is
# measured in a fresh process whose computing thread is bound to one of the
# processors listed in GPR_BENCH_CPUS, here five performance cores of the Core
# Ultra 7 265K. Other work on the machine lengthens a call, so the benchmark
# scripts wait for an idle machine before every process and measure a row
# again when the rest of the machine kept more than GPR_BENCH_MAX_OTHER_LOAD
# processors busy during it (default 0.5; every row records this load).
#   bash run_benchmarks.sh [stage ...]
# Stages: loops blocks cache fine gradients small cylinder cylinder_blocks
# extruded_short extruded, and ad3d, which joins the tables of the four 3D
# grids of the manuscript. The exit status of each stage is written next to
# its log.
here="$(cd "$(dirname "$0")" && pwd)"
# GPR_PACKAGE names another checkout of the package, for example a frozen copy.
# Without it the package is the repository that holds these scripts, or the
# checkout next to them.
if [ -f "$here/../../../Project.toml" ]; then default_pkg="$here/../../.."; else default_pkg="$here/../../GPRADFWI.jl"; fi
pkg="${GPR_PACKAGE:-$default_pkg}"
# GPR_DATA redirects the outputs, as for the experiment scripts (common.jl).
data="${GPR_DATA:-$here/../../data}"
out="$data/bench"
logs="$data/logs"
mkdir -p "$out" "$logs"
export GPR_BENCH_CPUS="${GPR_BENCH_CPUS:-19,18,9,8,7}"
export GPR_BENCH_MAX_OTHER_LOAD="${GPR_BENCH_MAX_OTHER_LOAD:-0.5}"
export GPR_BENCH_LOGS="$logs"
julia_run() { julia +1.13 --startup-file=no --threads=1 --project="$pkg" "$@"; }
# The 3D table of the manuscript: the comment and column lines of the first grid and the rows of all four.
join_ad3d() {
  local parts=() scale
  for scale in cylinder cylinder_blocks extruded_short extruded; do
    [ -s "$out/ad3d_$scale.csv" ] || { echo "no table of the scale $scale"; return 1; }
    parts+=("$out/ad3d_$scale.csv")
  done
  { grep -E '^(#|scale,)' "${parts[0]}"; cat "${parts[@]}" | grep -v -E '^(#|scale,)'; } >"$out/ad3d.csv.part" &&
    mv "$out/ad3d.csv.part" "$out/ad3d.csv"
}
[ "$#" -gt 0 ] || set -- loops blocks cache fine gradients small cylinder cylinder_blocks extruded_short extruded ad3d
failed=0
for stage in "$@"; do
  case "$stage" in
    loops)     julia_run "$pkg/examples/benchmark_loop_structure.jl" primary "$out/loops_primary.csv" 7 ;;
    fine)      julia_run "$pkg/examples/benchmark_loop_structure.jl" fine "$out/loops_fine.csv" 3 ;;
    blocks)    julia_run "$pkg/examples/benchmark_checkpoint_blocks.jl" primary "$out/blocks_primary.csv" 5 \
                         2 4 8 16 24 33 48 64 96 128 192 257 514 nt ;;
    gradients) julia_run "$pkg/examples/benchmark_gradients.jl" primary "$out/gradients_primary.csv" 3 ;;
    # One process, bound to the first processor of the list.
    cache)     GPR_BENCH_CPU="${GPR_BENCH_CPUS%%,*}" julia_run "$pkg/examples/benchmark_cache.jl" "$out/cache_primary.csv" 5 4 ;;
    small|cylinder|cylinder_blocks|extruded_short|extruded)
               julia_run "$pkg/examples/benchmark_ad3d.jl" "$out/ad3d_$stage.csv" "$stage" ;;
    ad3d)      join_ad3d ;;
    *)         echo "unknown stage $stage"; false ;;
  esac >"$logs/bench_$stage.log" 2>&1
  status=$?
  printf '%s\n' "$status" >"$logs/bench_$stage.exit.part" && mv "$logs/bench_$stage.exit.part" "$logs/bench_$stage.exit"
  [ "$status" -eq 0 ] || failed=$((failed + 1))
done
echo "finished; failed stages: $failed"
[ "$failed" -eq 0 ]
