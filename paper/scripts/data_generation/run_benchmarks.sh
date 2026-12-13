#!/bin/bash
# Timing and memory tables of the manuscript (data/bench). The computing
# threads use the processors listed in GPR_BENCH_CPUS, here five performance
# cores of the Core Ultra 7 265K. The window stage times both windows in one
# process on the first processor. Its ratios use the forward solve of each
# repetition. No call waits for an idle machine by default. GPR_BENCH_MAX_OTHER_LOAD=<x>
# optionally repeats a call during which more than x processors were busy.
# Counts that do not depend on the load (steps, record bytes, stored states,
# memory) are written next to the times.
#   bash run_benchmarks.sh [stage ...]
# Stages of the manuscript (the default): loops blocks fine gradients split
# scatter window (exp_window_cost.jl of this folder) threads (exp_threads.jl, the AD row of
# loops with one and with two default threads) record (exp_enzyme_record.jl, Enzyme's record of
# a step) cylinder cylinder_blocks
# extruded cylinder_together (five shots at once), and ad3d, which joins the 3D tables. Further stages: cache, small and
# extruded_short. The exit status of each stage is written next to its log.
here="$(cd "$(dirname "$0")" && pwd)"
# GPR_PACKAGE names another checkout of the package, for example a frozen copy.
# Without it the package is the repository that holds these scripts, or the
# checkout next to them.
if [ -f "$here/../../../Project.toml" ]; then default_pkg="$here/../../.."; else default_pkg="$here/../../GPRADFWI.jl"; fi
pkg="${GPR_PACKAGE:-$default_pkg}"
# GPR_BENCH_SCRIPTS names the folder of the benchmark scripts (default: the examples of the
# package), so that the scripts of one version can measure another version of the package.
scripts="${GPR_BENCH_SCRIPTS:-$pkg/examples}"
# GPR_DATA redirects the outputs, as for the experiment scripts (common.jl).
data="${GPR_DATA:-$here/../../data}"
out="$data/bench"
logs="$data/logs"
mkdir -p "$out" "$logs" || exit 1
export GPR_BENCH_CPUS="${GPR_BENCH_CPUS:-19,18,9,8,7}"
export GPR_BENCH_LOGS="$logs"
# GPR_JULIA names the juliaup channel of every Julia process (default 1.13.5, the
# version of the manuscript), so that an update of a channel cannot mix versions.
julia_channel="+${GPR_JULIA:-1.13.5}"
julia_run() { julia "$julia_channel" --startup-file=no --threads=1 --project="$pkg" "$@"; }
# Keep the first part's provenance and require the same column order in every part.
join_ad3d() {
  local parts=() scale
  for scale in cylinder cylinder_blocks extruded cylinder_together; do
    [ -s "$out/ad3d_$scale.csv" ] || { echo "no table of the scale $scale"; return 1; }
    parts+=("$out/ad3d_$scale.csv")
  done
  awk -F, '
    function reject(reason) { print FILENAME ": " reason > "/dev/stderr"; failed=1; exit 1 }
    BEGIN {
      # Rows used by the fixed manuscript comparison. Additional methods are allowed.
      needed["cylinder"]="forward hand_adjoint checkpointed two_level hand_adjoint_poles two_level_poles"
      needed["cylinder_blocks"]="block_4 block_8 block_13 block_24 block_48 block_96 two_level_2_34 two_level_8_64 two_level_13_91"
      needed["extruded"]="forward hand_adjoint two_level"
      needed["cylinder_together"]="forward_x5 hand_adjoint_x5 two_level_x5"
    }
    FNR == 1 {
      if (NR != 1 && !rows) reject("preceding part has no rows")
      rows=0; seen_header=0
      scale=FILENAME; sub(/^.*\/ad3d_/, "", scale); sub(/\.csv$/, "", scale)
    }
    { sub(/\r$/, "") }
    /^#/ { if (FILENAME == ARGV[1]) print; next }
    !NF { next }
    !seen_header {
      if ($1 != "scale" || $2 != "method") reject("missing scale and method header")
      if (!columns) { header=$0; columns=NF; print }
      else if ($0 != header) reject("different column names or order")
      seen_header=1; next
    }
    NF != columns || $1 != scale || $2 == "" { reject("invalid data row") }
    seen[$1,$2]++ { reject("duplicate scale and method") }
    { print; rows++ }
    END {
      if (!rows || failed) exit 1
      for (part in needed) {
        n=split(needed[part], methods, " ")
        for (i=1; i<=n; i++) if (!seen[part,methods[i]]) reject("missing " part "/" methods[i])
      }
    }
  ' "${parts[@]}" >"$out/ad3d.csv.part" &&
    mv "$out/ad3d.csv.part" "$out/ad3d.csv"
}
[ "$#" -gt 0 ] || set -- loops blocks fine gradients split scatter window threads record cylinder cylinder_blocks extruded cylinder_together ad3d
failed=0
for stage in "$@"; do
  [[ "$stage" =~ ^[a-z0-9_]+$ ]] || { echo "invalid stage name" >&2; exit 1; }
  rm -f "$logs/bench_$stage.exit" || exit 1
  case "$stage" in
    loops)     julia_run "$scripts/benchmark_loop_structure.jl" primary "$out/loops_primary.csv" 7 ;;
    fine)      julia_run "$scripts/benchmark_loop_structure.jl" fine "$out/loops_fine.csv" 5 ;;
    blocks)    julia_run "$scripts/benchmark_checkpoint_blocks.jl" primary "$out/blocks_primary.csv" 5 \
                         2 4 8 16 24 33 48 64 96 128 192 257 514 nt ;;
    gradients) julia_run "$scripts/benchmark_gradients.jl" primary "$out/gradients_primary.csv" 3 ;;
    split)     julia_run "$scripts/benchmark_split.jl" primary "$out/split_primary.csv" 7 ;;
    # One process, bound to the first processor of the list.
    cache)     GPR_BENCH_CPU="${GPR_BENCH_CPUS%%,*}" julia_run "$scripts/benchmark_cache.jl" "$out/cache_primary.csv" 5 4 ;;
    scatter)   GPR_BENCH_CPU="${GPR_BENCH_CPUS%%,*}" julia_run "$scripts/benchmark_scatter.jl" "$out/scatter_primary.csv" 9 ;;
    window)    GPR_BENCH_CPU="${GPR_BENCH_CPUS%%,*}" GPR_DATA="$data" GPR_BENCH_REPS=7 julia_run "$here/exp_window_cost.jl" ;;
    # One process per thread setting, each bound to the first processor of the list.
    threads)   GPR_BENCH_CPU="${GPR_BENCH_CPUS%%,*}" GPR_DATA="$data" julia_run "$here/exp_threads.jl" 3 ;;
    record)    GPR_DATA="$data" julia_run "$here/exp_enzyme_record.jl" ;;
    small|cylinder|cylinder_blocks|extruded_short|extruded|cylinder_together)
               julia_run "$scripts/benchmark_ad3d.jl" "$out/ad3d_$stage.csv" "$stage" ;;
    ad3d)      join_ad3d ;;
    *)         echo "unknown stage $stage"; false ;;
  esac >"$logs/bench_$stage.log" 2>&1
  status=$?
  printf '%s\n' "$status" >"$logs/bench_$stage.exit.part" && mv "$logs/bench_$stage.exit.part" "$logs/bench_$stage.exit" || exit 1
  [ "$status" -eq 0 ] || failed=$((failed + 1))
done
echo "finished; failed stages: $failed"
[ "$failed" -eq 0 ]
