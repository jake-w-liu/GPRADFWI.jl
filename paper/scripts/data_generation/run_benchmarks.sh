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
# a step) cylinder cylinder_blocks cylinder_native (the time step of the forward solver differentiated
# as it stands) extruded cylinder_together (five shots at once), and ad3d, which joins the 3D tables. Further stages: cache, small and
# extruded_short. The exit status of each stage is written next to its log.
set -euo pipefail
source "$(dirname "$0")/run_all.sh"
lock_output benchmarks
mkdir -p "$data/bench"
# GPR_BENCH_SCRIPTS names the folder of the benchmark scripts (default: the examples of the package).
scripts="${GPR_BENCH_SCRIPTS:-$pkg/examples}"
export GPR_BENCH_CPUS="${GPR_BENCH_CPUS:-19,18,9,8,7}"
export GPR_BENCH_LOGS="$data/logs"
julia_run() { GPR_DATA="${work%"$smoke"}" julia "$julia_channel" --startup-file=no --threads=1,1 --project="$pkg" "$@"; }
# Validate single replacements as well as the complete join. Only the first
# part supplies provenance. All parts must agree on column order.
read_ad3d() {
  awk -F, '
    function reject(reason) { print FILENAME ": " reason > "/dev/stderr"; failed=1; exit 1 }
    BEGIN {
      # Rows used by the fixed manuscript comparison. Additional methods are allowed.
      needed["cylinder"]="forward hand_adjoint checkpointed two_level hand_adjoint_poles two_level_poles native_two_level"
      needed["cylinder_blocks"]="block_4 block_8 block_13 block_24 block_48 block_96 two_level_2_34 two_level_8_64 two_level_13_91"
      needed["cylinder_native"]="native_block_4 native_block_8 native_block_13 native_block_24 native_block_48 native_block_96 native_two_level_2_34 native_two_level_8_64 native_two_level_13_91"
      needed["extruded"]="forward hand_adjoint two_level"
      needed["cylinder_together"]="forward_x5 hand_adjoint_x5 two_level_x5"
    }
    FNR == 1 {
      if (NR != 1 && !rows) reject("preceding part has no rows")
      rows=0; seen_header=0
      scale=FILENAME; sub(/^.*\/ad3d_/, "", scale); sub(/\.csv$/, "", scale)
      included[scale]=1
    }
    { sub(/\r$/, "") }
    /^#/ { if (FILENAME == ARGV[1]) print; next }
    !NF { next }
    { for (i=1; i<=NF; i++) if ($i ~ /^[[:space:]]*$/) reject("empty column") }
    !seen_header {
      if (NF < 3 || $1 != "scale" || $2 != "method") reject("missing scale and method header")
      if (!columns) { header=$0; columns=NF; print }
      else if ($0 != header) reject("different column names or order")
      seen_header=1; next
    }
    NF != columns || $1 != scale || $2 == "" { reject("invalid data row") }
    seen[$1,$2]++ { reject("duplicate scale and method") }
    { print; rows++ }
    END {
      if (!rows || failed) exit 1
      for (part in included) {
        n=split(needed[part], methods, " ")
        for (i=1; i<=n; i++) if (!seen[part,methods[i]]) reject("missing " part "/" methods[i])
      }
    }
  ' "$@"
}
join_ad3d() {
  local scale path parts=()
  if (( parts_failed )); then echo "a requested scale failed, skipping join"; return 1; fi
  for scale in cylinder cylinder_blocks cylinder_native extruded cylinder_together; do
    path="$out/ad3d_$scale.csv"
    [[ -f $path ]] || path="$data/bench/ad3d_$scale.csv"
    [[ -s $path ]] || { echo "no table of the scale $scale"; return 1; }
    parts+=("$path")
  done
  read_ad3d "${parts[@]}" >"$out/ad3d.csv"
}
run_stage() {
  local stage=$1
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
    # 21 repetitions: the memory-bound AD gradient over the whole subsurface varies with the load
    # of the machine (7 repetitions spanned 7.3 to 11.8 forward solves under 16 busy processors).
    window)    GPR_BENCH_CPU="${GPR_BENCH_CPUS%%,*}" GPR_BENCH_REPS=21 julia_run "$here/exp_window_cost.jl" ;;
    # One process per thread setting, each bound to the first processor of the list.
    threads)   GPR_BENCH_CPU="${GPR_BENCH_CPUS%%,*}" julia_run "$here/exp_threads.jl" 3 ;;
    record)    julia_run "$here/exp_enzyme_record.jl" ;;
    small|extruded_short)
               julia_run "$scripts/benchmark_ad3d.jl" "$out/ad3d_$stage.csv" "$stage" ;;
    # Five timed calls per row on the grid of the 3D inversion by default, as in the tables of
    # the manuscript; an explicit GPR_BENCH_REPEATS takes precedence. The extruded grid takes
    # single runs whatever the count.
    cylinder|cylinder_blocks|cylinder_native|extruded|cylinder_together)
               local part="$out/ad3d_$stage.csv"
               rm -f -- "$part" || return 1
               GPR_BENCH_REPEATS="${GPR_BENCH_REPEATS:-5}" julia_run "$scripts/benchmark_ad3d.jl" "$part" "$stage" || return $?
               [[ -s $part ]] && read_ad3d "$part" >/dev/null ;;
    *)         echo "unknown stage $stage"; return 1 ;;
  esac
}
[ "$#" -gt 0 ] || set -- loops blocks fine gradients split scatter window threads record cylinder cylinder_blocks cylinder_native extruded cylinder_together ad3d
failed=0
parts_failed=0
join=no
for stage in "$@"; do
  [[ "$stage" =~ ^[a-z0-9_]+$ ]] || { echo "invalid stage name" >&2; exit 1; }
  case "$stage" in
    ad3d) join=yes ;;
    cylinder|cylinder_blocks|cylinder_native|extruded|cylinder_together)
      # A retained aggregate must follow its parts when just one is rerun.
      if [[ -f "$data/bench/ad3d.csv" ]]; then join=yes; fi ;;
  esac
done
if [[ $join == yes ]]; then
  rm -f -- "$data/logs/bench_ad3d.exit"
  new_stage
  joined=$work
  mkdir "$joined/bench"
fi
for stage in "$@"; do
  case "$stage" in
    ad3d) continue ;;
    cylinder|cylinder_blocks|cylinder_native|extruded|cylinder_together)
      if [[ $join == yes ]]; then
        work=$joined
        out="$work/bench"
        if ! run_logged "bench_$stage" no run_stage "$stage"; then
          parts_failed=1
          ((failed+=1))
        fi
        continue
      fi ;;
  esac
  new_stage
  out="$work/bench"
  mkdir "$out"
  run_logged "bench_$stage" yes run_stage "$stage" || ((failed+=1))
done
if [[ $join == yes ]]; then
  work=$joined
  out="$work/bench"
  run_logged bench_ad3d yes join_ad3d || ((failed+=1))
fi
echo "finished; failed stages: $failed"
(( failed == 0 ))
