#!/bin/bash
# Cost and memory tables of the manuscript (data/bench). Every cost is a count of the instructions
# that the computing thread executes (examples/instruction_count.jl) and every memory a count of
# allocated bytes (examples/memory_count.jl), each measured in a fresh process with one default
# thread. Neither depends on the load of the machine, so the processes of a stage run side by side:
# GPR_COUNT_JOBS (default 4) sets how many. Invocations with different GPR_BENCH_LOCK values may run
# at the same time on one output directory, provided that they request different stages.
#   bash run_benchmarks.sh [stage ...]
# Stages of the manuscript (the default): loops blocks fine gradients split scatter window
# (exp_window_cost.jl of this folder) threads (exp_threads.jl, the AD row of loops with one and with
# two default threads) record (exp_enzyme_record.jl, Enzyme's record of a step) cylinder
# cylinder_blocks cylinder_native (the time step of the forward solver differentiated as it stands)
# extruded, and ad3d, which joins the 3D tables. Further stages: small and extruded_short. The exit
# status of each stage is written next to its log.
set -euo pipefail
source "$(dirname "$0")/run_all.sh"
lock_output "benchmarks${GPR_BENCH_LOCK:+-$GPR_BENCH_LOCK}"
mkdir -p "$data/bench"
# GPR_BENCH_SCRIPTS names the folder of the benchmark scripts (default: the examples of the package).
scripts="${GPR_BENCH_SCRIPTS:-$pkg/examples}"
export GPR_BENCH_LOGS="$data/logs"
export GPR_COUNT_JOBS="${GPR_COUNT_JOBS:-4}"
julia_run() { GPR_DATA="${work%"$smoke"}" julia "$julia_channel" --startup-file=no --threads=1,0 --project="$pkg" "$@"; }
# The joined table retains only the first header. Require identical provenance
# across all parts and the same package sources as the recorded revision, as
# in numbers.jl. A later archive commit may add results without changing them.
check_ad3d_source() {
  local note commit extra
  local marker='^# .*Julia [0-9.]+, Enzyme [0-9.]+ \(fast-math off\), GPRADFWI [0-9.]+ \(([0-9a-f]{7,40})\), .+'
  local inputs=(src examples Project.toml Manifest.toml paper/scripts/data_generation)
  IFS= read -r note <"$1" && [[ $note =~ $marker ]] ||
    { echo "missing or invalid benchmark provenance in $1" >&2; return 1; }
  commit=${BASH_REMATCH[1]}
  if [[ -e $pkg/.git ]]; then
    extra=$(git -C "$pkg" ls-files --others --exclude-standard -- "${inputs[@]}") || return 1
    [[ -z $extra ]] && git -C "$pkg" merge-base --is-ancestor "$commit" HEAD &&
      git -C "$pkg" diff --quiet "$commit" -- "${inputs[@]}" && return 0
  elif [[ $commit == "${GPR_PACKAGE_COMMIT:-}" ]]; then
    return 0
  fi
  echo "benchmark revision $commit does not match the package sources at $pkg" >&2
  return 1
}
read_ad3d() {
  check_ad3d_source "$1" || return 1
  awk -F, '
    function reject(reason) { print FILENAME ": " reason > "/dev/stderr"; failed=1; exit 1 }
    BEGIN {
      # Rows used by the fixed manuscript comparison. Additional methods are allowed.
      needed["cylinder"]="forward hand_adjoint checkpointed two_level hand_adjoint_poles two_level_poles native_two_level"
      needed["cylinder_blocks"]="block_4 block_8 block_13 block_24 block_48 block_96 two_level_2_34 two_level_8_64 two_level_13_91"
      needed["cylinder_native"]="native_block_4 native_block_8 native_block_13 native_block_24 native_block_48 native_block_96 native_two_level_2_34 native_two_level_8_64 native_two_level_13_91"
      needed["extruded"]="forward hand_adjoint two_level"
    }
    FNR == 1 {
      if (NR != 1 && !rows) reject("preceding part has no rows")
      rows=0; seen_header=0
      scale=FILENAME; sub(/^.*\/ad3d_/, "", scale); sub(/\.csv$/, "", scale)
      included[scale]=1
    }
    { sub(/\r$/, "") }
    NR == 1 { provenance=$0 }
    FNR == 1 && $0 != provenance { reject("different benchmark provenance") }
    FNR > 1 && /^#.*Julia .*Enzyme .*GPRADFWI/ { reject("repeated benchmark provenance") }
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
  for scale in cylinder cylinder_blocks cylinder_native extruded; do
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
    loops)     julia_run "$scripts/benchmark_loop_structure.jl" primary "$out/loops_primary.csv" ;;
    fine)      julia_run "$scripts/benchmark_loop_structure.jl" fine "$out/loops_fine.csv" ;;
    blocks)    julia_run "$scripts/benchmark_checkpoint_blocks.jl" primary "$out/blocks_primary.csv" \
                         2 4 8 16 24 33 48 64 96 128 192 257 514 nt ;;
    gradients) julia_run "$scripts/benchmark_gradients.jl" primary "$out/gradients_primary.csv" ;;
    split)     julia_run "$scripts/benchmark_split.jl" primary "$out/split_primary.csv" ;;
    scatter)   julia_run "$scripts/benchmark_scatter.jl" "$out/scatter_primary.csv" ;;
    window)    julia_run "$here/exp_window_cost.jl" ;;
    # One process per thread setting.
    threads)   julia_run "$here/exp_threads.jl" ;;
    record)    julia_run "$here/exp_enzyme_record.jl" ;;
    small|extruded_short)
               julia_run "$scripts/benchmark_ad3d.jl" "$out/ad3d_$stage.csv" "$stage" ;;
    cylinder|cylinder_blocks|cylinder_native|extruded)
               local part="$out/ad3d_$stage.csv"
               rm -f -- "$part" || return 1
               julia_run "$scripts/benchmark_ad3d.jl" "$part" "$stage" || return $?
               [[ -s $part ]] && read_ad3d "$part" >/dev/null || return 1
      if [[ $join == no ]]; then
        # A concurrent first join could have finished while this part was counting.
        lock_publication ad3d || return 1
        if [[ -f "$data/bench/ad3d.csv" ]]; then join_ad3d || return 1; fi
      fi ;;
    *)         echo "unknown stage $stage"; return 1 ;;
  esac
}
[ "$#" -gt 0 ] || set -- loops blocks fine gradients split scatter window threads record cylinder cylinder_blocks cylinder_native extruded ad3d
failed=0
parts_failed=0
join=no
for stage in "$@"; do
  [[ "$stage" =~ ^[a-z0-9_]+$ ]] || { echo "invalid stage name" >&2; exit 1; }
  case "$stage" in
    ad3d) join=yes ;;
    cylinder|cylinder_blocks|cylinder_native|extruded)
      # A retained aggregate must follow its parts when just one is rerun.
      if [[ -f "$data/bench/ad3d.csv" ]]; then join=yes; fi ;;
  esac
done
if [[ $join == yes ]]; then
  new_stage
  joined=$work
  mkdir "$joined/bench"
fi
for stage in "$@"; do
  case "$stage" in
    ad3d) continue ;;
    cylinder|cylinder_blocks|cylinder_native|extruded)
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
  # Read the other parts only after preceding replacements have committed.
  lock_publication ad3d
  run_logged bench_ad3d yes join_ad3d || ((failed+=1))
fi
echo "finished; failed stages: $failed"
(( failed == 0 ))
