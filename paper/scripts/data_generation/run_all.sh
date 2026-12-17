#!/bin/bash
# Run every manuscript inversion experiment. Each process has one default
# thread and one interactive thread. Exit records accompany the logs.
#   bash run_all.sh [parallel jobs] [job ...]
# With job arguments (for example "exp_physics.jl effective") only those run.
# A job may begin with settings of the form NAME=value for its process.
# Smoke jobs go to GPR_DATA/smoke. Other custom caps use partial/max_iter_N.
# The 3D inversions and the GPU fits use several threads and are started
# separately with run_3d.sh; the cost tables come from run_benchmarks.sh.
set -euo pipefail
shopt -s nullglob
# The experiment scripts and the noise collector append /smoke to GPR_DATA.
# Explicit file arguments already point into the selected output directory.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$here/../../../Project.toml" ]]; then default_pkg="$here/../../.."; else default_pkg="$here/../../GPRADFWI.jl"; fi
pkg="${GPR_PACKAGE:-$default_pkg}"
julia_channel="+${GPR_JULIA:-1.13.5}"
smoke=${GPR_SMOKE+/smoke}
data="${GPR_DATA:-$here/../../data}$smoke"

dirs=() locks=() replaced=()
pending_success=
publication_lock=
declare -A inputs=()
# Independent groups can share one result (a geometry or a joined table).
# Reserve it during the short read/replace/rollback transaction only. Never
# remove a lock we did not create, even after an interrupted launch.
lock_publication() {
  local path="$data/logs/.gpr-publish-$1.lock" attempt
  [[ -z $publication_lock ]] || { echo "nested publication lock" >&2; return 1; }
  for ((attempt=0; attempt<200; attempt++)); do
    if mkdir -- "$path" 2>/dev/null; then
      publication_lock=$path
      return 0
    fi
    # The holder can release the lock between mkdir and the next attempt.
    sleep 0.1 || return 1
  done
  echo "cannot reserve $path, check for an active or interrupted launch" >&2
  return 1
}
unlock_publication() {
  [[ -n $publication_lock ]] || return 0
  rmdir -- "$publication_lock" || return 1
  publication_lock=
}
rollback() {
  local i old
  # A signal can arrive after mv installs the success record but before
  # the shell commits the tables. Invalidate that record before restoring.
  if [[ -n $pending_success ]]; then
    rm -f -- "$pending_success" || return 1
    pending_success=
  fi
  for i in "${!replaced[@]}"; do
    old="$work/.old-$i"
    if [[ -e $old ]]; then
      # Before a failed rename the backup can still link to the target.
      [[ $old -ef ${replaced[i]} ]] || mv -f -- "$old" "${replaced[i]}" || return 1
    else rm -f -- "${replaced[i]}" || return 1; fi
    unset 'replaced[i]'
  done
}
cleanup() {
  local dir
  rollback || { echo "restore failed, retained $work" >&2; return 1; }
  unlock_publication || return 1
  for dir in "${dirs[@]}"; do
    [[ $dir == */.gpr-?????? ]] && rm -rf -- "$dir"
  done
  for dir in "${locks[@]}"; do rmdir -- "$dir"; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
lock_output() {
  local lock="$data/logs/.gpr-$1.lock"
  mkdir -p -- "$data/logs"
  mkdir -- "$lock" || { echo "check for an active or interrupted launch at $lock" >&2; exit 1; }
  locks+=("$lock")
}
new_stage() {
  local dir
  dir=$(mktemp -d "${data%"$smoke"}/.gpr-XXXXXX")
  dirs+=("$dir")
  work="$dir$smoke"
  if [[ -n $smoke ]]; then mkdir "$work"; fi
}
# Copy only missing inputs. A standalone control and a subset of noise seeds
# can read the tables of jobs that ran before them without republishing or modifying them.
stage_inputs() {
  local subdir=$1 file path files=()
  shift
  mkdir -p "$work/$subdir" || return 1
  for file in "$@"; do
    path="$work/$subdir/${file##*/}"
    [[ ! -e $path ]] || continue
    files+=("$file")
    inputs["$path"]=1
  done
  if (( ${#files[@]} )); then cp -- "${files[@]}" "$work/$subdir/"; fi
}
# Keep old versions until all tables and the exit record have been renamed.
publish_tables() {
  local file target old relative lock tables=() summaries=()
  if [[ -f "$work/inversion3d_geometry.csv" ]]; then
    lock_publication geometry || return 1
  fi
  for file in "$work"/*.csv "$work"/*/*.csv; do
    [[ -z ${inputs["$file"]:-} ]] || continue
    case $file in
      */ad3d.csv|*_summary.csv) summaries+=("$file") ;;
      *) tables+=("$file") ;;
    esac
  done
  tables+=("${summaries[@]}")
  (( ${#tables[@]} )) || { echo "no fresh CSV output" >&2; return 1; }
  for file in "${tables[@]}"; do
    relative=${file#"$work"/}
    target="$data/$relative"
    [[ -f $file && -s $file && ! -d $target ]] || { echo "invalid table $target" >&2; return 1; }
    [[ -d ${target%/*} ]] || mkdir -p -- "${target%/*}" || return 1
    # Different job arguments can name the same outputs, e.g. an omitted
    # penalty and an explicit 1.0. Reserve every worker output before the
    # first rename. The collector and serial launchers hold group locks.
    if [[ $1 == worker ]]; then
      lock="$data/logs/.gpr-table-${relative//\//@}.lock"
      mkdir -- "$lock" || { echo "table already locked at $lock" >&2; return 1; }
      locks+=("$lock")
    fi
  done
  for file in "${tables[@]}"; do
    target="$data/${file#"$work"/}"
    if [[ -e $target ]]; then
      old="$work/.old-${#replaced[@]}"
      ln -- "$target" "$old" 2>/dev/null || cp -p -- "$target" "$old" || return 1
    fi
    # Bash dispatches pending signals immediately after the external mv.
    replaced+=("$target")
    mv -f -- "$file" "$target" || return 1
  done
}
run_logged() {
  local log="$data/logs/$1" publish=$2 status=0
  shift 2
  rm -f -- "$log.exit" || return 1
  "$@" >"$log.log" 2>&1 || status=$?
  if (( status == 0 )) && [[ $publish == yes || $publish == worker ]]; then
    publish_tables "$publish" >>"$log.log" 2>&1 || status=1
  fi
  if (( status != 0 )); then rollback || exit 1
  else pending_success="$log.exit"; fi
  if ! { printf '%s\n' "$status" >"$log.exit.part" && mv -f -- "$log.exit.part" "$log.exit"; }; then
    rollback || exit 1
    unlock_publication || exit 1
    return 1
  fi
  replaced=() pending_success=
  unlock_publication || exit 1
  (( status == 0 ))
}

# Parse NAME=value prefixes as data, without evaluation or pathname expansion.
parse_job() {
  local cap="${GPR_MAX_ITER-300}" raw
  smoke=${GPR_SMOKE+/smoke}
  data="${GPR_DATA:-$here/../../data}"
  read -r -a args <<<"$1"
  settings=()
  while [[ ${args[0]:-} == *=* ]]; do
    [[ ${args[0]} =~ ^[a-zA-Z_][a-zA-Z_0-9]*= ]] || { echo "invalid job setting" >&2; exit 2; }
    case "${args[0]}" in
      GPR_DATA=*) data="${args[0]#*=}" ;;
      GPR_MAX_ITER=*) cap="${args[0]#*=}" ;;
      GPR_SMOKE=*) smoke=/smoke ;;
    esac
    settings+=("${args[0]}")
    args=("${args[@]:1}")
  done
  [[ -n $data && ${#args[@]} -gt 0 && $cap =~ ^[0-9]+$ ]] || { echo "invalid job $1" >&2; exit 2; }
  data+=$smoke
  input_data=$data
  if [[ -z $smoke && $cap != 300 ]]; then data+="/partial/max_iter_$cap"; fi
  script="${args[0]##*/}"
  raw="${settings[*]}${settings[*]:+ }${args[*]}"
  name="${raw//[!a-zA-Z0-9_,-]/_}"
  case "${args[0]}" in /*|?:/*) ;; *) args[0]="$here/${args[0]}" ;; esac
  case_name="${args[1]:-}"
}
experiment() {
  env "${settings[@]}" GPR_DATA="${work%"$smoke"}" julia "$julia_channel" \
    --startup-file=no --threads=1,1 --project="$pkg" "$@"
}
# Use the same integer level/seed filenames as exp_noise.jl. Two workers
# in one dispatch must not write the same row into a shared staging area.
noise_files() {
  local levels level seed
  rows=()
  IFS=, read -r -a levels <<<"${args[1]}"
  for seed in "${args[@]:2}"; do
    for level in "${levels[@]}"; do
      [[ $level =~ ^-?[0-9]+$ && $seed =~ ^[0-9]+$ ]] || { echo "invalid noise level or seed" >&2; exit 2; }
      if [[ $level == -* ]]; then level=$((-10#${level#-})); else level=$((10#$level)); fi
      rows+=("noise_${level}dB_seed_$((10#$seed)).csv")
    done
  done
}
generate_noise() {
  local row
  noise_files
  experiment "${args[@]}" || return $?
  for row in "${rows[@]}"; do
    [[ -s "$work/noise_runs/$row" ]] || { echo "missing fresh $row"; return 1; }
  done
}
collect_noise() {
  stage_inputs noise_runs "$data"/noise_runs/*.csv || return 1
  env "${settings[@]}" GPR_DATA="${work%"$smoke"}" julia "$julia_channel" --startup-file=no \
    --threads=1,1 --project="$pkg" "$here/collect_noise_runs.jl" || return $?
  [[ -s "$work/noise_summary.csv" ]]
}
joint_image() {
  experiment "${args[@]}" || return $?
  [[ -s "$work/joint_runs/joint_true_poles_lambda0.csv" && -s "$work/joint_runs/joint_true_poles_lambda0_maps.csv" ]]
}
image_control() {
  if [[ $case_name == image_eps_sigma ]]; then
    # Prefer an existing capped pair. Otherwise take both files from the
    # selected campaign. Never mix roots or cross the smoke boundary.
    local prefix="$data/joint_runs/joint_true_poles_lambda0"
    if [[ ! -e $prefix.csv && ! -e ${prefix}_maps.csv ]]; then
      prefix="$input_data/joint_runs/joint_true_poles_lambda0"
    fi
    echo "control inputs from $prefix"
    stage_inputs joint_runs "$prefix"{,_maps}.csv || return 1
    experiment "${args[@]}"
  else
    experiment "${args[0]}" image_eps_sigma || return $?
    [[ -s "$work/joint_runs/joint_image_eps_sigma.csv" ]]
  fi
}
run_one() {
  parse_job "$1"
  local key="$script ${args[*]:1}" control
  if [[ $script == exp_noise.jl ]]; then
    work=$2
    run_logged "$name" no generate_noise
    return
  fi
  if [[ $script == exp_joint.jl && ( $case_name == true_poles_lambda0 || $case_name == image_eps_sigma ) ]]; then
    key=joint_image
  fi
  lock_output "${key//[!a-zA-Z0-9_,-]/_}"
  new_stage
  # Explicit iteration arguments give the producer a different, suffixed name.
  if [[ $script == exp_joint.jl && $case_name == true_poles_lambda0 && ${#args[@]} == 2 ]]; then
    control="${name%true_poles_lambda0}image_eps_sigma"
    rm -f -- "$data/logs/$control.exit"
    run_logged "$name" no joint_image
    run_logged "$control" worker image_control
  elif [[ $script == exp_joint.jl && $case_name == image_eps_sigma ]]; then
    run_logged "$name" worker image_control
  else
    run_logged "$name" worker experiment "${args[@]}"
  fi
}
if [[ ${BASH_SOURCE[0]} != "$0" ]]; then return 0; fi

jobs=(
  "exp_primary.jl"
  "exp_physics.jl eps_inf" "exp_physics.jl eps_static" "exp_physics.jl effective"
  "exp_twopole.jl two_pole" "exp_twopole.jl one_pole" "exp_twopole.jl one_pole_loss"
  "exp_background.jl" "exp_interface_arrival.jl"
  "exp_crosstalk.jl sweep_single" "exp_crosstalk.jl sweep_dual"
  "exp_crosstalk.jl properties" "exp_crosstalk.jl properties_noisy"
  "exp_joint.jl unscaled" "exp_joint.jl scaled" "exp_joint.jl scaled_lambda0"
  "exp_joint.jl scaled_lambda1e2" "exp_joint.jl scaled_lambda1e6"
  "exp_joint.jl scaled_damp1e4" "exp_joint.jl scaled_damp1e6"
  "exp_joint.jl true_poles" "exp_joint.jl true_poles_lambda0" "exp_joint.jl true_model_sigma"
  "exp_convergence.jl 300 primary 0" "exp_convergence.jl 300 primary 0.1" "exp_convergence.jl 300 primary 10"
  "exp_convergence.jl 300 two_targets" "exp_convergence.jl 300 window"
  "GPR_GRADIENT=adjoint exp_convergence.jl 1500 window"
  "exp_sensitivity.jl"
  "exp_gradient_checks.jl"
  "exp_noise_band.jl"
)
for seed in {1..10}; do jobs+=("exp_noise.jl 60,50,40,30,20,10 $seed"); done
if (( $# > 1 )); then jobs=("${@:2}"); fi

parallel="${1:-12}"
[[ $parallel =~ ^[0-9]+$ ]] || { echo "invalid parallel job count" >&2; exit 2; }
batch=$(mktemp -d "${TMPDIR:-/tmp}/.gpr-XXXXXX")
dirs+=("$batch")
# Group noisy inversions by their actual output root. A failed seed or collector
# leaves both the old rows and the old summary intact.
declare -A noise_dirs=() noise_jobs=() producers=() requested=()
for job in "${jobs[@]}"; do
  parse_job "$job"
  if [[ $script == exp_joint.jl && $case_name == true_poles_lambda0 && ${#args[@]} == 2 ]]; then
    producers["$data"]=1
  fi
done
groups=()
for job in "${jobs[@]}"; do
  parse_job "$job"
  group=""
  if [[ $script == exp_joint.jl && $case_name == image_eps_sigma && ${#args[@]} == 2 && -n ${producers["$data"]:-} ]]; then
    continue  # the producer runs this control in its private directory
  fi
  if [[ $script == exp_noise.jl || $script == collect_noise_runs.jl ]]; then
    if [[ $script == exp_noise.jl && ${#args[@]} -lt 3 ]]; then echo "missing noise seed" >&2; exit 2; fi
    if [[ -z ${noise_dirs["$data"]:-} ]]; then
      lock_output noise
      new_stage
      noise_dirs["$data"]=$work
      noise_jobs["$data"]=$job
      rm -f -- "$data/logs/collect_noise_runs_jl.exit"
    fi
    group=${noise_dirs["$data"]}
    [[ $script != collect_noise_runs.jl ]] || continue
    noise_files
    for row in "${rows[@]}"; do
      if [[ -n ${requested["$group/$row"]:-} ]]; then echo "duplicate noise output $row" >&2; exit 2; fi
      requested["$group/$row"]=1
    done
  fi
  i=${#groups[@]}
  groups+=("$group")
  printf '%s\0' "$i" "$job" "$group" >>"$batch/jobs"
done
dispatch=0
if [[ -s $batch/jobs ]]; then
  xargs -0 -n 3 -P "$parallel" bash -ec '
    source "$1"
    run_one "$4" "$5"
    : >"$2/$3.ok"
  ' _ "$here/run_all.sh" "$batch" <"$batch/jobs" || dispatch=$?
fi
failed=0
for i in "${!groups[@]}"; do
  if [[ ! -f $batch/$i.ok ]]; then
    ((failed+=1))
    if [[ -n ${groups[i]} ]]; then : >"${groups[i]}/failed"; fi
  fi
done
for root in "${!noise_dirs[@]}"; do
  work=${noise_dirs["$root"]}
  [[ ! -f $work/failed ]] || continue
  parse_job "${noise_jobs["$root"]}"
  run_logged collect_noise_runs_jl yes collect_noise || ((failed+=1))
done
echo "finished; failed jobs: $failed"
(( failed == 0 && dispatch == 0 ))
