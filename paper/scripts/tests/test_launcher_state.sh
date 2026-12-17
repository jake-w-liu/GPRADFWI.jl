#!/bin/bash
# Shell stubs by default. Pass "real" to run two small Julia experiments serially.
set -euo pipefail
export here="$(cd "$(dirname "$0")/../data_generation" && pwd)"
parent="$(cd "${TMPDIR:-/tmp}" && pwd -P)"
root="$(mktemp -d "$parent/gpr-state.XXXXXX")"
[[ "$(dirname "$(cd "$root" && pwd -P)")" == "$parent" ]] || exit 2
trap 'rm -rf -- "$root"' EXIT
unset GPR_SMOKE GPR_MAX_ITER GPR_GRADIENT
if [[ ${1:-} == real ]]; then
    export GPR_DATA="$root" GPR_SMOKE=1
    bash "$here/run_all.sh" 1 "exp_crosstalk.jl sweep_single" "GPR_MAX_ITER=1 exp_noise.jl 10 1"
    out="$root/smoke"
    [[ ! -e $root/partial && ! -e $out/smoke && ! -e $root/crosstalk_single_band.csv && ! -e $root/noise_summary.csv ]]
    awk -F, '!/^#/ && $1!="bands" {print $1,$2; if ($1!="single_band" || $2!=n+0) exit 1; n++}
        END {if (n!=2) exit 1}' "$out/crosstalk_single_band.csv"
    row="$out/noise_runs/noise_10dB_seed_1.csv"
    awk -F, '!/^#/ && $1!="snr_db" {print $1,$2,$3,$5; if ($1!=10 || $2!=1 || $3!="hand_adjoint" || $5!=1) exit 1; n++}
        END {if (n!=1) exit 1}' "$row"
    diff -u <(grep -v '^#' "$row") <(grep -v '^#' "$out/noise_summary.csv")
    [[ -z $(find "$root" -name '.gpr-*' -print -quit) ]]
    exit 0
fi
export PATH="$root/bin:$PATH" GPR_GPU_PROJECT="$root/gpu" GPR_PACKAGE="$root/pkg"
mkdir -p "$root/bin" "$GPR_GPU_PROJECT" "$GPR_PACKAGE"
touch "$GPR_GPU_PROJECT/Project.toml"
cat >"$root/bin/julia" <<'SH'
#!/bin/bash
set -euo pipefail
script="${5##*/}"
case "$script:${6:-}" in
    exp_3d.jl:ad) [[ $3 == --threads=1,5 ]] ;;
    exp_3d.jl:cuda) [[ $3 == --threads=4 ]] ;;
    run_dispersive_joint.jl:*) [[ $3 == --threads=1,4 ]] ;;
    # Counting processes have one default thread and no interactive one.
    exp_window_cost.jl:*) [[ $3 == --threads=1,0 ]] ;;
    *) [[ $3 == --threads=1,1 ]] ;;
esac
echo "$script ${6:-} ${GPR_MAX_ITER:-unset} ${GPR_GRADIENT:-unset}" >>"$base/events"
# The Julia producers and the noise collector append smoke.
if [[ ( $script == exp_* || $script == collect_noise_runs.jl ) && -v GPR_SMOKE ]]; then GPR_DATA+="/smoke"; fi
[[ -d $GPR_DATA && $GPR_DATA == */.gpr-* ]]
if [[ $mode == empty || $mode == empty_control && ${6:-} == image_eps_sigma ]]; then exit 0; fi
case "$script" in
    exp_primary.jl)
        if [[ $mode == retry && ! -v retry ]]; then exit 23; fi
        if [[ $mode == lock && ! -v retry ]]; then
            # Simultaneous producers of the same files must not both run.
            if GPR_DATA="$base" retry=1 bash "$here/run_all.sh" 1 "GPR_MAX_ITER=300 exp_primary.jl"; then exit 31; fi
        fi
        echo "${GPR_MAX_ITER:-300}" >"$GPR_DATA/primary_summary.csv" ;;
    exp_background.jl)
        [[ $(<"$base/logs/exp_primary_jl.exit") == 23 ]]
        GPR_DATA="$base" retry=1 bash "$here/run_all.sh" 1 exp_primary.jl
        echo done >"$base/retried"
        echo background >"$GPR_DATA/background_summary.csv" ;;
    exp_joint.jl)
        mkdir -p "$GPR_DATA/joint_runs"
        prefix="$GPR_DATA/joint_runs/joint_true_poles_lambda0"
        if [[ $6 == true_poles_lambda0 ]]; then
            [[ -z ${7:-} ]] || prefix+="_$7"
            echo "$mode" >"$prefix.csv"
            echo mapped >"${prefix}_maps.csv"
            if [[ $mode == parent_fail ]]; then exit 24; fi
        elif [[ $6 == image_eps_sigma ]]; then
            [[ $(<"${prefix}_maps.csv") == mapped && -s "$prefix.csv" ]]
            echo control >"$GPR_DATA/joint_runs/joint_image_eps_sigma.csv"
            if [[ $mode == child_fail ]]; then exit 25; fi
        fi ;;
    exp_noise.jl)
        if [[ $mode == missing ]]; then exit 0; fi
        mkdir -p "$GPR_DATA/noise_runs"
        echo "seed$7" >"$GPR_DATA/noise_runs/noise_${6}dB_seed_$7.csv"
        if [[ $mode == seed_fail && $7 == 2 ]]; then exit 26; fi ;;
    collect_noise_runs.jl)
        cat "$GPR_DATA"/noise_runs/*.csv >"$GPR_DATA/noise_summary.csv"
        if [[ $mode == collect_fail ]]; then exit 27; fi ;;
    exp_crosstalk.jl)
        echo smoke >"$GPR_DATA/crosstalk_single_band.csv" ;;
    exp_convergence.jl)
        [[ $6 == 300 && ${8:-1.0} == 1.0 ]]
        echo "${GPR_GRADIENT:-checkpointed}" >"$GPR_DATA/${7}_convergence.csv"
        echo "${GPR_GRADIENT:-checkpointed}" >"$GPR_DATA/${7}_convergence_maps.csv" ;;
    exp_interface_arrival.jl)
        echo truncated >"$GPR_DATA/interface_arrival.csv"
        exit 23 ;;
    exp_3d.jl)
        label="inversion3d_${6}_lambda${8}"
        [[ $8 != 1e-3 ]] || label="inversion3d_${6}_lambda0.001"
        [[ $7 == 300 ]] || label+="_$7"
        echo "$7" >"$GPR_DATA/${label}_summary.csv"
        if [[ $mode == ad_fail ]]; then exit 17; fi
        echo model >"$GPR_DATA/${label}_model.csv"
        echo history >"$GPR_DATA/${label}_history.csv"
        echo geometry >"$GPR_DATA/inversion3d_geometry.csv" ;;
    run_dispersive_joint.jl)
        mkdir -p "$6"
        echo "$8" >"$6/${8}_all_acquisition.csv"
        if [[ $mode == gpu_fail && $8 == primary ]]; then exit 18; fi ;;
    exp_window_cost.jl)
        mkdir -p "$GPR_DATA/bench"
        echo truncated >"$GPR_DATA/bench/window_cost_primary.csv"
        exit 19 ;;
    *) exit 99 ;;
esac
SH
chmod +x "$root/bin/julia"
expect_failure() {
    if "$@"; then echo "unexpected success for $*" >&2; exit 1; fi
}
run_all() { bash "$here/run_all.sh" "$@"; }
run_3d() { bash "$here/run_3d.sh" "$@"; }
export mode base
unset retry
if (( $# == 0 )); then
    set -- retry lock aliases control parent_fail child_fail explicit empty empty_control isolation worker_fail \
        noise smoke_noise missing overlap seed_fail collect_fail no_gpu gprmax_missing caps ad_fail gpu_fail window_fail
fi
for mode; do
    echo "checking $mode"
    base="$root/data $mode"
    export GPR_DATA="$base"
    mkdir -p "$base"/{logs,bench,joint_runs,noise_runs,dispersive_joint}
    case "$mode" in
        retry)
            expect_failure run_all 1 exp_primary.jl exp_background.jl
            [[ -f "$base/retried" && $(<"$base/logs/exp_primary_jl.exit") == 0 &&
               $(<"$base/logs/exp_background_jl.exit") == 0 ]] ;;
        lock)
            run_all 1 exp_primary.jl
            [[ $(wc -l <"$base/events") == 1 ]] ;;
        aliases)
            # An explicit unit penalty produces the same paths as the default.
            # Start the competing producer between the two renames.
            export real_mv="$(command -v mv)"
            cat >"$root/bin/mv" <<'SH'
#!/bin/bash
set -euo pipefail
"$real_mv" "$@"
if [[ ${!#} == "$base/primary_convergence.csv" && -z ${retry:-} ]]; then
    export retry=1 GPR_GRADIENT=adjoint
    bash "$here/run_all.sh" 1 "exp_convergence.jl 300 window"
    bash "$here/run_all.sh" 1 "exp_convergence.jl 300 primary 1.0" || echo "competing launch failed"
fi
SH
            chmod +x "$root/bin/mv"
            run_all 1 "exp_convergence.jl 300 primary"
            rm -f -- "$root/bin/mv"
            [[ $(<"$base/logs/exp_convergence_jl_300_primary_1_0.exit") == 1 ]]
            [[ $(<"$base/logs/exp_convergence_jl_300_primary.exit") == 0 ]]
            for suffix in .csv _maps.csv; do
                [[ $(<"$base/primary_convergence$suffix") == checkpointed ]]
                [[ $(<"$base/window_convergence$suffix") == adjoint ]]
            done ;;
        control)
            run_all 1 "GPR_MAX_ITER=300 GPR_GRADIENT=adjoint exp_joint.jl true_poles_lambda0"
            diff -u - "$base/events" <<'EXPECTED'
exp_joint.jl true_poles_lambda0 300 adjoint
exp_joint.jl image_eps_sigma 300 adjoint
EXPECTED
            [[ $(<"$base/logs/GPR_MAX_ITER_300_GPR_GRADIENT_adjoint_exp_joint_jl_image_eps_sigma.exit") == 0 ]]
            run_all 1 "exp_joint.jl image_eps_sigma"
            GPR_MAX_ITER=1 run_all 1 "exp_joint.jl image_eps_sigma"
            partial="$base/partial/max_iter_1/joint_runs"
            [[ $(<"$partial/joint_image_eps_sigma.csv") == control && ! -e $partial/joint_true_poles_lambda0.csv ]]
            echo incomplete >"$partial/joint_true_poles_lambda0.csv"
            GPR_MAX_ITER=1 expect_failure run_all 1 "exp_joint.jl image_eps_sigma"
            GPR_SMOKE=1 expect_failure run_all 1 "exp_joint.jl image_eps_sigma" ;;
        parent_fail|child_fail)
            echo prior >"$base/joint_runs/joint_true_poles_lambda0.csv"
            log="$base/logs/GPR_MAX_ITER_300_exp_joint_jl_image_eps_sigma.exit"
            echo 0 >"$log"
            expect_failure run_all 1 "GPR_MAX_ITER=300 exp_joint.jl true_poles_lambda0"
            [[ $(<"$base/joint_runs/joint_true_poles_lambda0.csv") == prior ]]
            if [[ $mode == parent_fail ]]; then
                [[ ! -e "$log" && $(wc -l <"$base/events") == 1 ]]
            else
                [[ $(<"$log") == 25 && $(wc -l <"$base/events") == 2 ]]
            fi ;;
        explicit)
            run_all 2 "exp_joint.jl image_eps_sigma" "exp_joint.jl true_poles_lambda0"
            [[ $(wc -l <"$base/events") == 2 ]]
            run_all 1 "exp_joint.jl true_poles_lambda0 25"
            [[ $(wc -l <"$base/events") == 3 ]] ;;
        empty)
            expect_failure run_all 1 exp_primary.jl
            expect_failure run_3d ad
            expect_failure run_3d joint
            expect_failure bash "$here/run_benchmarks.sh" window
            for name in exp_primary_jl exp3d_ad_lambda0.001_50 joint_cuda_primary joint_cuda_asymmetric bench_window; do
                [[ $(<"$base/logs/$name.exit") == 1 ]]
            done ;;
        empty_control)
            expect_failure run_all 1 "exp_joint.jl true_poles_lambda0"
            [[ $(<"$base/logs/exp_joint_jl_image_eps_sigma.exit") == 1 ]]
            [[ ! -e "$base/joint_runs/joint_true_poles_lambda0.csv" ]] ;;
        isolation)
            echo prior >"$base/crosstalk_single_band.csv"
            echo prior >"$base/primary_summary.csv"
            GPR_SMOKE=0 run_all 1 "exp_crosstalk.jl sweep_single"
            run_all 1 "GPR_MAX_ITER=1 exp_primary.jl"
            [[ $(<"$base/crosstalk_single_band.csv") == prior && $(<"$base/primary_summary.csv") == prior ]]
            [[ $(<"$base/smoke/crosstalk_single_band.csv") == smoke ]]
            [[ $(<"$base/partial/max_iter_1/primary_summary.csv") == 1 ]]
            (cd "$root" && run_all 1 "GPR_DATA=other GPR_SMOKE=1 GPR_MAX_ITER=2 exp_primary.jl")
            [[ $(<"$root/other/smoke/primary_summary.csv") == 2 ]] ;;
        smoke_noise)
            echo prior >"$base/noise_summary.csv"
            GPR_SMOKE=1 run_all 1 "GPR_MAX_ITER=1 exp_noise.jl 10 1"
            [[ $(<"$base/smoke/noise_summary.csv") == seed1 && $(<"$base/noise_summary.csv") == prior ]]
            [[ ! -d $base/smoke/smoke && ! -d $base/partial ]] ;;
        worker_fail)
            echo prior >"$base/interface_arrival.csv"
            expect_failure run_all 1 exp_interface_arrival.jl
            [[ $(<"$base/logs/exp_interface_arrival_jl.exit") == 23 && $(<"$base/interface_arrival.csv") == prior ]] ;;
        overlap)
            expect_failure run_all 1 "exp_noise.jl 60,10 1" "exp_noise.jl 10 1"
            expect_failure run_all 1 "exp_noise.jl 10"
            [[ ! -e $base/events ]] ;;
        noise|missing|seed_fail|collect_fail)
            echo retained >"$base/noise_runs/noise_60dB_seed_1.csv"
            echo before >"$base/noise_runs/noise_10dB_seed_1.csv"
            echo prior >"$base/noise_summary.csv"
            args=(2 "exp_noise.jl 10 1" "exp_noise.jl 10 2")
            if [[ $mode == noise ]]; then
                expect_failure run_all "${args[@]}" exp_interface_arrival.jl
                [[ $(<"$base/noise_summary.csv") == $'seed1\nseed2\nretained' ]]
                [[ $(<"$base/noise_runs/noise_10dB_seed_1.csv") == seed1 ]]
                [[ $(grep -c collect_noise "$base/events") == 1 ]]
            else
                expect_failure run_all "${args[@]}"
                [[ $(<"$base/noise_summary.csv") == prior && $(<"$base/noise_runs/noise_10dB_seed_1.csv") == before ]]
                [[ ! -e "$base/noise_runs/noise_10dB_seed_2.csv" ]]
            fi ;;
        no_gpu)
            echo 0 >"$base/logs/joint_cuda_primary.exit"
            GPR_GPU_PROJECT="$root/missing" expect_failure run_3d joint
            [[ ! -e $base/logs/joint_cuda_primary.exit && ! -e $base/events ]] ;;
        gprmax_missing)
            mkdir -p "$base/validation"
            csv="$base/validation/gprmax3d_agreement.csv"
            echo prior >"$csv"
            log="$base/logs/validation_gprmax"
            for reason in python gpu; do
                echo 0 >"$log.exit"
                echo success >"$log.log"
                if [[ $reason == python ]]; then
                    GPRMAX_PYTHON= expect_failure bash "$here/run_validation.sh" gprmax
                    grep -Fq 'set GPRMAX_PYTHON' "$log.log"
                else
                    GPRMAX_PYTHON=python GPR_GPU_PROJECT="$base/missing" \
                      expect_failure bash "$here/run_validation.sh" gprmax
                    grep -Fq 'missing GPU project' "$log.log"
                fi
                [[ $(<"$log.exit") == 1 && $(<"$csv") == prior && ! -e $base/events ]]
            done ;;
        caps)
            GPR_MAX_ITER=50 run_3d cuda ad
            prefix="$base/inversion3d_cuda_lambda0.001"
            [[ $(<"${prefix}_summary.csv") == 300 && $(<"${prefix}_50_summary.csv") == 50 ]]
            [[ ! -e "${prefix}_300_summary.csv" && $(<"$base/inversion3d_ad_lambda0.001_50_summary.csv") == 50 ]] ;;
        ad_fail)
            echo prior >"$base/inversion3d_ad_lambda0.001_50_summary.csv"
            expect_failure run_3d ad
            [[ $(<"$base/logs/exp3d_ad_lambda0.001_50.exit") == 17 ]]
            [[ $(<"$base/inversion3d_ad_lambda0.001_50_summary.csv") == prior ]] ;;
        gpu_fail)
            echo prior >"$base/dispersive_joint/primary_all_acquisition.csv"
            expect_failure run_3d joint
            [[ $(<"$base/dispersive_joint/primary_all_acquisition.csv") == prior ]]
            [[ $(<"$base/dispersive_joint/asymmetric_all_acquisition.csv") == asymmetric ]] ;;
        window_fail)
            echo prior >"$base/bench/window_cost_primary.csv"
            expect_failure bash "$here/run_benchmarks.sh" window
            [[ $(<"$base/bench/window_cost_primary.csv") == prior && $(<"$base/logs/bench_window.exit") == 19 ]] ;;
        *) exit 2 ;;
    esac
    [[ -z $(find "$base" -name '.gpr-*' -print -quit) ]]
done
