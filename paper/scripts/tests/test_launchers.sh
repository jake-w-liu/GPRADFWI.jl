#!/bin/bash
# Exercise the manuscript launchers without running any simulation.
set -euo pipefail
if (( $# == 0 )); then
    for mode in dispatch join bench; do bash "$0" "$mode"; done
    exit 0
fi
here="$(cd "$(dirname "$0")/../data_generation" && pwd)"
tmp_parent="$(cd "${TMPDIR:-/tmp}" && pwd -P)"
root="$(mktemp -d "$tmp_parent/gpr-launchers.XXXXXX")"
[[ "$(dirname "$(cd "$root" && pwd -P)")" == "$tmp_parent" ]] || exit 2
trap 'rm -rf "$root"' EXIT
unset GPR_SMOKE GPR_BENCH_REPEATS
export GPR_DATA="$root"
mkdir -p "$root/logs" "$root/bench"
case "${1:-}" in
    dispatch)
        # A failed dispatcher never starts a worker to invalidate the old sentinel.
        echo 0 >"$root/logs/exp_primary_jl.exit"
        if bash "$here/run_all.sh" invalid "exp_primary.jl"; then
            echo "reported success without dispatching a job" >&2; exit 1
        fi
        ;;
    join|bench)
        for part in cylinder cylinder_blocks cylinder_native extruded cylinder_together; do
            case "$part" in
                cylinder) methods='forward hand_adjoint checkpointed two_level hand_adjoint_poles two_level_poles native_two_level' ;;
                cylinder_blocks) methods='block_4 block_8 block_13 block_24 block_48 block_96 two_level_2_34 two_level_8_64 two_level_13_91' ;;
                cylinder_native) methods='native_block_4 native_block_8 native_block_13 native_block_24 native_block_48 native_block_96 native_two_level_2_34 native_two_level_8_64 native_two_level_13_91' ;;
                extruded) methods='forward hand_adjoint two_level' ;;
                cylinder_together) methods='forward_x5 hand_adjoint_x5 two_level_x5' ;;
            esac
            { echo 'scale,method,seconds,bytes'
              for method in $methods; do printf '%s,%s,2,4096\n' "$part" "$method"; done
            } >"$root/bench/ad3d_$part.csv"
        done
        if [[ $1 == bench ]]; then
            mkdir "$root/bin"
            export PATH="$root/bin:$PATH" fixture="$root/fixture.csv"
            cp "$root/bench/ad3d_extruded.csv" "$fixture"
            cat >"$root/bin/julia" <<'SH'
#!/bin/bash
set -euo pipefail
[[ $3 == --threads=1,1 && $5 == */benchmark_ad3d.jl && $7 == extruded ]]
# Five timed calls by default; an explicit count takes precedence.
[[ ${GPR_BENCH_REPEATS:-} == "${expect_repeats:-5}" ]] || exit 98
case "$outcome" in
    fail) exit 17 ;;
    interrupted) head -n 2 "$fixture" >"$6"; exit 17 ;;
    missing) exit 0 ;;
    incomplete) head -n 2 "$fixture" >"$6" ;;
    fresh) sed 's/,2,4096/,3,4096/' "$fixture" >"$6" ;;
    *) exit 99 ;;
esac
SH
            chmod +x "$root/bin/julia"
            # An existing valid part cannot stand in for a failed or empty run.
            echo retained >"$root/bench/ad3d.csv"
            export outcome
            for outcome in fail interrupted missing incomplete; do
                echo 0 >"$root/logs/bench_ad3d.exit"
                if bash "$here/run_benchmarks.sh" extruded ad3d; then exit 1; fi
                [[ $(<"$root/bench/ad3d.csv") == retained ]]
                [[ $(<"$root/logs/bench_ad3d.exit") != 0 ]]
                cmp "$fixture" "$root/bench/ad3d_extruded.csv"
                if [[ $outcome == fail || $outcome == interrupted ]]; then
                    [[ $(<"$root/logs/bench_extruded.exit") == 17 ]]
                fi
            done
            # Fail the last rename after the new part has replaced the old one.
            export real_mv="$(command -v mv)"
            cat >"$root/bin/mv" <<'SH'
#!/bin/bash
if [[ ${refuse_join:-} && ${!#} == "$GPR_DATA/bench/ad3d.csv" ]]; then
    touch "$GPR_DATA/refused"
    exit 71
fi
"$real_mv" "$@" || exit $?
if [[ -n ${interrupt_after:-} && ${!#} == "$GPR_DATA/$interrupt_after" && ! -f "$GPR_DATA/interrupted" ]]; then
    # Only signal this test's launcher, and only once, so rollback can run.
    [[ $PPID == "$test_launcher" ]] || exit 72
    touch "$GPR_DATA/interrupted"
    kill -TERM "$test_launcher"
fi
SH
            chmod +x "$root/bin/mv"
            if refuse_join=1 outcome=fresh bash "$here/run_benchmarks.sh" extruded ad3d; then exit 1; fi
            [[ -e $root/refused && $(<"$root/bench/ad3d.csv") == retained ]]
            cmp "$fixture" "$root/bench/ad3d_extruded.csv"
            # Bash dispatches a pending signal between mv and the next command.
            # Interrupt the first and last tables, then the success marker.
            for target in bench/ad3d_extruded.csv bench/ad3d.csv logs/bench_ad3d.exit; do
                rm -f "$root/interrupted"
                status=0
                interrupt_after=$target outcome=fresh bash -c '
                    export test_launcher=$$
                    exec bash "$1" extruded ad3d
                ' _ "$here/run_benchmarks.sh" || status=$?
                [[ $status == 143 && -e $root/interrupted && ! -e $root/logs/bench_ad3d.exit ]]
                [[ $(<"$root/bench/ad3d.csv") == retained ]]
                cmp "$fixture" "$root/bench/ad3d_extruded.csv"
                [[ -z $(find "$root" -name '.gpr-*' -print -quit) ]]
            done
            outcome=fresh bash "$here/run_benchmarks.sh" ad3d extruded
            [[ $(grep -c '^extruded,.*,3,4096$' "$root/bench/ad3d.csv") == 3 ]]
            [[ $(<"$root/logs/bench_ad3d.exit") == 0 ]]
            # The README's comparison with the earlier package sets its own counts.
            GPR_BENCH_REPEATS=1 expect_repeats=1 outcome=fresh bash "$here/run_benchmarks.sh" ad3d extruded
            if GPR_BENCH_REPEATS=3 outcome=fresh bash "$here/run_benchmarks.sh" ad3d extruded; then exit 1; fi
            exit 0
        fi
        bash "$here/run_benchmarks.sh" ad3d
        cp "$root/bench/ad3d.csv" "$root/valid.csv"
        for invalid in swapped empty partial duplicate wrongscale blank; do
            case "$invalid" in
                blank) data=$'scale,method,seconds,bytes\nextruded,forward,,4096\nextruded,hand_adjoint,2,4096\nextruded,two_level,2,4096' ;;
                swapped) data=$'scale,method,bytes,seconds\nextruded,forward,4096,2' ;;
                empty) data='scale,method,seconds,bytes' ;;
                partial) data=$'scale,method,seconds,bytes\nextruded,forward,2,4096' ;;
                duplicate) data=$'scale,method,seconds,bytes\nextruded,forward,2,4096\nextruded,forward,3,8192' ;;
                wrongscale) data=$'scale,method,seconds,bytes\ncylinder,forward,2,4096' ;;
            esac
            printf '%s\n' "$data" >"$root/bench/ad3d_extruded.csv"
            if bash "$here/run_benchmarks.sh" ad3d; then
                echo "published invalid benchmark table ($invalid)" >&2; exit 1
            fi
            cmp "$root/valid.csv" "$root/bench/ad3d.csv"
        done
        ;;
    *) exit 2 ;;
esac
