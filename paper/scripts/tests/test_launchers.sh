#!/bin/bash
# Exercise the manuscript launchers without running any simulation.
set -euo pipefail
if (( $# == 0 )); then
    for mode in dispatch join bench overlap; do bash "$0" "$mode"; done
    exit 0
fi
here="$(cd "$(dirname "$0")/../data_generation" && pwd)"
tmp_parent="$(cd "${TMPDIR:-/tmp}" && pwd -P)"
root="$(mktemp -d "$tmp_parent/gpr-launchers.XXXXXX")"
[[ "$(dirname "$(cd "$root" && pwd -P)")" == "$tmp_parent" ]] || exit 2
trap 'rm -rf "$root"' EXIT
unset GPR_SMOKE GPR_COUNT_JOBS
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
    join|bench|overlap)
        export GPR_PACKAGE="$root/frozen" GPR_PACKAGE_COMMIT=24116e3
        mkdir "$GPR_PACKAGE"
        note="# One shot per row; Julia 1.13.5, Enzyme 0.13.221 (fast-math off), GPRADFWI 0.1.0 ($GPR_PACKAGE_COMMIT), Processor, NT."
        for part in cylinder cylinder_blocks cylinder_native extruded; do
            case "$part" in
                cylinder) methods='forward hand_adjoint checkpointed two_level hand_adjoint_poles two_level_poles native_two_level' ;;
                cylinder_blocks) methods='block_4 block_8 block_13 block_24 block_48 block_96 two_level_2_34 two_level_8_64 two_level_13_91' ;;
                cylinder_native) methods='native_block_4 native_block_8 native_block_13 native_block_24 native_block_48 native_block_96 native_two_level_2_34 native_two_level_8_64 native_two_level_13_91' ;;
                extruded) methods='forward hand_adjoint two_level' ;;
            esac
            { echo "$note"
              echo 'scale,method,instructions,held_bytes'
              for method in $methods; do printf '%s,%s,2000000,4096\n' "$part" "$method"; done
            } >"$root/bench/ad3d_$part.csv"
        done
        if [[ $1 == overlap ]]; then
            # Two distinct groups may finish in either order. Pause one after it
            # has read its inputs until the other tries to publish or finishes.
            mkdir "$root/bin" "$root/gpu"
            touch "$root/gpu/Project.toml"
            export real_mv="$(command -v mv)" real_mkdir="$(command -v mkdir)"
            export GPR_GPU_PROJECT="$root/gpu" fixture="$root" PATH="$root/bin:$PATH"
            cat >"$root/bin/julia" <<'SH'
#!/bin/bash
set -euo pipefail
if [[ $5 == */benchmark_ad3d.jl ]]; then
    sed 's/,2000000,/,3000000,/' "$fixture/bench/ad3d_$7.csv" >"$6"
else
    [[ $5 == */exp_3d.jl ]]
    echo "$6" >"$GPR_DATA/inversion3d_geometry.csv"
    echo "$6" >"$GPR_DATA/${6}_summary.csv"
fi
SH
            cat >"$root/bin/mkdir" <<'SH'
#!/bin/bash
"$real_mkdir" "$@" && exit 0
if [[ ${writer:-} == second && ${!#} == */.gpr-publish-*.lock ]]; then
    touch "$fixture/release"
fi
exit 1
SH
            cat >"$root/bin/mv" <<'SH'
#!/bin/bash
if [[ ${writer:-} == first && ${!#} == "$fixture/$pause_at" ]]; then
    touch "$fixture/paused"
    for i in {1..150}; do [[ ! -f $fixture/release ]] || break; sleep 0.1; done
    [[ -f $fixture/release ]] || exit 75
    # Force a rollback after the first worker has installed the geometry.
    [[ $pause_at != ad_summary.csv ]] || exit 47
fi
exec "$real_mv" "$@"
SH
            chmod +x "$root/bin/"*
            [[ $(command -v julia) == "$root/bin/julia" ]]
            overlap() {
                local program=$1 first=$2 second=$3 expected=$4 pid status=0
                export pause_at=$5
                rm -f "$root/paused" "$root/release"
                writer=first GPR_BENCH_LOCK=first GPR_3D_LOCK=first bash "$here/$program" "$first" &
                pid=$!
                for i in {1..150}; do [[ ! -f $root/paused ]] || break; sleep 0.1; done
                [[ -f $root/paused ]]
                writer=second GPR_BENCH_LOCK=second GPR_3D_LOCK=second bash "$here/$program" "$second"
                touch "$root/release"
                wait "$pid" || status=$?
                [[ $status == "$expected" && -z $(find "$root" -name '.gpr-*' -print -quit) ]]
            }
            bash "$here/run_benchmarks.sh" ad3d
            overlap run_benchmarks.sh extruded cylinder 0 bench/ad3d_extruded.csv
            for part in extruded cylinder; do
                diff -u <(grep "^$part," "$root/bench/ad3d_$part.csv") <(grep "^$part," "$root/bench/ad3d.csv")
                grep -q ',3000000,' "$root/bench/ad3d_$part.csv"
            done
            echo old >"$root/inversion3d_geometry.csv"
            overlap run_3d.sh ad cuda 1 ad_summary.csv
            [[ $(<"$root/inversion3d_geometry.csv") == cuda && ! -f $root/ad_summary.csv ]]
            exit 0
        fi
        if [[ $1 == bench ]]; then
            mkdir "$root/bin"
            export PATH="$root/bin:$PATH" fixture="$root/fixture.csv"
            cp "$root/bench/ad3d_extruded.csv" "$fixture"
            cat >"$root/bin/julia" <<'SH'
#!/bin/bash
set -euo pipefail
[[ $3 == --threads=1,0 && $5 == */benchmark_ad3d.jl && $7 == extruded ]]
# Four counting processes side by side by default; an explicit number takes precedence.
[[ ${GPR_COUNT_JOBS:-} == "${expect_jobs:-4}" ]] || exit 98
case "$outcome" in
    fail) exit 17 ;;
    interrupted) head -n 3 "$fixture" >"$6"; exit 17 ;;
    missing) exit 0 ;;
    incomplete) head -n 3 "$fixture" >"$6" ;;
    fresh) sed 's/,2000000,4096/,3000000,4096/' "$fixture" >"$6" ;;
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
            [[ $(grep -c '^extruded,.*,3000000,4096$' "$root/bench/ad3d.csv") == 3 ]]
            [[ $(<"$root/logs/bench_ad3d.exit") == 0 ]]
            # An explicit number of counting processes takes precedence over the default of four.
            GPR_COUNT_JOBS=2 expect_jobs=2 outcome=fresh bash "$here/run_benchmarks.sh" ad3d extruded
            if GPR_COUNT_JOBS=3 outcome=fresh bash "$here/run_benchmarks.sh" ad3d extruded; then exit 1; fi
            exit 0
        fi
        bash "$here/run_benchmarks.sh" ad3d
        cp "$root/bench/ad3d.csv" "$root/valid.csv"
        # The first part alone supplies the joined header. Even a homogeneous
        # set from a different solver must leave the previous join untouched.
        part="$root/bench/ad3d_extruded.csv"
        cp "$part" "$root/part.csv"
        for bad in commit cpu missing repeated stale; do
            cp "$root/part.csv" "$part"
            case "$bad" in
                commit) sed '1s/24116e3/acbd123/' "$root/part.csv" >"$part" ;;
                cpu) sed '1s/Processor/Other/' "$root/part.csv" >"$part" ;;
                missing) tail -n +2 "$root/part.csv" >"$part" ;;
                repeated) echo "$note" >>"$part" ;;
                stale) export GPR_PACKAGE_COMMIT=acbd123 ;;
            esac
            if bash "$here/run_benchmarks.sh" ad3d; then
                echo "published incorrect benchmark provenance ($bad)" >&2; exit 1
            fi
            [[ $(<"$root/logs/bench_ad3d.exit") != 0 ]]
            cmp "$root/valid.csv" "$root/bench/ad3d.csv"
        done
        export GPR_PACKAGE_COMMIT=24116e3
        for invalid in swapped empty partial duplicate wrongscale blank; do
            case "$invalid" in
                blank) data=$'scale,method,instructions,held_bytes\nextruded,forward,,4096\nextruded,hand_adjoint,2000000,4096\nextruded,two_level,2000000,4096' ;;
                swapped) data=$'scale,method,held_bytes,instructions\nextruded,forward,4096,2000000' ;;
                empty) data='scale,method,instructions,held_bytes' ;;
                partial) data=$'scale,method,instructions,held_bytes\nextruded,forward,2000000,4096' ;;
                duplicate) data=$'scale,method,instructions,held_bytes\nextruded,forward,2000000,4096\nextruded,forward,3000000,8192' ;;
                wrongscale) data=$'scale,method,instructions,held_bytes\ncylinder,forward,2000000,4096' ;;
            esac
            printf '%s\n' "$note" "$data" >"$root/bench/ad3d_extruded.csv"
            if bash "$here/run_benchmarks.sh" ad3d; then
                echo "published invalid benchmark table ($invalid)" >&2; exit 1
            fi
            cmp "$root/valid.csv" "$root/bench/ad3d.csv"
        done
        ;;
    *) exit 2 ;;
esac
