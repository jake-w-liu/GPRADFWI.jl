#!/bin/bash
# Exercise the archive copy in the full-data example without starting a campaign.
set -euo pipefail
readme="$(cd "$(dirname "$0")/../paper" && pwd)/README.md"
parent="$(cd "${TMPDIR:-/tmp}" && pwd -P)"
root="$(mktemp -d "$parent/gpr-history.XXXXXX")"
[[ "$(dirname "$(cd "$root" && pwd -P)")" == "$parent" ]] || exit 2
trap 'rm -rf -- "$root"' EXIT
cd "$root"
export GPR_DATA="$PWD/fresh results"
mkdir -p data/bench/archive "$GPR_DATA/bench"
table="bench/archive/loops_primary_enzyme0.13.129.csv"
echo historical >"data/$table"
echo current >"$GPR_DATA/bench/loops_primary.csv"
# Only execute the literal copy command from the fresh-run block.
sed -n '/^export GPR_DATA=/,/^```/p' "$readme" | tr -d '\r' |
    grep -Fx 'cp -R data/bench/archive "$GPR_DATA/bench/"' | bash -eu
cmp "data/$table" "$GPR_DATA/$table"
[[ $(<"$GPR_DATA/bench/loops_primary.csv") == current ]]
