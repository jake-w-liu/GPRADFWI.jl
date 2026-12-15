#!/bin/bash
# The documented build must also work when origin is a local filesystem path.
set -euo pipefail
package="$(cd "$(dirname "$0")/.." && pwd -P)"
parent="$(cd "${TMPDIR:-/tmp}" && pwd -P)"
root="$(mktemp -d "$parent/gpr-docs.XXXXXX")"
[[ "$(dirname "$(cd "$root" && pwd -P)")" == "$parent" ]] || exit 2
trap 'rm -rf -- "$root"' EXIT
git clone -q --no-hardlinks "$package" "$root/checkout"
cd "$root/checkout"
# Exercise the working copy of the builder even before committing a fix.
cp "$package/docs/make.jl" docs/make.jl
revision="$(git rev-parse HEAD)"
DOCUMENTER_DEPLOY=false julia --startup-file=no --threads=1,4 --project=docs docs/make.jl
grep -rFq --include='*.html' "github.com/jake-w-liu/GPRADFWI.jl/blob/$revision/src/" docs/build
