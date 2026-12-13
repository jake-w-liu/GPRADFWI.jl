#!/bin/bash
# Record launcher arguments without starting Julia or accessing a device.
set -euo pipefail
here="$(cd "$(dirname "$0")/../data_generation" && pwd)"
tmp_parent="$(cd "${TMPDIR:-/tmp}" && pwd -P)"
root="$(mktemp -d "$tmp_parent/gpr-gpu-project.XXXXXX")"
[[ "$(dirname "$(cd "$root" && pwd -P)")" == "$tmp_parent" ]] || exit 2
trap 'rm -rf "$root"' EXIT
export GPR_PACKAGE="$root/frozen" GPR_DATA="$root/data" RECORD_PROJECTS="$root/args"
export PATH="$root/bin:$PATH"
envdir="$GPR_PACKAGE/paper/scripts/data_generation/gpu"
mkdir -p "$root/bin" "$envdir" "$root/override"
touch "$envdir/Project.toml" "$root/override/Project.toml"
cat >"$root/bin/julia" <<'SH'
#!/bin/bash
set -eu
[[ $3 == --threads=1,4 && $4 == --project=* && $5 == "$GPR_PACKAGE/examples/run_dispersive_joint.jl" ]]
[[ $6 == "$GPR_DATA${GPR_SMOKE+/smoke}/dispersive_joint" && $7 == cuda && $# == 8 ]]
echo "${4#--project=}" >>"$RECORD_PROJECTS"
mkdir -p "$6"
echo "$8" >"$6/${8}_all_acquisition.csv"
SH
chmod +x "$root/bin/julia"
unset GPR_GPU_PROJECT GPR_SMOKE
bash "$here/run_3d.sh" joint
[[ "$(sort -u "$RECORD_PROJECTS")" == "$envdir" ]] || { cat "$RECORD_PROJECTS"; exit 1; }
export GPR_GPU_PROJECT="$root/override"
: >"$RECORD_PROJECTS"
GPR_SMOKE=1 bash "$here/run_3d.sh" joint
for scene in primary asymmetric; do
    [[ $(<"$GPR_DATA/dispersive_joint/${scene}_all_acquisition.csv") == "$scene" ]]
    [[ $(<"$GPR_DATA/smoke/dispersive_joint/${scene}_all_acquisition.csv") == "$scene" ]]
done
[[ "$(sort -u "$RECORD_PROJECTS")" == "$GPR_GPU_PROJECT" ]]
