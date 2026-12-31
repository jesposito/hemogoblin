#!/bin/bash
# Run from the workspace root. Only the release executable goes into models.
set -euo pipefail
export PATH="$HOME/.local/blood:$PATH" BLOOD_JOBS=2 BLOOD_THREADS=4 BLOOD_OFFLINE=1
root=$PWD
tmp=$(mktemp -d "${TMPDIR:-/tmp}"/gpu-switch.XXXXXXXX)
mkdir -p "$tmp/runner" "$tmp/loader" "$tmp/stage" models/ref-build-gpu
cp -r eng-gpu/driver eng-forward eng-weights eng-quant "$tmp/"
cp eng-load/{package,plan,ring}.blood "$tmp/loader/"
cp eng-stage/stage.blood "$tmp/stage/"
sed '/test_caps/,$d' eng-stage/package.blood > "$tmp/stage/package.blood"
echo '}' >> "$tmp/stage/package.blood"
for f in main send warm package; do cp "eng-gpu/bench/switch/$f.blood.in" "$tmp/runner/$f.blood"; done
{
    echo 'Lock { deps: ['
    awk '/name: "gguf"/ { print "    LockedDep {"; keep=1 } keep {print} keep && /^    }/ {exit}' package.lock
    echo '] }'
} > "$tmp/package.lock"
echo 'Workspace { members: ["driver","eng-forward","eng-weights","runner","eng-quant","loader","stage"] }' > "$tmp/workspace.blood"
cd "$tmp"
blood check
blood lint
blood build gpu_switch.main --release -o "$tmp/gpu_switch"
cd "$root"
cp "$tmp/gpu_switch" models/ref-build-gpu/gpu_switch.new
mv models/ref-build-gpu/{gpu_switch.new,gpu_switch}
bash eng-gpu/bench/switch.sh dry
bash eng-gpu/bench/switch.sh dry-warm models/ref-nano-quant/tiny.gguf 2
