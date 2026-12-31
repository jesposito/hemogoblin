#!/usr/bin/env bash
# From the workspace root, after reserving an exclusive benchmark window.
# The caller wraps this script in timeout so its entire process group exits
# on deadline, including a stalled driver or memory monitor.
set -euo pipefail
[[ ${HEMO_GPU_TEST:-} == 1 ]] || { echo "HEMO_GPU_TEST=1 required" >&2; exit 2; }
ref=models/ref-build-gpu
source eng-gpu/bench/guard.sh
source eng-gpu/bench/budget.sh
gpu_preflight 4500
model=${1:?usage: window.sh MODEL [IDS [ORACLE.f32]]}
ids=${2:-engine/testdata/ref_tokens.txt}
fixture=("$ids")
if [[ -n ${3:-} ]]; then fixture+=("$3"); fi
probe=${HEMO_GPU_PROBE:-"$ref/gpu_probe"}
plan=$("$probe" --plan "$model" 2>&1) || { echo "$plan" >&2; exit 2; }
echo "$plan"
read_budget "$plan" || { echo "Missing or invalid arena plan, rebuild gpu_probe" >&2; exit 2; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
run_stage() {
    local stage=$1 free current peak=0 child
    shift
    local minimum available
    minimum=$(card_minimum "$stage")
    available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    host_budget "$available"
    gpu_preflight "$minimum"
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    [[ $free =~ ^[0-9]+$ && $free -ge $minimum ]] || { echo "insufficient free memory ($free MiB)" >&2; exit 1; }
    echo "$stage, free $free MiB"
    /usr/bin/time -f 'max RSS %M KiB, elapsed %e s' -o "$tmp/time" \
        bash -c 'echo $$ > "$1"; shift; exec "$@"' bash "$tmp/pid" "$@" >"$tmp/$stage" 2>&1 &
    child=$!
    while kill -0 "$child" 2>/dev/null; do
        if [[ -s $tmp/pid ]]; then
            current=$(nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits |
                awk -F, -v id="$(cat "$tmp/pid")" '$1 == id {print $2+0}') || current=0
            if (( ${current:-0} > peak )); then peak=$current; fi
        fi
        sleep 0.25
    done
    wait "$child" || { tail -25 "$tmp/$stage" >&2; exit 1; }
    confirm_stage "$stage" "$tmp/$stage" || {
        echo "Unexpected $stage mode, allocation or offload" >&2
        tail -25 "$tmp/$stage" >&2
        exit 1
    }
    grep -E '^(oracle |greedy |fast |prefill |decode |GPU process |load_tensors: .*offloaded)' "$tmp/$stage"
    echo "sampled peak $peak MiB"
    cat "$tmp/time"
    rm -f "$tmp/pid"
}
stages=(exact fast)
if [[ ${HEMO_EXACT_ONLY:-0} == 1 ]]; then stages=(exact); fi
case ${HEMO_BENCH_ROTATION:-0} in
    0) order=("${stages[@]}" llama) ;;
    1) order=(fast llama exact); if [[ ${#stages[@]} == 1 ]]; then order=(llama exact); fi ;;
    2) order=(llama "${stages[@]}") ;;
    *) echo "invalid benchmark rotation" >&2; exit 2 ;;
esac
for name in "${order[@]}"; do
    case $name in
        exact) run_stage exact "$probe" --bench "$model" "${fixture[@]}" ;;
        fast) run_stage fast "$probe" --fast "$model" "${fixture[@]}" ;;
        llama) run_stage llama "$ref/reference" "$model" "$ids" ;;
    esac
done
expected=$(awk '/^decode / {sub(/^.* ids /,"");print;exit}' "$tmp/llama")
for name in "${stages[@]}"; do
    actual=$(sed -n 's/^greedy \[\(.*\)\]$/\1/p' "$tmp/$name" | tr -d ',')
    [[ -n "$actual" && "$expected" == "$actual" ]] && echo "$name agrees with llama.cpp on 32/32" || echo "$name greedy IDs differ from llama.cpp"
done
