#!/usr/bin/env bash
# One model and ID file per tab-separated row. No model-specific defaults.
set -euo pipefail
source eng-gpu/bench/guard.sh
gpu_preflight 4500
export HEMO_GPU_TEST=1 HEMO_EXACT_ONLY=0
logs=$(mktemp -d)
trap 'rm -rf "$logs"' EXIT
n=0
failed=0
while IFS=$'\t' read -r model ids group rest || [[ -n $model ]]; do
    [[ -n $model && $model != \#* && $model != switch ]] || continue
    [[ -r $model && -r $ids ]] || { echo "missing model or fixture for $model" >&2; exit 2; }
    case $group in
        "small control"|"public model") echo "Category $group, $model" ;;
        *) echo "Category unspecified, $model" ;;
    esac
    for i in 0 1 2; do
        echo "Round $i, $model"
        HEMO_BENCH_ROTATION=$i timeout -k 4 90 bash eng-gpu/bench/window.sh "$model" "$ids" </dev/null | tee "$logs/$i"
    done
    if ! node eng-gpu/bench/compare.cjs "$model" "$logs"; then
        echo "Invalid comparison for $model. Excluding this row." >&2
        failed=1
    fi
    n=$((n+1))
done < "${1:?expected a model manifest}"
(( n > 0 && failed == 0 ))
