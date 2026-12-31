#!/bin/bash
# One tab-separated row per run. Entries are independent of architecture names.
set -euo pipefail
[[ ${HEMO_GPU_TEST:-} == 1 ]] || exit 2
source eng-gpu/bench/guard.sh
gpu_preflight 4500
export BLOOD_JOBS=2 BLOOD_THREADS=4 OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2
n=0
while IFS=$'\t' read -r model ids oracle; do
    [[ -n $model && $model != \#* ]] || continue
    if [[ $model == switch ]]; then
        bash eng-gpu/bench/switch.sh files "$ids" "$oracle"
    else
        bash eng-gpu/bench/window.sh "$model" "$ids" "$oracle"
    fi
    n=$((n+1))
done < "${1:?expected a manifest}"
(( n > 0 ))
