#!/bin/bash
set -euo pipefail
source eng-gpu/bench/guard.sh
export BLOOD_JOBS=2 BLOOD_THREADS=4 OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2
b=models/ref-build-gpu/gpu_switch
case "${1:-}" in
  files|plan-files|dry-files)
    (( $# >= 3 )) || exit 2
    files=("${@:2}")
    min=4500
    if [[ $1 != files ]]; then exec timeout 60 "$b" "$1" "${files[@]}"; fi
    [[ ${HEMO_GPU_TEST:-} == 1 ]] || exit 2
    ;;
  warm|dry-warm)
    (( $# == 3 || $# == 4 )) || exit 2
    files=("${@:2}")
    min=4500
    if [[ $1 == dry-warm ]]; then exec timeout 60 "$b" "$1" "${files[@]}"; fi
    [[ ${HEMO_GPU_TEST:-} == 1 ]] || exit 2
    ;;
  real)
    [[ ${HEMO_SWITCH_WINDOW:-} == open ]] || exit 2
    files=("${Q4_FIRST:?first shard}" "${Q4_LOOP:?loop file}" "${VOICE_GGUF:?voice file}")
    min=21800
    [[ $(awk '/MemAvailable/{print $2}' /proc/meminfo) -ge 26000000 ]] || exit 2
    ;;
  tiny|dry)
    files=(models/ref-qwen4/quant/tiny.gguf models/ref-qwen4/quant/loop.gguf models/ref-nano-quant/tiny.gguf)
    min=3000
    if [[ $1 == dry ]]; then exec timeout 30 "$b" dry "${files[@]}"; fi
    ;;
  *) exit 2 ;;
esac
gpu_preflight "$min"
export HEMO_GPU_TEST=1
exec timeout -k 3 180 /usr/bin/time -f 'max RSS %M KiB, %e seconds' "$b" "$1" "${files[@]}"
