# Sourced before each hardware benchmark. HEMO_WINDOW=open says the card is free for timing.
gpu_preflight() {
    local min=$1 servers free
    if [[ ${HEMO_WINDOW:-} != open ]]; then
        echo "Refusing timing: set HEMO_WINDOW=open when nothing else uses the card" >&2
        return 2
    fi
    servers=$(nvidia-smi --query-compute-apps=process_name --format=csv,noheader) || return 2
    if grep -qiE 'strata|llama-server' <<<"$servers"; then
        echo "Live inference on card, refusing" >&2
        return 2
    fi
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) || return 2
    [[ $free =~ ^[0-9]+$ && $free -ge $min ]] || { echo "Only $free MiB available" >&2; return 2; }
    echo "GPU preflight $free MiB, need $min MiB"
}
