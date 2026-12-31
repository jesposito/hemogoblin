# Input comes from the validated 512-token probe plan. Keep arithmetic
# within signed shell integers, including rounding up to whole MiB.
read_budget() {
    local row
    row=$(grep '^plan ' <<<"$1") || return 2
    local num='([1-9][0-9]{0,17})'
    local pattern="^plan 512 exact $num fast $num file $num bytes$"
    [[ $row =~ $pattern ]] || return 2
    exact_bytes=${BASH_REMATCH[1]}
    fast_bytes=${BASH_REMATCH[2]}
    file_bytes=${BASH_REMATCH[3]}
}

# Leave room for the context, modules and the driver's own 512 MiB
# reserve. The reference stage uses the larger plan as an estimate.
card_minimum() {
    local bytes limit
    case "$1" in
        exact) bytes=$exact_bytes ;;
        fast) bytes=$fast_bytes ;;
        llama) bytes=$((exact_bytes > fast_bytes ? exact_bytes : fast_bytes)) ;;
        *) return 2 ;;
    esac
    limit=$(( (bytes + 1048575) / 1048576 + 1024 ))
    echo "$((limit > 4500 ? limit : 4500))"
}

host_budget() {
    local available=$1
    [[ $available =~ ^[1-9][0-9]{0,17}$ ]] || return 2
    (( available >= (file_bytes + 1023) / 1024 + 6 * 1024 * 1024 )) || {
        echo "Need room for the mapping and 6 GiB free on the host" >&2
        return 2
    }
}

confirm_stage() {
    local stage=$1 log=$2
    case $stage in
        llama)
            grep -Eq 'offloaded ([1-9][0-9]*)/\1 layers to GPU' "$log" ;;
        exact) grep -Eq "^fast false, replay (true|false), arena $exact_bytes bytes$" "$log" ;;
        fast) grep -Eq "^fast true, replay (true|false), arena $fast_bytes bytes$" "$log" ;;
        *) return 2 ;;
    esac
}
