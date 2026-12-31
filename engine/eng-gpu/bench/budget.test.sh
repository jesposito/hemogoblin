#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/budget.sh"
reject() {
    if "$@" 2>/dev/null; then echo "Expected refusal from $1" >&2; exit 1; fi
}
valid="plan 512 exact 5368709120 fast 5368709121 file 4294967296 bytes"
reject read_budget ''
reject read_budget "exact arena 112 bytes"
reject read_budget "$valid"$'\n'"$valid"
reject read_budget "${valid/5368709120/0}"
reject read_budget "${valid/5368709121/18446744073709551615}"
read_budget "$valid"
[[ $(card_minimum exact) == 6144 && $(card_minimum fast) == 6145 && $(card_minimum llama) == 6145 ]]
reject host_budget 10485759
host_budget 10485760
reject host_budget unknown
confirm_stage fast <(echo 'fast true, replay true, arena 5368709121 bytes')
reject confirm_stage fast <(echo 'fast false, replay true, arena 5368709121 bytes')
reject confirm_stage exact <(echo 'fast false, replay true, arena 123 bytes')
confirm_stage llama <(echo 'load_tensors: offloaded 33/33 layers to GPU')
reject confirm_stage llama <(echo 'load_tensors: offloaded 22/33 layers to GPU')
read_budget 'plan 512 exact 1 fast 2 file 1 bytes'
[[ $(card_minimum fast) == 4500 ]]
echo "Budget checks passed"
