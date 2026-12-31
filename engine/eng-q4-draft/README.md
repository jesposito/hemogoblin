# Greedy Qwen4Exp speculative decoding

For a plain model with a bound NextN block, call the CPU adapter from a
function with `needs { std.tasks.Tasks }`. The caller keeps all weight
mappings open. Use `q4_draft.with_layer(first, model, { layer => ... })?` to borrow
the NextN matrices and decode only the small vectors. A shared model owner
can call `q4_draft.with_mapped(bytes, tensors, model, body)?` with the same
first shard’s bytes and tensor table. Keep both alive for the entire callback.

```blood
let state = q4.State.new(model, model.layers)?
let cache = nextn.State.new(attn_config, 1)?
let out = q4_draft.qwen(model, mut state, layer, mut cache, prompt,
    q4_draft.Options { limit: 64, lookahead: 3, workers: 1, eos: .Some(eos) })?
```

`out.tokens` contains only generated IDs. Pass multiple end IDs with
`Options { limit: 64, stop: end_ids.view_of() }`. Any generated ID in
`stop` or matching `eos` ends generation and counts toward the limit.
The last returned ID is the stop itself. Stop IDs in the prompt and
rejected draft proposals do not end generation. With zero
lookahead only the target runs. A zero limit still ingests the prompt.
Use fresh states for each call. On success the target cache contains the
prompt and every emitted token. The draft cache covers the same positions
when enabled. Discard the states on backend failure. Loop passes and NextN
are mutually exclusive.

`out.stats` counts proposed IDs, accepted IDs, batched verifications,
rollbacks and the cumulative and peak snapshot payload in bytes. `rate()` returns accepted / proposed or
zero if no tokens were proposed. A target correction or bonus token never
counts as an accepted proposal.

For request timing and cancellation use `qwen_controlled` with the same arguments
as `qwen`, followed by `ready` and `cancelled`. The driver calls `ready()` once after
the target and any enabled draft have processed the prompt. It checks
`cancelled()` before prefill and after each completed round, including prefill.
A true result returns `Error.Backend { message: "cancelled" }`. Discard both states.

## Verification and recovery

The public pure driver `generate` accepts a `Target<S, M>` with state S and
temporary marks M, and a `Draft<T, D>` with state D. The target returns
a `Batch<M>` and implements `keep`. The draft truncates at the supplied
start position before catch-up. State types must be storable. The same loop serves the Qwen adapter
through inline calls because Blood trait methods cannot request the task
scheduler. Neither driver opens files or performs sampling with randomness.

The single-sequence, private-KV path follows llama.cpp 4066b9d
`common/speculative.cpp`, `common_speculative_impl_draft_mtp`. During
catch-up, token i receives target hidden row i−1. The first prompt token
receives zeros. Drafting starts with the target's next greedy ID and
the last confirmed target hidden row. Each later proposal uses the prior
draft residual. Speculative KV rows append directly to the draft cache.

A single target batch consumes the pending target ID and the proposals.
Row j predicts the ID at j+1. Keep consecutive matches, stop at the first
mismatch and use that row's greedy target pick next. With complete agreement
the last row supplies the bonus pick. Given causal target rows with the
same greedy winner in batch and step evaluation, this preserves the
target-only sequence by induction. The CPU adapter breaks ties by lowest
ID. Different activation rounding across schedules can change an argmax.

The target saves recurrent matrices and convolution history at each
verification boundary. PLE saves each overwritten row and its hash context.
On a mismatch the target moves the corresponding recurrent snapshots
into place, undoes PLE writes and truncates attention and indexer buffers.
No target replay or KV snapshot is needed. The draft truncates back to the
start of the round and appends confirmed positions with target hidden rows.
The rollback payload scales with lookahead and is independent of the prefix
length. A fully accepted target batch needs no restore.

## Checks

Run with the fabricated fixture. Without a local fixture and with no
explicit path the oracle test prints a skip message.

```sh
export QWEN4_REF="$(cd ../models/ref-qwen4 && pwd)"
export BLOOD_THREADS=4 BLOOD_JOBS=1 BLOOD_NO_VERDICT_CACHE=1
blood check . && blood lint .
blood test . --engine native --release --show-output
```

The tests check scripted acceptance, prefix rollback, EOS and limits.
The CPU integration checks 64 greedy tokens against both single-token
target evaluation and a stock llama.cpp run, then checks both caches
against independent replay. A second prompt exercises positive acceptance.
To regenerate both continuations, use the upstream CPU build from the
fixture directory and an ignored scratch directory.

```sh
r="$QWEN4_REF"
scratch="$(cd ../models/ref-build-eng-q4-ple && pwd)"
c++ -std=c++17 -O2 -I "$r/baseline/include" -I "$r/baseline/ggml/include" \
    ref/greedy.cpp -L"$r/build-base/bin" -Wl,-rpath,"$r/build-base/bin" \
    -lllama -lggml -lggml-base -o "$scratch/target-greedy"
"$scratch/target-greedy" "$r/tiny.gguf" "$r/tokens.txt"
echo '56 226' > "$scratch/hit.txt"
"$scratch/target-greedy" "$r/tiny.gguf" "$scratch/hit.txt"
```

## CPU acceptance measurement

The opt-in test `real weights CPU acceptance and throughput` requires a
coordinated CPU slot, mapped read-only GGUF shards, and an external RAM
monitor. Set `Q4_DRAFT_BENCH=1`, `Q4_FIRST` and `Q4_SECOND` only for that
test. It renders a user turn with thinking disabled, runs target-only greedy
decode first, then verifies the same IDs with lookahead one through four.
Each run starts with fresh states. The default is 16 output positions
(`Q4_DRAFT_STEPS` overrides it), including any generated EOS as an input
so each run evaluates the same number of positions.

The timer starts after prompt ingestion and draft catch-up. It includes
proposals, verification, rollback, accepted-position catch-up and consumption
of the final emitted ID. The printed change is relative to the target-only
decode rate. Prompt time is reported separately. Each setting is a single
sample and shares the machine with other work.

### CPU sample from 31 December 2026

The Q3_K_XL target and its NextN block ran on eight CPU cores during
the reserved window. The prompt was “Explain why the sky looks blue in
two sentences.” The chat template produced 34 tokens. All five settings
generated exactly the same 16 IDs.

| Lookahead | Accepted / proposed | Rollbacks | Prefill (s) | Decode (tokens/s) | Change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 / 0 | 0 | 11.12 | 2.238 | baseline |
| 1 | 7 / 9 | 2 | 12.30 | 1.265 | −43.5% |
| 2 | 8 / 15 | 5 | 14.89 | 0.953 | −57.4% |
| 3 | 8 / 22 | 6 | 14.37 | 0.908 | −59.4% |
| 4 | 8 / 28 | 6 | 13.90 | 0.702 | −68.6% |

Each verified input row saved 65,896,464 bytes of recurrent and PLE state.
Peak saved payload at lookahead four was 329,482,320 bytes. Target-only
decode was fastest on this short prompt. The sample gives no GPU speed
estimate. The local run log is in
`models/ref-build-eng-q4-ple/window-2026-12-31.log`.
