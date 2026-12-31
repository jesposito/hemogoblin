# Qwen4Exp NextN draft block

`nextn` evaluates the single extra block after the target, block 40 on
Qwen4Exp and block 4 on the fabricated model. It runs on CPU with up to
four workers. The core borrows weights and float slices and has no file I/O.

```blood
let draft = nextn.State.new(config, passes)?
draft.eval(layer, embeddings, mut hidden, mut logits, workers)?
```

- Use the draft block's `attention.Config` with RMS epsilon 1e-6.
  `passes` is the decoder pass count. Drafting requires one pass.
- Use one state per sequence. It owns a dedicated indexed attention cache
  and mixer scratch. `draft.len()?` counts positions and `draft.reset()?`
  discards that history. Keep the target cache separate.
- For N positions and stream width D, supply N consecutive unscaled token
  embedding rows of D floats. Supply N previous hidden rows of 4D floats,
  stream after stream. Each input row is replaced with the corresponding
  new draft residual. The logits buffer holds N vocabulary rows.
- For a prefix, pair each embedding with the preceding target residual,
  using zeros before the first token. For a draft chain, feed one token
  at a time and reuse its output residual in the next call. The caller
  chooses tokens and handles acceptance or rejection.

`nextn.Layer<M>` uses `forward.Mat` for projections. Bind the flat
`nextn.hnorm` and `nextn.enorm` weights, `nextn.eh_proj`, both ordinary
block mixers, indexed attention and the block's experts. `used` is the
expert count per token. For the head use the draft's `nextn.hc_head_*`
mixer and the target's base `output.weight`. The hidden norm covers all
four streams together. Each projection input begins with the normalized
embedding followed by one normalized hidden stream.

## Verification

From eng-q4-nextn, use the synthetic fixture in models/ref-qwen4. The MTP
dumps come from stock llama.cpp 4066b9d in a separate MTP context. The
patched loop graph reuses the draft slot. See models/ref-qwen4/README.md
for fixture construction. The reference test skips absent local dumps
unless QWEN4_REF is set.

```sh
export QWEN4_REF="$(cd ../models/ref-qwen4 && pwd)"
export BLOOD_THREADS=4 BLOOD_JOBS=3 BLOOD_NO_VERDICT_CACHE=1
blood check . && blood lint . && blood test . --show-output
```

The test compares projected inputs, output residuals and logits to 1e-4,
then requires equal prefill and one-token results on the same inputs.
The dumps pair each position with a known previous target row. An additional
16-step greedy chain starts with token 257 and zero hidden state and feeds
back the draft's own predictions and hidden rows. Reproduce the expected
IDs with the stock CPU library built alongside the fixture.

```sh
scratch="$(cd ../models/ref-build-eng-q4-ple && pwd)"
c++ -std=c++17 -O2 -I "$QWEN4_REF/baseline/include" -I "$QWEN4_REF/baseline/ggml/include" \
    ref/greedy.cpp -L"$QWEN4_REF/build-base/bin" -Wl,-rpath,"$QWEN4_REF/build-base/bin" \
    -lllama -lggml -lggml-base -o "$scratch/draft-greedy"
"$scratch/draft-greedy" "$QWEN4_REF/tiny.gguf"
```

Use `state.catch_up(layer, embeddings, hidden, workers)?` for known prompt
and accepted positions. Supply the same previous-target rows as for eval.
This appends to the attention cache without modifying the hidden rows or
evaluating the feed-forward network and vocabulary head.
