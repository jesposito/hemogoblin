# nanoattn

Nano's sparse attention (the Nano architecture notes, sections "Sparse selector" and "Graph rules for parity"):
several query heads over one shared key/value head, no positional encoding. CPU only, `f32`
slices in and out, no file I/O.

What one token does, for block input `x` (the `x_mix` the caller's stream read and RMSNorm
produce):

1. `q = attn_q . x`, `k = attn_k . x`, `v = attn_v . x`. `k` and `v` are rounded to BF16 and
   appended to the cache.
2. The indexer key is `LayerNorm(indexer.attn_k . x)` with `indexer.k_norm`, rounded to FP8
   E4M3 and appended.
3. With at most `top_k` cells in the cache, every cell is attended. With more, each cell `s`
   gets the score `sum over indexer heads h of w[h] * max(0, iq[h] . key[s])`, where
   `iq = indexer.attn_q_b . LayerNorm(x)` with `indexer.q_norm` and
   `w = indexer.proj . x / sqrt(index_heads * index_size)`. The `top_k` best are attended,
   equal scores going to the lower position. The newest cell competes like any other.
4. Each query head takes a softmax over the chosen cells of `q . k / sqrt(head_size)` and
   reads `v`. The heads, one after another, go through `attn_output`.

## API

```blood
let c = nanoattn.Config { embed: 3072, heads: 16, head_size: 256, index_heads: 4, index_size: 128, top_k: 2048, ln_eps: 1.0e-6 }
let cache = nanoattn.Cache.new(c, slots, sequences)?      // slot = which attention layer
cache.eval(slot, sequence, w, x, mut out, workers)?        // x, out: tokens * embed
let ids = cache.selected(slot, sequence)?                  // Vec<u32>, lowest position first
cache.truncate(slot, sequence, len)?                       // keep the first len cells
cache.bytes()                                              // live keys, values and index keys, every slot
cache.wipe()                                               // empty every slot and zero its rows; not memory freed earlier
let snap = cache.snapshot(slot, sequence)?
cache.restore(other_slot, other_sequence, snap)?
cache.reset(slot, sequence)?                               // or reset_sequence(sequence)
```

- `Weights<M> { q, k, v, output, index_q, index_k, index_proj, index_q_norm, index_q_bias,
  index_k_norm, index_k_bias }`: every matrix is an `M: forward.Mat`, so `forward.Dense` and
  `quant.Matrix` both fit. `index_q` is `indexer.attn_q_b`, `index_k` is `indexer.attn_k`,
  `index_proj` is `indexer.proj`.
- `Cache.eval` takes any number of consecutive rows. One call with twelve rows and twelve
  calls with one row give the same floats.
- `Cache.len(slot, sequence)` counts cells. `Cache.selected` is empty before the first token
  and after `reset` or `truncate`.
- `eval`, `truncate` and the rest fail with `Error.BadConfig`, `.BadShape` or `.BadIndex`
  and leave the cache as it was.
- `bf16`, `bf16_value`, `e4m3`, `e4m3_value` are the two storage formats on their own.
- A cell costs `4 * head_size + index_size` bytes: 1,152 at Nano's sizes.

## Checks

```sh
export BLOOD_JOBS=4 BLOOD_THREADS=4 BLOOD_NO_VERDICT_CACHE=1
export NANO_REF=$PWD/../models/ref-nano
export NANO_QUANT_REF=$PWD/../models/ref-nano-quant
export NANO_BOUNDARY=$PWD/../models/ref-build-eng-nano-sparse/boundary/fixture
blood check . && blood lint . && blood test . --show-output
```

Without the variables a missing fixture folder skips its tests.

- `nanoattn_tests.blood`: BF16 and FP8 rounding by hand, including ties, the clamp at 448,
  the subnormal steps and a round trip of every FP8 code; LayerNorm with weights and biases
  by hand; refused configs, shapes and indices.
- `reference_tests.blood`, against the Strata CPU oracle (commit 03bfd7fa) taps in
  `models/ref-nano`, block 2, twelve tokens, `top_k` 4:
  - `x_mix` in, `u_mix` out within 1e-5 for a twelve-row prefill; twelve one-row steps give
    the prefill's floats; `selected` equals the oracle's on every token; mapped
    `quant.Matrix` weights give the same floats as decoded rows.
  - `a_out` within 1e-5, and the cached keys, values and indexer keys against the `k_v`,
    `v_v` and `ik_v` taps.
  - `truncate`, `snapshot`, `restore` and `reset` replay to the same floats.
  - The selector boundary at the real width: the same oracle rebuilt with `top_k` 2048 over
    2,060 tokens (`models/ref-build-eng-nano-sparse/boundary/build.sh`). Tokens 2,036 to
    2,059 are stepped: every cell is attended through 2,048 cells, 2,048 of 2,049 from the
    next token on, with the oracle's choice each time, and one 2,060-row prefill gives the
    steps' floats. This test takes about 15 seconds.
- Each test carries a negative control: late inputs, a selector one cell narrower or wider,
  an RMSNorm in place of the LayerNorm, a replay without the rewind, truncation in place of
  rounding.
- `quant_tests.blood`, against the same oracle on `models/ref-nano-quant` (256 wide, heads of
  64, block 2's matrices stored as Q4_K, Q8_0, IQ4_XS, IQ3_S and BF16, indexer LayerNorm
  weights and biases that vary): `u_mix` and `a_out` within 1e-5 through mapped
  `quant.Matrix` weights, `selected` identical, steps equal to prefill, the indexer key
  against `ik_v`. Controls: the key without its bias or without its weights, and a plain
  `indexer.q_norm`, which moves the selection.
- `timing_tests.blood`: off unless `NANO_TIMING=1`. Real shapes (3072 wide, 16 heads of 256,
  4 indexer heads of 128, `top_k` 2048) with made-up F32 weights and a cache pre-filled with
  made-up cells; checks finite output and that 1 and 8 threads give the same floats, and
  prints ms per token. Run it with `--release`. One run on a machine at load 34 under
  `nice -n 15`, one layer, one thread: 12 ms with an empty cache, 18 ms at 2,048 cells,
  25 ms at 8,192, 64 ms at 65,536 (6, 12, 14 and 53 ms on 8 threads). Only
  the projections use more than one thread.

## Not tested

- Any real Nano weight. Parity runs on fabricated weights 64 and 256 wide with four query
  heads; the real shapes appear only in the timing test, on noise.
- Weight kinds other than F32, BF16, Q8_0, Q4_K, IQ3_S and IQ4_XS, which are the ones the
  two fixtures hold for this block.
- Strata's GPU path (`ncx`), which is what runs the real model. The oracle is Strata's CPU
  reference in `engine/src/nemochonk/pack`. The other cache formats `ncx` offers (Q8_0, Q4_0,
  conditional FP8 for keys and values) are not implemented: this is BF16 keys and values only.
- Attention sinks. The oracle fixture clears them and the Nano GGUF headers list no sink
  tensor, so there is no code for them.
- Speculative tree masks and parity past 2,060 cells. Selection scores and sorts the
  whole prefix on one thread for every token.
- Strata sums a softmax in 64-row chunks and splits long dot products past 32,768 cells. This
  package sums in one pass with `forward.dot`. The difference stayed under 1e-8 here; it is
  not bit-exact by construction.

## Reuse

`forward.Mat`, `forward.apply`, `forward.dot` and `forward.softmax` do the arithmetic. The
`Cache` shape (slots by sequences, `reset`, `reset_sequence`, `len`, `truncate`, `eval`) follows
`attention` in eng-q4-attn so eng-nano can drive both the same way. Nothing is imported from
that package: its helpers are private, and its one public scoring function sums heads without
Nano's per-token head weights.
